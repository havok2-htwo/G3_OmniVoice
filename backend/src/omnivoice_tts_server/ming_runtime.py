"""inclusionAI Ming-3.0-tts 0.5B behind the synthesizer interface the queue uses for OmniVoice.

The engine (``ming/engine.py``) runs one continuous batch on its own GPU thread: rows join at the next LM step and
stream audio chunks the moment they are decoded. This adapter

* resolves the request voice like OmniVoice (saved voice profile or inline ref_audio + ref_text) and caches the
  encoded voice prompt in the engine, keyed by model, voice, audio hash and transcript,
* submits every sentence of a batch as its own engine row and forwards each chunk to the queue at once
  (``stream_batch``), with one ``sentence_finished`` marker per sentence after its last chunk,
* lets the queue run several stream batches at once (``supports_concurrent_batches``), so a request that arrives
  while others stream joins the running engine batch instead of waiting for it.

Output is PCM16 mono at ``ming_output_sample_rate`` (24 kHz by default: the client contract; the engine resamples
44.1 kHz with a stateful streaming resampler per row).
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import gc
import hashlib
import io
import logging
import threading
import time
import wave
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import numpy as np

from . import g3_debug
from .capacity import ming_capacity_profile
from .config import Settings
from .domain.state import InMemoryStore, VoiceProfileRecord
from .engines import MING_BASE_ALIAS
from .runtime_v2 import (
    RequestPrompts,
    LANGUAGE_LABEL_TO_CODE,
    BatchSynthesisItem,
    BatchSynthesisResult,
    normalize_runtime_device,
    query_nvidia_smi,
)

logger = logging.getLogger('omnivoice_tts_server.ming_runtime')

# Seed of a request that sends none (and of the voice prompt's VAE posterior sample): output is reproducible.
MING_DEFAULT_SEED = 0
MING_PROMPT_SEED = 0
# 'Auto' / unknown languages: the language the text's function words point to, else German.
MING_DEFAULT_LANGUAGE = 'de'
WARMUP_TEXT = 'Dies ist ein kurzer Aufwärmsatz für die Sprachausgabe.'
# store.prompt_cache entry whose absence tells us the router cleared the cache (voice created / deleted, switch).
_CACHE_MARKER = 'ming|voice-prompt-generation'
_DONE = object()


def _float_to_pcm16(audio: np.ndarray) -> bytes:
    clipped = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    return (clipped * 32767.0).astype('<i2').tobytes()


def ming_language(language: str | None, text: str = '') -> str:
    """Ming language id for a request language: explicit ids and UI labels map directly ("Deutsch" -> de);
    'Auto', empty and languages Ming has no name for use the language the text's function words point to when Ming
    knows it, else German."""
    from .ming.prompt import normalize_language_id

    value = (language or '').strip()
    if value and value.lower() != 'auto':
        resolved = normalize_language_id(LANGUAGE_LABEL_TO_CODE.get(value.lower(), value))
        if resolved is not None:
            return resolved
    try:
        from .text_optimizer.text_language import detect_word_language

        detected = detect_word_language(text or '')
    except Exception:  # noqa: BLE001 - detection is a hint only
        detected = None
    resolved = normalize_language_id(detected) if detected else None
    return resolved or MING_DEFAULT_LANGUAGE


# -- delivery controls (SpeechRequest emotion / speaking_rate / pitch / volume / reference_mode / instructions) --------

# The structured caption's values (ming/prompt.py BASIC_ATTRIBUTE_VALUES / EMOTION_VALUES) for the request's English
# control values.
MING_EMOTIONS = {'happy': '高兴', 'sad': '悲伤', 'angry': '愤怒', 'fearful': '恐惧', 'disgusted': '厌恶',
                 'surprised': '惊讶', 'neutral': '中性'}
MING_SPEEDS = {'slow': '慢速', 'medium': '中速', 'fast': '快速'}
MING_LEVELS = {'low': '低', 'medium': '中', 'high': '高'}
# reference_mode 'auto' (or unset) with a structured control set: upstream clones EMOTION / BASIC from the speaker
# embedding only, because the reference latents carry the reference's own delivery. Without one: the full clone.
# Change this one constant after listening tests if 'full' turns out better for our cloned voices.
AUTO_REFERENCE_MODE_WITH_CONTROLS = 'speaker'


def ming_instruction(request: Any) -> str | None:
    """The assistant-side caption of a request: the structured EMOTION / BASIC JSON, else the free-form
    ``instructions``, else None. Raises ValueError when both are set (upstream never combines them).

    Emotion alone stays an emotion-only caption. Any of speaking_rate / pitch / volume makes it a BASIC caption, the
    missing ones filled with the medium value (upstream's BASIC always sends all three)."""
    from .domain.models import delivery_controls_conflict
    from .ming.prompt import build_structured_instruction, normalize_instruction

    conflict = delivery_controls_conflict(request)
    if conflict:
        raise ValueError(conflict)
    emotion = getattr(request, 'emotion', None)
    rate = getattr(request, 'speaking_rate', None)
    pitch = getattr(request, 'pitch', None)
    volume = getattr(request, 'volume', None)
    controls: dict[str, str] = {}
    if emotion is not None:
        controls['emotion'] = MING_EMOTIONS[emotion]
    if (rate, pitch, volume) != (None, None, None):
        controls['speed'] = MING_SPEEDS[rate or 'medium']
        controls['pitch'] = MING_LEVELS[pitch or 'medium']
        controls['volume'] = MING_LEVELS[volume or 'medium']
    if controls:
        return build_structured_instruction(**controls)
    return normalize_instruction(getattr(request, 'instructions', None))


def resolve_reference_mode(request: Any) -> str:
    """'full' (reference latents + transcript + speaker embedding) or 'speaker' (speaker embedding only).
    An explicit reference_mode wins; 'auto' / unset follows AUTO_REFERENCE_MODE_WITH_CONTROLS when a structured
    control is set, else 'full'."""
    from .domain.models import STRUCTURED_DELIVERY_FIELDS

    mode = getattr(request, 'reference_mode', None) or 'auto'
    if mode in ('full', 'speaker'):
        return mode
    if any(getattr(request, key, None) is not None for key in STRUCTURED_DELIVERY_FIELDS):
        return AUTO_REFERENCE_MODE_WITH_CONTROLS
    return 'full'


def _decode_audio(raw: bytes) -> tuple[np.ndarray, int]:
    import soundfile

    audio, sample_rate = soundfile.read(io.BytesIO(raw), dtype='float32', always_2d=False)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio, int(sample_rate)


def _ref_audio_bytes(ref_audio: str) -> bytes:
    """Bytes of an inline reference: a local file path or a (data URI) base64 string."""
    value = ref_audio.strip()
    if value.startswith('data:'):
        value = value.split(',', 1)[1] if ',' in value else ''
    else:
        path = Path(value)
        try:
            if len(value) < 4096 and path.is_file():
                return path.read_bytes()
        except OSError:
            pass
    try:
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise RuntimeError('ref_audio must be a readable local file path or base64 audio.') from exc


def _default_engine_factory(**kwargs: Any) -> Any:
    from .ming.engine import MingEngine

    return MingEngine(**kwargs)


class MingSynthesizer:
    # stream_batch exists and serves every task type; the queue streams Ming batches natively.
    supports_native_streaming = True
    # The queue may dispatch further batches while a native stream batch runs: they join the engine's batch.
    supports_concurrent_batches = True
    uses_voice_profiles = True
    # What a subclass for another slot engine changes (Audio8Synthesizer).
    engine_id = 'ming'
    engine_label = 'Ming'
    base_alias = MING_BASE_ALIAS

    def __init__(self, settings: Settings, store: InMemoryStore | None, *,
                 engine_factory: Callable[..., Any] | None = None) -> None:
        self.settings = settings
        self.store = store
        self._read_settings()
        self._engine_factory = engine_factory or _default_engine_factory
        self._engine: Any = None
        self._loaded_model_id: str | None = None
        self._load_lock = threading.Lock()
        self._ensure_lock: asyncio.Lock | None = None
        self._ensure_loop: Any = None
        self._warm_ms = 0
        self._voice_keys: set[str] = set()
        self._voice_lock = threading.Lock()
        self._request_prompts = RequestPrompts()
        self._streams_lock = threading.Lock()
        self._job_streams: dict[str, set[Any]] = {}
        # Batches between taking the engine and submitting their rows (guarded by _streams_lock): free_memory must
        # not close the engine under them.
        self._submitting = 0

    # -- capabilities ----------------------------------------------------------------------------------------------

    @property
    def capacity_profile(self) -> dict[str, Any]:
        # The loaded engine's slots; unloaded, the configured ones (the next load uses them).
        slots = self.max_slots if self._engine is not None else self._configured_slots()
        return self._capacity(slots)

    def _capacity(self, slots: int) -> dict[str, Any]:
        return ming_capacity_profile(slots)

    def _configured_slots(self) -> int:
        return int(self.settings.ming_max_slots)

    def _read_settings(self) -> None:
        """Settings an admin changed (a preset, the settings page) apply at every load, i.e. after Reload too."""
        self.model_id = self.settings.ming_model_id
        self.max_slots = self._configured_slots()
        self.sample_rate = int(self.settings.ming_output_sample_rate)

    def _model_dir(self) -> Path:
        return Path(self.settings.ming_model_dir)

    # -- model lifecycle -------------------------------------------------------------------------------------------

    def _engine_kwargs(self) -> dict[str, Any]:
        settings = self.settings
        data_dir = getattr(settings, 'data_dir', None)
        kwargs: dict[str, Any] = {
            'model_dir': Path(settings.ming_model_dir),
            'device': normalize_runtime_device(getattr(settings, 'preferred_device', None)),
            'max_slots': self.max_slots,
            'cuda_graphs': bool(settings.ming_cuda_graphs),
            'output_sample_rate': self.sample_rate,
            'first_chunk_latents': int(settings.ming_first_chunk_latents),
            'max_chunk_latents': int(settings.ming_max_chunk_latents),
            'fragment_max_chars': int(settings.ming_fragment_max_chars),
        }
        if data_dir:
            # GEMM kernel plans (ming/fast.py) persist next to the server data, not inside the model folder.
            kwargs['plan_cache'] = Path(data_dir) / 'ming_linear_plans.json'
        return kwargs

    def _load_sync(self) -> int:
        with self._load_lock:
            if self._engine is not None:
                return 0
            model_dir = self._model_dir()
            if not (model_dir / 'config.json').exists():
                raise RuntimeError(f'{self.engine_label} checkpoint not found at {model_dir}. '
                                   f'Download {self.model_id} there first.')
            started = time.perf_counter()
            self._read_settings()
            self._reset_process_kernel_choices()
            engine = self._engine_factory(**self._engine_kwargs())
            engine.load()
            self._engine = engine
            self._loaded_model_id = self.base_alias
            with self._voice_lock:
                self._voice_keys.clear()
            # The default voice's prompt is what most requests need first: encode it now, not in the first request.
            # One short render runs the first-call paths (tokenizer, pinned staging, resampler) here too.
            profile = self._warmup_voice_profile()
            try:
                prompt = self._prompt_from_profile(engine, profile, profile.ref_text) if profile is not None else None
                self._warmup_render(engine, prompt, MING_DEFAULT_LANGUAGE)
            except Exception as exc:  # noqa: BLE001 - only a head start
                logger.warning('%s: load warmup failed (non-critical): %s', self.engine_id, g3_debug.describe(exc))
            self._warm_ms = int((time.perf_counter() - started) * 1000)
            stats = engine.stats() if hasattr(engine, 'stats') else {}
            logger.info(
                '%s loaded dir=%s device=%s slots=%s graphs=%s rate=%s load_ms=%s vram_reserved_mb=%s', self.engine_id,
                model_dir, self._engine_kwargs().get('device', 'cpu'), self.max_slots, stats.get('cuda_graphs'),
                self.sample_rate, self._warm_ms, stats.get('vram_reserved_mb'),
            )
            return self._warm_ms

    def _warmup_render(self, engine: Any, prompt: Any, language: str) -> None:
        engine.render(WARMUP_TEXT, prompt=prompt, language=language, seed=MING_DEFAULT_SEED)

    @staticmethod
    def _reset_process_kernel_choices() -> None:
        """Undo process-wide kernel choices another engine made, before the CUDA graphs are captured.

        OmniVoice puts cuDNN first in the SDPA backend order when it loads. After a live switch OmniVoice -> Ming the
        graphs would capture cuDNN attention and render (equally valid, but) different audio than a Ming-only
        process. The default order keeps Ming's output the same however the process got here; OmniVoice sets its
        order again on its next load."""
        import sys

        torch = sys.modules.get('torch')
        if torch is None:
            return
        try:
            from .runtime_v2 import apply_sdpa_backend_preference

            apply_sdpa_backend_preference(torch, False)
        except Exception as exc:  # noqa: BLE001
            logger.warning('ming: could not restore the default SDPA backend order: %s', exc)

    def _lock_for_loop(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._ensure_lock is None or self._ensure_loop is not loop:
            self._ensure_lock = asyncio.Lock()
            self._ensure_loop = loop
        return self._ensure_lock

    async def ensure_model(self, requested_model: str | None) -> tuple[str, int]:
        # Any model id is served by the one checkpoint (benchmark / WER services submit OmniVoice ids directly).
        if self._engine is not None:
            return self.base_alias, 0
        async with self._lock_for_loop():
            if self._engine is not None:
                return self.base_alias, 0
            warm_ms = await asyncio.to_thread(self._load_sync)
            return self.base_alias, warm_ms

    def resident_models(self) -> set[str]:
        return {self.base_alias, self.model_id} if self._engine is not None else set()

    async def preload(self, requested_model: str | None = None) -> tuple[str, int]:
        return await self.ensure_model(requested_model)

    async def warmup(self, requested_model: str | None = None, request: Any = None) -> tuple[str, int]:
        """Load (CUDA graphs are captured at load) and render one short clone sentence with the default voice."""
        _, load_ms = await self.ensure_model(requested_model)
        started = time.perf_counter()
        voice = getattr(request, 'voice', None) if request is not None else None
        language = getattr(request, 'language', None) if request is not None else None

        def run() -> None:
            engine = self._engine
            if engine is None:
                return
            profile = self._resolve_voice_profile(voice) or self._warmup_voice_profile()
            if profile is None:
                logger.info('%s warmup without a voice prompt (no saved voice profile with ref_text)', self.engine_id)
            prompt = self._prompt_from_profile(engine, profile, profile.ref_text) if profile is not None else None
            self._warmup_render(engine, prompt, ming_language(language, WARMUP_TEXT))

        try:
            await asyncio.to_thread(run)
        except Exception as exc:  # noqa: BLE001
            logger.warning('%s warmup failed (non-critical): %s', self.engine_id, g3_debug.describe(exc))
        return self.base_alias, load_ms + int((time.perf_counter() - started) * 1000)

    def _close_sync(self, *, only_if_idle: bool = False) -> bool:
        """Close the engine. only_if_idle: only when no row renders and no batch is submitting (checked atomically
        with taking the engine away, so a batch that already holds it cannot lose it). Returns whether it closed."""
        with self._load_lock:
            with self._streams_lock:
                if only_if_idle and (self._submitting or self._busy()):
                    return False
                engine, self._engine = self._engine, None
            self._loaded_model_id = None
            with self._voice_lock:
                self._voice_keys.clear()
            if engine is not None:
                try:
                    engine.close()
                finally:
                    del engine
            gc.collect()
            try:
                import sys

                torch = sys.modules.get('torch')
                if torch is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception as exc:  # noqa: BLE001
                logger.warning('%s: CUDA cache release failed: %s', self.engine_id, exc)
            return True

    async def unload(self) -> tuple[str, int]:
        await asyncio.to_thread(self._close_sync)
        return self.base_alias, 0

    async def reload(self, requested_model: str | None = None) -> tuple[str, int]:
        await self.unload()
        return await self.ensure_model(requested_model)

    def _busy(self) -> bool:
        engine = self._engine
        if engine is None:
            return False
        try:
            stats = engine.stats()
        except Exception:  # noqa: BLE001
            return True
        return bool(stats.get('active_rows') or stats.get('pending_rows'))

    async def free_memory(self) -> dict[str, int | str | bool | None]:
        """Release the engine's CUDA memory (weights, KV slots, graphs) when it is idle; it reloads on demand."""
        device = getattr(self.settings, 'preferred_device', None)
        before = await asyncio.to_thread(query_nvidia_smi, device)
        if await asyncio.to_thread(self._close_sync, only_if_idle=True):
            message = f'{self.engine_label} engine closed and its CUDA memory released; it reloads with the next request.'
        else:
            message = f'{self.engine_label} engine is rendering; CUDA memory stays allocated (retry when idle).'
        after = await asyncio.to_thread(query_nvidia_smi, device)
        before_used = int(before.get('memory_used_mb') or 0)
        after_used = int(after.get('memory_used_mb') or 0)
        return {
            'ok': True,
            'message': message,
            'memory_before_mb': before_used,
            'memory_after_mb': after_used,
            'memory_total_mb': int(after.get('memory_total_mb') or before.get('memory_total_mb') or 0),
            'released_mb': max(0, before_used - after_used),
        }

    def runtime_info(self) -> dict[str, Any]:
        engine = self._engine
        stats: dict[str, Any] = {}
        if engine is not None:
            try:
                stats = dict(engine.stats())
            except Exception as exc:  # noqa: BLE001
                stats = {'error': str(exc)}
        return {
            'engine': 'ming',
            'model_id': self.model_id,
            'model_dir': str(self.settings.ming_model_dir),
            'loaded': engine is not None,
            'max_slots': self.max_slots,
            'cuda_graphs': bool(self.settings.ming_cuda_graphs),
            'output_sample_rate': self.sample_rate,
            'first_chunk_latents': int(self.settings.ming_first_chunk_latents),
            'max_chunk_latents': int(self.settings.ming_max_chunk_latents),
            'engine_stats': stats,
            'attention_backend': 'sdpa' if engine is not None else None,
            'attention_backend_note': 'Ming engine: torch SDPA with CUDA graphs' if stats.get('cuda_graphs') else None,
        }

    def duration_ms(self, text: str) -> int:
        # Ming speaks German at roughly 14 characters per second (same envelope as the OmniVoice estimate).
        return max(500, int(len(text or '') * 70))

    def pcm_to_wav(self, pcm: bytes, *, sample_rate: int | None = None) -> bytes:
        buffer = io.BytesIO()
        with wave.open(buffer, 'wb') as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate or self.sample_rate)
            wav_file.writeframes(pcm)
        return buffer.getvalue()

    # -- voices ----------------------------------------------------------------------------------------------------

    def _profiles(self) -> list[VoiceProfileRecord]:
        return list(getattr(self.store, 'voice_profiles', {}).values()) if self.store is not None else []

    def _resolve_voice_profile(self, voice_name: str | None) -> VoiceProfileRecord | None:
        if not voice_name:
            return None
        for profile in self._profiles():
            if profile.voice_id == voice_name or profile.name == voice_name:
                return profile
        return None

    def _warmup_voice_profile(self) -> VoiceProfileRecord | None:
        """The configured default voice when it can clone, else the first profile that can (OmniVoice's rule)."""
        usable = [p for p in self._profiles() if p.audio_bytes and (p.ref_text or '').strip()]
        default_voice = (getattr(self.settings, 'default_voice', '') or '').strip()
        if default_voice:
            lowered = default_voice.casefold()
            profile = next((p for p in usable if default_voice in (p.voice_id, p.name)), None) or next(
                (p for p in usable if lowered in (p.voice_id.casefold(), str(p.name or '').casefold())), None
            )
            if profile is not None:
                return profile
        return usable[0] if usable else None

    def _sync_voice_cache(self, engine: Any) -> None:
        """Drop our encoded prompts once the router cleared store.prompt_cache (voice created / deleted)."""
        cache = getattr(self.store, 'prompt_cache', None)
        if cache is None or _CACHE_MARKER in cache:
            return
        with self._voice_lock:
            stale, self._voice_keys = self._voice_keys, set()
        for key in stale:
            try:
                engine.drop_voice(key)
            except Exception:  # noqa: BLE001
                pass
        cache[_CACHE_MARKER] = True

    def _voice_prompt(self, engine: Any, key: str, raw: bytes, ref_text: str, voice_id: str | None = None) -> Any:
        # Decoding a reference WAV takes about a millisecond; the engine returns its cached prompt for a known key.
        audio, sample_rate = _decode_audio(raw)
        prompt = engine.voice_prompt(key, audio, sample_rate, ref_text, seed=MING_PROMPT_SEED)
        with self._voice_lock:
            self._voice_keys.add(key)
        return prompt

    def _prompt_from_profile(self, engine: Any, profile: VoiceProfileRecord, ref_text: str) -> Any:
        self._sync_voice_cache(engine)
        raw = profile.audio_bytes or b''
        key = '|'.join([self.engine_id, self.model_id, profile.voice_id, hashlib.sha1(raw).hexdigest(), ref_text])
        current = getattr(self.store, 'voice_profiles', {}).get(profile.voice_id)
        is_current = current is not None and current.revision == profile.revision
        prompt = self._voice_prompt(engine, key, raw, ref_text, profile.voice_id if is_current else None)
        if not is_current:
            # A deleted or replaced revision must not stay in the engine cache; Audio8 writes the codes to disk.
            try:
                engine.drop_voice(key)
            except Exception:  # noqa: BLE001
                pass
            with self._voice_lock:
                self._voice_keys.discard(key)
        elif ref_text != (profile.ref_text or '').strip():
            self._request_prompts.used(key)
        return prompt

    def prune_request_prompts(self, max_age_s: float) -> None:
        """Drop the voice prompts made from request content that were not used for max_age_s; saved voices stay. A row
        that renders right now keeps its own reference to the prompt."""
        def forget(key: str) -> None:
            engine = self._engine
            if engine is not None:
                engine.drop_voice(key)
            with self._voice_lock:
                self._voice_keys.discard(key)

        self._request_prompts.drop(max_age_s, forget)

    def _prompt_for(self, engine: Any, request: Any) -> Any:
        """The engine voice prompt of a request, or None for plain (uncloned) synthesis."""
        binding = getattr(request, '_voice_binding', None)
        profile = binding.profile if binding is not None else self._resolve_voice_profile(getattr(request, 'voice', None))
        if profile is not None and profile.audio_bytes:
            ref_text = (getattr(request, 'ref_text', None) or profile.ref_text or '').strip()
            if not ref_text:
                raise RuntimeError(f'{self.engine_label} voice cloning requires ref_text for saved voice profiles.')
            return self._prompt_from_profile(engine, profile, ref_text)
        ref_audio = getattr(request, 'ref_audio', None)
        if ref_audio:
            ref_text = (getattr(request, 'ref_text', None) or '').strip()
            if not ref_text:
                raise RuntimeError(f'{self.engine_label} voice cloning requires ref_text with ref_audio.')
            self._sync_voice_cache(engine)
            raw = _ref_audio_bytes(ref_audio)
            key = '|'.join([self.engine_id, self.model_id, 'inline', hashlib.sha1(raw).hexdigest(), ref_text])
            prompt = self._voice_prompt(engine, key, raw, ref_text)
            self._request_prompts.used(key)
            return prompt
        return None

    # -- rendering -------------------------------------------------------------------------------------------------

    @staticmethod
    def _seed(request: Any) -> int:
        seed = getattr(request, 'seed', None)
        return MING_DEFAULT_SEED if seed is None else int(seed)

    def _submit_row(self, engine: Any, item: BatchSynthesisItem) -> Any:
        """Instruction and reference mode are per row: rows with different delivery controls share the batch."""
        instruction = ming_instruction(item.request)
        return engine.submit(
            item.text,
            prompt=self._prompt_for(engine, item.request),
            language=ming_language(getattr(item.request, 'language', None), item.text),
            seed=self._seed(item.request),
            row_id=f'{item.job_id}:{item.sentence_index}',
            instruction=instruction,
            acoustic_prompt=resolve_reference_mode(item.request) == 'full',
        )

    def _submit_items(self, engine: Any, items: list[BatchSynthesisItem]) -> list[Any]:
        """Resolve each voice and submit each row on its own: a batch mixes unrelated requests, so a bad voice (or an
        over-long prompt) fails only its own item. Each entry is the engine stream, or that item's exception."""
        streams: list[Any] = []
        try:
            for item in items:
                try:
                    stream = self._submit_row(engine, item)
                except Exception as exc:  # noqa: BLE001 - reported for this item only
                    logger.warning('%s: sentence %s:%s rejected: %s', self.engine_id, item.job_id, item.sentence_index,
                                   g3_debug.describe(exc))
                    streams.append(exc)
                    continue
                streams.append(stream)
                with self._streams_lock:
                    self._job_streams.setdefault(item.job_id, set()).add(stream)
        except BaseException:
            self._cancel_streams(items[: len(streams)], streams)
            raise
        return streams

    def _acquire_and_submit(self, items: list[BatchSynthesisItem]) -> tuple[Any, list[Any]]:
        """Take the engine (loading it again when free_memory closed it meanwhile) and submit the rows, counted as
        submitting so free_memory cannot close the engine in between."""
        while True:
            with self._streams_lock:
                engine = self._engine
                if engine is not None:
                    self._submitting += 1
            if engine is None:
                self._load_sync()
                continue
            try:
                return engine, self._submit_items(engine, items)
            finally:
                with self._streams_lock:
                    self._submitting -= 1

    def _cancel_streams(self, items: list[BatchSynthesisItem], streams: list[Any]) -> None:
        for item, stream in zip(items, streams):
            if isinstance(stream, BaseException):
                continue
            try:
                if not getattr(stream, 'done', False):
                    stream.cancel()
            except Exception:  # noqa: BLE001
                logger.exception('%s: cancelling a row failed', self.engine_id)
            with self._streams_lock:
                rows = self._job_streams.get(item.job_id)
                if rows is not None:
                    rows.discard(stream)
                    if not rows:
                        self._job_streams.pop(item.job_id, None)

    def cancel_job(self, job_id: str) -> int:
        """Stop every engine row of a job (cancelled or failed in the queue); their streams end at the next step."""
        with self._streams_lock:
            streams = list(self._job_streams.get(job_id, ()))
        for stream in streams:
            try:
                stream.cancel()
            except Exception:  # noqa: BLE001
                logger.exception('%s: cancelling job %s failed', self.engine_id, job_id)
        return len(streams)

    async def render_batch(self, items: list[BatchSynthesisItem], trim_after: bool = True) -> list[BatchSynthesisResult]:
        """All sentences render together in the engine's batch; each comes back whole (silence already trimmed)."""
        if not items:
            return []
        parts: dict[tuple[str, int], list[bytes]] = {(item.job_id, item.sentence_index): [] for item in items}
        sample_rate = self.sample_rate
        async for results in self.stream_batch(items):
            for result in results:
                if result.error:
                    raise RuntimeError(result.error)
                sample_rate = result.sample_rate
                if result.pcm:
                    parts[(result.job_id, result.sentence_index)].append(result.pcm)
        out = []
        for item in items:
            pcm = b''.join(parts[(item.job_id, item.sentence_index)])
            out.append(
                BatchSynthesisResult(
                    job_id=item.job_id,
                    sentence_index=item.sentence_index,
                    sample_rate=sample_rate,
                    pcm=pcm,
                    duration_ms=int(len(pcm) / 2 / sample_rate * 1000),
                )
            )
        return out

    async def stream_batch(
        self,
        items: list[BatchSynthesisItem],
        chunk_size: int | None = None,
        overlap: int | None = None,
    ) -> AsyncIterator[list[BatchSynthesisResult]]:
        """Stream every sentence of the batch: each engine chunk is forwarded as soon as it is decoded.

        Chunks of different sentences arrive interleaved; each yielded list holds what arrived since the previous
        yield. A sentence ends with one empty result carrying ``sentence_finished=True``; the queue re-orders by
        sentence index. Closing the generator cancels the rows still rendering. ``chunk_size`` / ``overlap`` are
        OmniVoice knobs; the engine's chunk schedule (ming_first_chunk_latents / ming_max_chunk_latents) applies.
        """
        if not items:
            return
        if self._engine is None:
            await self.ensure_model(None)
        loop = asyncio.get_running_loop()
        submit = loop.run_in_executor(None, self._acquire_and_submit, items)
        try:
            engine, streams = await asyncio.shield(submit)
        except asyncio.CancelledError:
            # The rows may still get submitted after we stop waiting: cancel them once they exist.
            def cleanup(future: 'asyncio.Future[tuple[Any, list[Any]]]') -> None:
                if not future.cancelled() and future.exception() is None:
                    self._cancel_streams(items, future.result()[1])

            submit.add_done_callback(cleanup)
            raise
        sample_rate = int(getattr(engine, 'output_sample_rate', self.sample_rate) or self.sample_rate)
        out: asyncio.Queue[tuple[int, Any]] = asyncio.Queue()

        def post(index: int, payload: Any) -> None:
            try:
                loop.call_soon_threadsafe(out.put_nowait, (index, payload))
            except RuntimeError:  # event loop closed (shutdown)
                pass

        def pump(index: int, stream: Any) -> None:
            try:
                for chunk in stream:
                    post(index, _float_to_pcm16(chunk))
            except BaseException as exc:  # noqa: BLE001 - surfaced to the consumer
                post(index, exc)
            finally:
                post(index, _DONE)

        for index, stream in enumerate(streams):
            if isinstance(stream, BaseException):
                post(index, stream)
                post(index, _DONE)
                continue
            threading.Thread(target=pump, args=(index, stream), name=f'{self.engine_id}-pump-{index}', daemon=True).start()

        finished = 0
        errors: dict[int, BaseException] = {}
        try:
            while finished < len(items):
                batch = [await out.get()]
                while not out.empty():
                    batch.append(out.get_nowait())
                results: list[BatchSynthesisResult] = []
                for index, payload in batch:
                    item = items[index]
                    if isinstance(payload, BaseException):
                        errors.setdefault(index, payload)
                        continue
                    if payload is _DONE:
                        finished += 1
                        # A failed row ends like any other but carries its error: only its own job fails.
                        exc = errors.get(index)
                        results.append(
                            BatchSynthesisResult(
                                job_id=item.job_id,
                                sentence_index=item.sentence_index,
                                sample_rate=sample_rate,
                                pcm=b'',
                                duration_ms=0,
                                sentence_finished=True,
                                error=(str(exc) or type(exc).__name__) if exc is not None else None,
                            )
                        )
                        continue
                    if index in errors:
                        continue
                    results.append(
                        BatchSynthesisResult(
                            job_id=item.job_id,
                            sentence_index=item.sentence_index,
                            sample_rate=sample_rate,
                            pcm=payload,
                            duration_ms=int(len(payload) / 2 / sample_rate * 1000),
                        )
                    )
                yield results
        finally:
            self._cancel_streams(items, streams)
