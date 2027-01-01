from __future__ import annotations

import copy
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping

from pydantic import Field, PrivateAttr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .audio8.variants import AUDIO8_VARIANTS

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODELS_ROOT = PROJECT_ROOT / 'models'
DEFAULT_FRONTEND_DIST = PROJECT_ROOT / 'frontend' / 'dist'
DEFAULT_DATA_DIR = PROJECT_ROOT / 'data'

RUNTIME_SETTINGS_FILE = 'runtime_settings.json'
# Shared by the Audio8 engines, read when one loads (switch, reload or restart). Same names in the settings PUT.
AUDIO8_SETTINGS_FIELDS = (
    'audio8_max_slots',
    'audio8_cuda_graphs',
    'audio8_output_sample_rate',
    'audio8_first_chunk_frames',
    'audio8_chunk_frames',
    'audio8_fragment_max_chars',
    'audio8_temperature',
    'audio8_top_p',
    'audio8_top_k',
    'audio8_onnx_workers',
    'audio8_onnx_threads',
    'audio8_onnx_first_chunk_frames',
    'audio8_onnx_chunk_frames',
)
RUNTIME_SETTINGS_FIELDS = {
    'active_model',
    # The models the server loads and serves, each with its own overrides (MODEL_OVERRIDE_FIELDS). Old files
    # without it serve [active_model] (model_routing.loaded_entries), exactly as before.
    'loaded_models',
    'default_voice',
    'models_root_dir',
    'whisper_base_url',
    'whisper_path',
    'vllm_base_url',
    'vllm_model',
    'wer_concurrency',
    'wer_transcription_concurrency',
    'retention_days',
    'max_queue_size',
    'allow_model_downloads',
    'preferred_device',
    'attention_implementation',
    'enable_flashinfer',
    'torch_dtype',
    'compile_model',
    'compile_cudagraphs',
    'sdpa_prefer_cudnn',
    'packed_cfg',
    'cuda_graph_max_rows',
    'packed_length_bucket',
    'stream_first_preempt',
    'cudagraph_skip_dynamic_graphs',
    'cuda_memory_trim_after_batch',
    'cuda_memory_trim_idle_delay_s',
    'warmup_on_startup',
    'frontend_poll_interval_ms',
    'frontend_theme',
    'sentence_chunking',
    'short_sentence_merge_max_chars',
    'following_sentence_merge_min_chars',
    'max_parallel_requests',
    'max_batch_size',
    'batch_wait_ms',
    'vram_budget_mb',
    'max_input_chars',
    'stream_chunk_ms',
    'stream_prebuffer_ms',
    'num_step',
    'guidance_scale',
    'duration',
    't_shift',
    'denoise',
    'preprocess_prompt',
    'postprocess_output',
    'audio_chunk_duration',
    'audio_chunk_threshold',
    'position_temperature',
    'class_temperature',
    'text_optimization_default',
    'table_speech_default',
    # Engine selection (live switch: POST /api/admin/runtime/backend). An explicit
    # OMNIVOICE_TTS_RUNTIME_BACKEND env var still wins over the saved value at startup.
    'runtime_backend',
    'ming_model_id',
    'ming_model_dir',
    'ming_max_slots',
    'ming_cuda_graphs',
    'ming_output_sample_rate',
    'ming_first_chunk_latents',
    'ming_max_chunk_latents',
    # Read when the Phonon engines load (switch, reload or restart).
    'phonon_lang',
    'phonon_quant',
    'phonon_workers',
    'phonon_threads',
    *AUDIO8_SETTINGS_FIELDS,
    # {engine id: its ENGINE_TUNED_FIELDS values}. The flat keys stay the active engine's values.
    'engine_profiles',
}
# Saved as str, loaded back as Path.
PATH_SETTINGS_FIELDS = {'models_root_dir', 'ming_model_dir'}
RUNTIME_BACKENDS = ('omnivoice', 'phonon', 'ming', *AUDIO8_VARIANTS, 'mock')
RUNTIME_BACKEND_ENV = 'OMNIVOICE_TTS_RUNTIME_BACKEND'
# Fields whose good value depends on the engine (Ming wants 16 parallel requests, OmniVoice a batch window). They move
# with the engine on a switch (engine_profiles); every other field is shared or read by one engine only. The audio8_*
# keys are read by three engines and each has its own tiers, so they are tuned per engine like max_parallel_requests,
# which has to match the slots.
ENGINE_TUNED_FIELDS = (
    'max_parallel_requests',
    'max_batch_size',
    'batch_wait_ms',
    'vram_budget_mb',
    'stream_chunk_ms',
    'stream_prebuffer_ms',
    'preferred_device',
    'audio8_max_slots',
    'audio8_cuda_graphs',
    'audio8_first_chunk_frames',
    'audio8_chunk_frames',
)

# Settings a loaded_models entry may set for its own model; a missing key uses the global value. They are read when that
# model loads (device, precision, attention, compile, packed decoding), when it renders (generation defaults) or when
# the queue plans its batches (batch size, VRAM budget). compile_cudagraphs, cudagraph_skip_dynamic_graphs and
# sdpa_prefer_cudnn stay global: they set process-wide torch/Inductor state that every model shares.
MODEL_OVERRIDE_FIELDS = (
    'preferred_device',
    'torch_dtype',
    'attention_implementation',
    'enable_flashinfer',
    'compile_model',
    'packed_cfg',
    'cuda_graph_max_rows',
    'packed_length_bucket',
    'num_step',
    'guidance_scale',
    't_shift',
    'position_temperature',
    'class_temperature',
    'max_batch_size',
    'vram_budget_mb',
)
# Short names an entry may use instead (the admin API and hand-edited files).
MODEL_OVERRIDE_ALIASES = {'device': 'preferred_device', 'dtype': 'torch_dtype'}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix='OMNIVOICE_TTS_', case_sensitive=False)

    app_name: str = 'G3_OmniVoice Server'
    host: str = '0.0.0.0'
    port: int = 8091
    # The suite runs on one box, so G3_WHISPER is local by default; Docker sets OMNIVOICE_TTS_WHISPER_BASE_URL.
    whisper_base_url: str | None = 'http://127.0.0.1:7861'
    whisper_path: str = ''
    vllm_base_url: str = 'http://192.168.20.126:8000'
    # Empty or 'auto' = the model that is loaded at vllm_base_url right now (llm_model.py).
    vllm_model: str = ''
    wer_concurrency: int = Field(default=4, ge=1, le=64)
    wer_transcription_concurrency: int = Field(default=16, ge=1, le=64)
    # Audio codec tokenizer used by the finetune preprocess step (extract_audio_tokens).
    # Defaults to the same Higgs-Audio-V2 tokenizer the runtime uses for voice cloning;
    # point at a local snapshot dir to stay fully offline.
    finetune_audio_tokenizer: str = 'eustlb/higgs-audio-v2-tokenizer'
    active_model: str = 'k2-fsa/OmniVoice-Base'
    # [{'id': <catalog id>, <MODEL_OVERRIDE_FIELDS key>: value, ...}]. Empty = [{'id': active_model}].
    loaded_models: list[dict[str, Any]] = Field(default_factory=list)
    # Base clones a saved voice profile; this one must exist (matched by name or voice_id).
    default_voice: str = 'SonjaV2'
    supported_models: list[str] = Field(
        default_factory=lambda: [
            'k2-fsa/OmniVoice-AutoVoice',
            'k2-fsa/OmniVoice-VoiceDesign',
            'k2-fsa/OmniVoice-Base',
        ]
    )
    built_in_voices: list[str] = Field(
        default_factory=lambda: ['Auto Voice']
    )
    models_root_dir: Path = Field(default=DEFAULT_MODELS_ROOT)
    frontend_dist_dir: Path = Field(default=DEFAULT_FRONTEND_DIST)
    data_dir: Path = Field(default=DEFAULT_DATA_DIR)
    runtime_backend: str = 'omnivoice'
    # runtime_backend='phonon' serves Gradium Phonon (ptts package) from this checkpoint folder instead of OmniVoice.
    # Gated repos need the checkpoint downloaded beforehand; the server never reads HF_TOKEN itself.
    phonon_model_id: str = 'gradium/phonon-40m-multilingual'
    phonon_model_dir: Path = Field(default=DEFAULT_MODELS_ROOT / 'phonon-40m-multilingual')
    phonon_lang: str = 'de'
    phonon_quant: str = 'q8'
    # Engine instances, one sentence per engine at a time. Each holds its own weights and thread pool.
    phonon_workers: int = Field(default=2, ge=1, le=16)
    # Rust thread-pool size per engine (RAYON_NUM_THREADS). 0 = cpu_count // (2 * phonon_workers). Left at the
    # runtime default (one pool per core per engine), the engines oversubscribe the CPU and run ~3x slower.
    phonon_threads: int = Field(default=0, ge=0, le=64)
    # runtime_backend='ming' serves inclusionAI Ming-3.0-tts 0.5B (MIT) from this folder (ming/ package,
    # MingSynthesizer in ming_runtime.py). Voice profiles clone through the '...-Base' alias.
    ming_model_id: str = 'inclusionAI/Ming-3.0-tts-0.5B'
    ming_model_dir: Path = Field(default=DEFAULT_MODELS_ROOT / 'Ming-3.0-tts-0.5b')
    # Rows the engine decodes at once (continuous batching: new rows join at the next LM step).
    ming_max_slots: int = Field(default=16, ge=1, le=64)
    # CUDA graphs for the per-step LM/flow-head/decoder launches (the eager loop is launch-bound).
    ming_cuda_graphs: bool = True
    # 24000 keeps the client contract (raw /v1/audio/speech PCM is 24 kHz); 44100 is the native rate.
    ming_output_sample_rate: Literal[24000, 44100] = 24000
    # Latents (80 ms each) in the first streamed chunk of a sentence (time to first audio) and in later chunks.
    ming_first_chunk_latents: int = Field(default=2, ge=1, le=8)
    ming_max_chunk_latents: int = Field(default=8, ge=1, le=32)
    # Longest text piece Ming renders in one go (semantic length). Sentences are kept whole up to this size, so a
    # sentence is not cut at a comma mid-way; 24 is upstream's default, which splits at most commas.
    ming_fragment_max_chars: int = Field(default=24, ge=8, le=400)
    # Audio8 engines (audio8/ package, Audio8Synthesizer in audio8_runtime.py). The models live in
    # models_root_dir/<folder of audio8/variants.py>. Rows the engine renders at once; new rows join at the next step.
    audio8_max_slots: int = Field(default=32, ge=1, le=64)
    audio8_cuda_graphs: bool = True
    # 44100 is the native rate; 24000 resamples with one stateful resampler per row like Ming.
    audio8_output_sample_rate: Literal[24000, 44100] = 44100
    # Code frames (46 ms each) in the first streamed chunk of a sentence and in later chunks.
    audio8_first_chunk_frames: int = Field(default=4, ge=1, le=12)
    audio8_chunk_frames: int = Field(default=12, ge=1, le=32)
    # Longest text piece Audio8 renders in one go, in characters. The model sometimes drops a clause of a long sentence,
    # and a cut in mid-sentence can cost a misread word instead (audio8/text.py has the numbers).
    audio8_fragment_max_chars: int = Field(default=200, ge=24, le=400)
    # Sampling of the semantic token and the codebooks (model card values).
    audio8_temperature: float = Field(default=0.8, gt=0, le=2)
    audio8_top_p: float = Field(default=0.95, gt=0, le=1)
    audio8_top_k: int = Field(default=50, ge=1, le=1024)
    # audio8_onnx (CPU, audio8/onnx_engine.py). Rows rendering at once; each has one LM thread and a decoder thread pool.
    audio8_onnx_workers: int = Field(default=2, ge=1, le=16)
    # Codec threads per worker. 0 = the physical cores left after the LM threads, split over the workers.
    audio8_onnx_threads: int = Field(default=0, ge=0, le=64)
    # Code frames (46 ms each) in the first streamed chunk and the least in later ones. The CPU decodes far slower than
    # the GPU, so the first chunk has to last until the next one is decoded.
    audio8_onnx_first_chunk_frames: int = Field(default=6, ge=1, le=32)
    audio8_onnx_chunk_frames: int = Field(default=8, ge=1, le=64)
    # Per engine values of ENGINE_TUNED_FIELDS: a live switch stores the old engine's and applies the new one's.
    engine_profiles: dict[str, dict[str, Any]] = Field(default_factory=dict)
    allow_model_downloads: bool = True
    enable_cpu_offload: bool = False
    compile_model: bool = True
    compile_cudagraphs: bool = False
    # Put cuDNN first in PyTorch's SDPA backend order (default order picks the mem-efficient kernel). Not
    # bit-identical (listening test passed 2026-10-16); on the RTX 5090 ~15-22 % faster per generate. Applied at model load.
    sdpa_prefer_cudnn: bool = True
    # One row per item [conditional | unconditional] instead of 2B padded rows (packed_decode.py). Not
    # bit-identical (listening test passed 2026-10-16); ~20-33 % faster per generate on the RTX 5090. Applied at model load.
    packed_cfg: bool = True
    # With packed_cfg: batches of up to this many rows replay the forward from a CUDA graph captured once per
    # generate (packed_decode.py) instead of launching ~440 kernels per step. Bit-identical. Small batches are
    # launch-bound on Windows: RTX 4090 + Ryzen 5900X, batch 1 about 3x and batch 2 about 1.3x faster, 2-3 % at 3-4
    # rows, where the extra graph pool is not worth it. 0 = off. Applied at model load.
    cuda_graph_max_rows: int = Field(default=2, ge=0, le=64)
    # With packed_cfg: round the padded row length up to a multiple of this. cuDNN builds an attention plan per
    # distinct (rows, length) (~37 ms and ~1.1 MB of host RAM each, never freed); sentence lengths rarely repeat
    # exactly, so nearly every generate pays for a build and host RAM grows with every new shape. With 32 the shapes
    # repeat (about 60 lengths per row count): 12-15 % less time for a single new sentence once the plans exist,
    # ~5 % at 2 rows. Not bit-identical: the padding changes kernel rounding, and with the stochastic sampler a seed
    # then often gives another, equally valid take (single rows 21 of 30 identical, batches about half). Off until
    # a listening test. 0 = exact length. Applied at model load.
    packed_length_bucket: int = Field(default=0, ge=0, le=256)
    # A stream's first sentence that arrives while a batch renders runs solo at the batch's next diffusion step
    # boundary instead of after the batch. The running batch's audio is unchanged (random state restored).
    stream_first_preempt: bool = True
    cudagraph_skip_dynamic_graphs: bool = True
    cuda_memory_trim_after_batch: bool = True
    # Seconds the queue must stay empty before that trim runs (0 = at once). A trim right after an isolated request
    # costs the next one +60 ms (batch of 3) to +120 ms (batch of 4) on the RTX 4090 under Windows, because the
    # driver hands the working set out again. Off by default: without the trim between requests the allocator keeps
    # the blocks of every batch shape, +550 MB peak in the server check (4242 -> 4788 MB on the GPU).
    cuda_memory_trim_idle_delay_s: float = Field(default=0.0, ge=0.0, le=600.0)
    warmup_on_startup: bool = True
    preferred_device: str = 'cuda:0'
    # sdpa | flex_attention | eager. flex_attention gets its padding mask converted to a
    # BlockMask at load (runtime_v2.install_flex_block_mask_forward).
    attention_implementation: str = 'sdpa'
    # Upstream FlashInfer packed attention (omnivoice_flashinfer, Linux + CUDA + the
    # flashinfer wheels). When it is active the model loads in fp16 and torch.compile is
    # skipped; anywhere else the server logs why and keeps attention_implementation.
    enable_flashinfer: bool = False
    torch_dtype: str = 'bfloat16'
    max_queue_size: int = 32
    sample_rate: int = 24_000
    channels: int = 1
    retention_days: int = 7
    max_retained_jobs: int = 500
    # Byte cap on audio kept for finished jobs (download via /v1/jobs/{id}/audio). Above
    # it the least recently used jobs lose their audio (record stays). 0 = unlimited.
    max_retained_audio_mb: int = Field(default=256, ge=0)
    max_retained_benchmark_runs: int = 25
    benchmark_dataset_default: str = 'de_standard_v1'
    frontend_poll_interval_ms: int = 500
    frontend_theme: str = 'onyx'
    sentence_chunking: bool = True
    short_sentence_merge_max_chars: int = 30
    following_sentence_merge_min_chars: int = 20
    max_parallel_requests: int = 8
    max_batch_size: int = 8
    batch_wait_ms: int = 0
    vram_budget_mb: int = 7000         # 0 = disable VRAM budgeting (unbounded)
    max_input_chars: int = 25000       # hard reject single requests above this (abuse guard)
    stream_chunk_ms: int = 140
    stream_prebuffer_ms: int = 0
    num_step: int | None = Field(default=25, ge=1, le=256)
    guidance_scale: float | None = Field(default=2.0, ge=0.0, le=20.0)
    duration: float | None = Field(default=None, ge=0.1, le=120.0)
    t_shift: float | None = Field(default=0.1, ge=0.0, le=10.0)
    denoise: bool | None = True
    preprocess_prompt: bool | None = True
    postprocess_output: bool | None = True
    # Caps raised so internal OmniVoice audio chunking can be pushed high enough to be
    # effectively disabled (audiobooks need one continuous sequence for prosody). Set the
    # threshold above your longest single generation; the real ceiling is VRAM (~7-9 min).
    audio_chunk_duration: float | None = Field(default=30.1, ge=0.1, le=3600.0)
    audio_chunk_threshold: float | None = Field(default=30.0, ge=0.1, le=3600.0)
    position_temperature: float | None = Field(default=5.0, ge=0.0, le=5.0)
    class_temperature: float | None = Field(default=0.0, ge=0.0, le=5.0)
    # Spoken-text optimization for public requests that do not set text_optimization
    # themselves ('off' | 'deterministic'). Benchmarks and finetune jobs stay 'off'.
    text_optimization_default: Literal['off', 'deterministic'] = 'off'
    # Tables and code blocks of public requests that do not set table_speech themselves, only with
    # text_optimization 'deterministic': 'off' | 'announce' | 'narrate' (narrate uses vllm_base_url).
    table_speech_default: Literal['off', 'announce', 'narrate'] = 'off'
    # Set by engine_switch while a non-OmniVoice engine is active (see persisted_overrides).
    _persisted_overrides_store: dict[str, Any] = PrivateAttr(default_factory=dict)

    @field_validator('models_root_dir', mode='before')
    @classmethod
    def validate_models_root_dir(cls, value: str | Path) -> Path:
        if isinstance(value, Path):
            return value.expanduser()
        return Path(value).expanduser()

    @field_validator('ming_model_dir', mode='before')
    @classmethod
    def validate_ming_model_dir(cls, value: str | Path) -> Path:
        if isinstance(value, Path):
            return value.expanduser()
        return Path(value).expanduser()

    @field_validator('runtime_backend', mode='before')
    @classmethod
    def validate_runtime_backend(cls, value: str) -> str:
        return str(value or 'omnivoice').strip().lower()

    @field_validator('frontend_dist_dir', mode='before')
    @classmethod
    def validate_frontend_dist_dir(cls, value: str | Path) -> Path:
        if isinstance(value, Path):
            return value.expanduser()
        return Path(value).expanduser()

    @field_validator('data_dir', mode='before')
    @classmethod
    def validate_data_dir(cls, value: str | Path) -> Path:
        if isinstance(value, Path):
            return value.expanduser()
        return Path(value).expanduser()


def load_runtime_settings(settings: Settings, environ: Mapping[str, str] | None = None) -> None:
    """Apply data/runtime_settings.json. runtime_backend is the one saved field an explicit
    environment variable overrides (env > saved file > 'omnivoice'), so a container or a
    start script can pin the engine; every other saved field wins over the environment."""
    env = os.environ if environ is None else environ
    # Only a non-empty value pins the engine (as env_backend_override reports it): `-e VAR=` leaves it unpinned.
    env_backend = any(name.upper() == RUNTIME_BACKEND_ENV and str(value).strip() for name, value in env.items())
    path = settings.data_dir / RUNTIME_SETTINGS_FILE
    if not path.exists():
        return
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except Exception:
        return
    if not isinstance(payload, dict):
        return
    for field_name in RUNTIME_SETTINGS_FIELDS:
        if field_name not in payload:
            continue
        value = payload[field_name]
        if field_name == 'runtime_backend':
            if env_backend:
                continue
            value = str(value or '').strip().lower()
            if value not in RUNTIME_BACKENDS:
                continue
        if field_name in PATH_SETTINGS_FIELDS:
            value = Path(value).expanduser()
        if field_name == 'loaded_models':
            value = clean_loaded_models(value)
        if field_name == 'engine_profiles':
            value = clean_engine_profiles(value)
            # Provisioning rewrites the flat preferred_device of a copied file (LinuxHeadless provision.sh). For the
            # engine the file was saved under that key wins, or the start would go back to the old machine's GPU. A saved
            # file keeps the key and that profile equal, so a difference is such a rewrite: the other engines' devices
            # are the old machine's as well.
            saved_profile = value.get(str(payload.get('runtime_backend') or '').strip().lower())
            if saved_profile is not None and 'preferred_device' in payload:
                device = payload['preferred_device']
                if saved_profile.get('preferred_device', device) != device:
                    for profile in value.values():
                        if 'preferred_device' in profile:
                            profile['preferred_device'] = device
                saved_profile['preferred_device'] = device
        setattr(settings, field_name, value)


def clean_engine_profiles(value: Any) -> dict[str, dict[str, Any]]:
    """The saved engine_profiles without unknown engines and fields, whatever a hand-edited file holds."""
    if not isinstance(value, dict):
        return {}
    return {
        engine: {name: profile[name] for name in ENGINE_TUNED_FIELDS if profile.get(name) is not None}
        for engine, profile in value.items()
        if engine in RUNTIME_BACKENDS and isinstance(profile, dict)
    }


@lru_cache(maxsize=None)
def _override_adapter(name: str) -> Any:
    from typing import Annotated

    from pydantic import TypeAdapter

    field = Settings.model_fields[name]
    return TypeAdapter(Annotated[(field.annotation, *field.metadata)]) if field.metadata else TypeAdapter(field.annotation)


def clean_model_overrides(values: Mapping[str, Any], *, strict: bool = False) -> dict[str, Any]:
    """The per-model overrides of one entry: known keys (aliases mapped), each value checked like the global setting.
    None or '' means "use the global value" and is left out. An invalid value raises ValueError when `strict`, else it
    is dropped (a hand-edited file must never stop the start)."""
    cleaned: dict[str, Any] = {}
    for key, value in values.items():
        if key == 'id':
            continue
        name = MODEL_OVERRIDE_ALIASES.get(key, key)
        if name not in MODEL_OVERRIDE_FIELDS:
            if strict:
                raise ValueError(f'{key!r} cannot be set per model; per-model settings: {", ".join(MODEL_OVERRIDE_FIELDS)}')
            continue
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        try:
            cleaned[name] = _override_adapter(name).validate_python(value)
        except Exception as exc:
            if strict:
                raise ValueError(f'{name}: {exc}') from exc
    return cleaned


def clean_loaded_models(value: Any, *, strict: bool = False) -> list[dict[str, Any]]:
    """loaded_models as a list of {'id', overrides...}. A bare string is an entry without overrides; entries without an
    id and repeated ids are dropped (ValueError when `strict`). Catalog checks need the model list: engines.fix_loaded_models."""
    if not isinstance(value, list):
        if strict:
            raise ValueError('loaded_models must be a list')
        return []
    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in value:
        if isinstance(item, str):
            item = {'id': item}
        if not isinstance(item, Mapping):
            if strict:
                raise ValueError('every loaded_models entry needs an id')
            continue
        model_id = str(item.get('id') or '').strip()
        if not model_id or model_id in seen:
            if strict:
                raise ValueError(f'loaded_models: {"duplicate id " + repr(model_id) if model_id else "entry without id"}')
            continue
        seen.add(model_id)
        entries.append({'id': model_id, **clean_model_overrides(item, strict=strict)})
    return entries


def save_runtime_settings(settings: Settings, fields: Iterable[str] | None = None) -> None:
    """Persist the runtime settings (or only `fields` of them; keys left out of the file
    keep coming from the environment / code defaults on the next start)."""
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    payload = {}
    names = RUNTIME_SETTINGS_FIELDS if fields is None else RUNTIME_SETTINGS_FIELDS & set(fields)
    # A non-OmniVoice engine rewrites some fields in memory (its model alias as active_model, ...);
    # those keep their OmniVoice value on disk so the next OmniVoice start is not broken by them.
    overrides = persisted_overrides(settings)
    for field_name in sorted(names):
        value = overrides[field_name] if field_name in overrides else getattr(settings, field_name)
        payload[field_name] = str(value) if isinstance(value, Path) else value
    path = settings.data_dir / RUNTIME_SETTINGS_FILE
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')


# Fields a non-OmniVoice engine's build_synthesizer rewrites in memory. engine_switch keeps the
# OmniVoice values of them (the "baseline") and restores them when the engine changes again.
ENGINE_MUTATED_FIELDS = ('supported_models', 'active_model', 'loaded_models', 'built_in_voices', 'default_voice')


def snapshot_engine_fields(settings: Settings) -> dict[str, Any]:
    return {name: copy.deepcopy(getattr(settings, name)) for name in ENGINE_MUTATED_FIELDS}


def restore_engine_fields(settings: Settings, snapshot: Mapping[str, Any], fields: Iterable[str] = ENGINE_MUTATED_FIELDS) -> None:
    for name in fields:
        if name in snapshot:
            setattr(settings, name, copy.deepcopy(snapshot[name]))


def set_persisted_overrides(settings: Settings, overrides: Mapping[str, Any] | None) -> None:
    """Values save_runtime_settings writes instead of the in-memory ones (None/{} = none)."""
    settings._persisted_overrides_store = dict(overrides or {})


def persisted_overrides(settings: Settings) -> dict[str, Any]:
    return dict(getattr(settings, '_persisted_overrides_store', None) or {})


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    load_runtime_settings(settings)
    settings.models_root_dir.mkdir(parents=True, exist_ok=True)
    return settings
