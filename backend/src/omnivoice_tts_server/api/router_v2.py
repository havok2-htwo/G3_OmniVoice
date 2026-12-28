from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import os
import shutil
import threading
import time
from copy import copy
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .. import g3_debug
from ..audio8.variants import AUDIO8_VARIANTS
from ..audio8.voice_cache import remove_voice, voice_cache_folder
from ..audio_export import (
    OPUS_BITRATES_KBPS,
    OPUS_DEFAULT_KBPS,
    mp3_export_available,
    opus_export_available,
    wav_to_mp3,
    wav_to_opus,
)
from ..opus_stream import (
    OGG_OPUS_CONTENT_TYPE,
    OpusStreamSession,
    opus_stream_available,
    stream_formats,
    wants_opus_stream,
)
from ..config import AUDIO8_SETTINGS_FIELDS, MODEL_OVERRIDE_FIELDS, clean_loaded_models, save_runtime_settings
from ..engines import (
    MING_REPO_ID,
    SERVER_SETTINGS_FIELDS,
    EngineSwitchError,
    audio8_model_dir,
    engine_loaded,
    engine_model,
    engine_output_sample_rate,
    engine_spec,
    env_backend_override,
    finetune_supported,
    list_engines,
    map_speech_request,
    selectable_models,
    stage_switch_values,
    switcher_for,
    tuned_values,
    uses_voice_profiles,
)
from ..domain.models import (
    CapabilityModel,
    LoadedModelState,
    BatchSnapshot,
    BenchmarkRunCreateRequest,
    BenchmarkRunResponse,
    CapabilitiesResponse,
    CapabilityOptions,
    DashboardOverview,
    DashboardSnapshot,
    EngineListResponse,
    EngineSwitchRequest,
    EngineSwitchStatus,
    GpuStatsResponse,
    JobDetailResponse,
    JobListItem,
    JobStatus,
    MemoryCleanupResponse,
    ModelDownloadActionResponse,
    ModelDownloadListResponse,
    ModelDownloadRequest,
    ModelDownloadStatus,
    ModelOperationRequest,
    ModelOperationResponse,
    ModelInfo,
    RuntimeDeviceInfo,
    RuntimeDeviceListResponse,
    ServerSettingsResponse,
    ServerSettingsUpdateRequest,
    SettingsPresetItem,
    SettingsPresetListResponse,
    SettingsPresetSaveRequest,
    SpeechJobCreateResponse,
    OpenAISpeechRequest,
    SpeechRequest,
    SynthesisResultResponse,
    TaskType,
    TextOptimizationInfo,
    TextOptimizeRequest,
    TextOptimizeResponse,
    TranscriptionResponse,
    VoiceCatalogResponse,
    VoiceProfilePatchRequest,
    VoiceProfileCreateResponse,
    VoiceProfileListItem,
    VllmModelsResponse,
    WerBenchmarkCreateRequest,
    WerBenchmarkDeviationsResponse,
    WerBenchmarkRunResponse,
)
from ..model_routing import (
    OMNIVOICE_ALIASES,
    OMNIVOICE_MODEL_ID,
    ModelNotLoadedError,
    canonical_model,
    checkpoint_key,
    default_model_id,
    loaded_entries,
    loaded_model_ids,
    model_overrides,
    served_entry,
)
from ..domain.state import (
    SEED_ENGINES,
    STREAM_CHUNKS,
    STREAM_EVENTS,
    VoiceBinding,
    VoiceProfileRecord,
    VoiceRevisionMismatch,
    LIVE_THROUGHPUT_WINDOW_S,
    live_mean,
    live_throughput_x,
    new_id,
    seed_engine_key,
    utcnow,
)
from ..runtime_v2 import (
    DEFAULT_VOICE_DESIGN_INSTRUCT,
    LANGUAGE_LABEL_TO_CODE,
    OMNIVOICE_MODEL_ID,
    normalize_attention_implementation,
    normalize_runtime_device,
    normalize_torch_dtype,
    query_runtime_devices,
)
from ..g3_load import client_id_for_request
from ..security import (
    SESSION_COOKIE_NAME,
    authorize_api_key,
    clear_login_failures,
    clear_session_cookie,
    login_rate_limited,
    record_login_failure,
    require_admin,
    require_same_origin,
    require_session,
    set_session_cookie,
)
from ..g3_gpu import perf_payload
from ..capacity import capacity_summary as _capacity_summary
from ..presets import delete_preset as _delete_preset
from ..presets import list_presets as _list_presets
from ..presets import save_preset as _save_preset
from ..services_v2 import (
    BenchmarkService,
    EventHub,
    InvalidRequestFieldsError,
    QueueSaturatedError,
    QueueService,
    RequestTooLargeError,
    TranscriptionService,
    WerBenchmarkService,
    spawn_tracked_task,
)
from ..finetune import FinetuneService, FinetuneTrainer
from ..finetune.registry import get_checkpoint
from ..finetune.schemas import (
    CheckpointItem,
    CheckpointListResponse,
    ClipDeleteResponse,
    ClipListResponse,
    DatagenRunResponse,
    DatagenStartRequest,
    DatasetSummaryResponse,
    DomainCreateRequest,
    DomainGenerateRequest,
    DomainGenerateResponse,
    DomainItem,
    DomainListResponse,
    DomainUpdateRequest,
    OkResponse,
    PromoteRequest,
    SentenceGenerateRequest,
    SentenceGenerateResponse,
    TrainRunResponse,
    TrainStartRequest,
)

router = APIRouter()
health = APIRouter()
admin = APIRouter(prefix='/api/admin', dependencies=[Depends(require_admin)])
finetune = APIRouter(prefix='/api/admin/finetune', dependencies=[Depends(require_admin)])


class LoginPayload(BaseModel):
    username: str
    password: str


class ChangePasswordPayload(BaseModel):
    current_password: str
    new_password: str


class CreateApiKeyPayload(BaseModel):
    alias: str = ''

# Languages OmniVoice can synthesize (the curated UI/WER set); 'Auto' lets the model detect.
SUPPORTED_LANGUAGES: list[str] = [
    'Auto', 'Deutsch', 'English', 'Français', 'Español', 'Italiano', 'Nederlands',
    'Polski', 'Português', 'Türkçe', 'Русский', 'Українська', '中文', '日本語', '한국어',
]

# Engines POST /api/admin/models/download can name; Phonon only to be told it is a manual download.
DOWNLOAD_ENGINES = ('omnivoice', 'ming', *AUDIO8_VARIANTS, 'phonon')

MODEL_DOWNLOAD_META = {
    'k2-fsa/OmniVoice-AutoVoice': {
        'label': 'OmniVoice AutoVoice',
        'kind': 'autovoice',
        'approx_size_gb': None,
    },
    'k2-fsa/OmniVoice-VoiceDesign': {
        'label': 'OmniVoice VoiceDesign',
        'kind': 'voice-design',
        'approx_size_gb': None,
    },
    'k2-fsa/OmniVoice-Base': {
        'label': 'OmniVoice Base',
        'kind': 'voice-clone',
        'approx_size_gb': None,
    },
}


def _wanted_export(value: str | None) -> str | None:
    wanted = (value or '').strip().lower()
    return wanted if wanted in ('mp3', 'opus') else None


def _audio_response(
    audio: bytes,
    *,
    source_media_type: str | None,
    requested_format: str | None,
    filename_stem: str,
    opus_bitrate: int | None = None,
) -> Response:
    wanted = _wanted_export(requested_format)
    if opus_bitrate is not None and opus_bitrate not in OPUS_BITRATES_KBPS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f'opus_bitrate must be one of {list(OPUS_BITRATES_KBPS)}',
        )
    if wanted:
        try:
            encoded = (
                wav_to_mp3(audio)
                if wanted == 'mp3'
                else wav_to_opus(audio, bitrate_kbps=opus_bitrate or OPUS_DEFAULT_KBPS)
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc
        return Response(
            content=encoded,
            media_type='audio/mpeg' if wanted == 'mp3' else 'audio/ogg',
            headers={'Content-Disposition': f'attachment; filename="{filename_stem}.{wanted}"'},
        )
    return Response(
        content=audio,
        media_type=source_media_type or 'audio/wav',
        headers={'Content-Disposition': f'attachment; filename="{filename_stem}.wav"'},
    )


def _completed_job_audio_response(
    request: Request, job_id: str, requested_format: str | None, opus_bitrate: int | None = None
) -> Response:
    job = request.app.state.store.jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Job not found')
    if not job.final_audio:
        if job.audio_evicted:
            raise HTTPException(
                status_code=status.HTTP_410_GONE,
                detail='Audio no longer retained (max_retained_audio_mb reached); re-synthesize the job.',
            )
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Audio not ready')
    job.audio_accessed_at = utcnow()
    return _audio_response(
        job.final_audio,
        source_media_type=job.content_type or 'audio/wav',
        requested_format=requested_format,
        filename_stem=job.job_id,
        opus_bitrate=opus_bitrate,
    )


def _supported_task_types(model_id: str) -> list[TaskType]:
    if model_id.endswith('VoiceDesign'):
        return [TaskType.voice_design]
    if model_id.endswith('Base'):
        return [TaskType.base]
    return [TaskType.custom_voice]


def _listed_task_types(model_id: str) -> list[TaskType]:
    """The task types a listed model offers: the OmniVoice checkpoint only Base (owner, 17.12.2026), every other model
    its own. A request naming CustomVoice or VoiceDesign is still served as before; only the listing leaves them out."""
    if checkpoint_key(model_id) == OMNIVOICE_MODEL_ID:
        return [TaskType.base]
    return _supported_task_types(model_id)


def _effective_task_type(model_id: str | None, request_task_type: TaskType | None) -> TaskType:
    if request_task_type is not None:
        return request_task_type
    target_model = model_id or ''
    if target_model.endswith('VoiceDesign'):
        return TaskType.voice_design
    if target_model.endswith('Base'):
        return TaskType.base
    return TaskType.custom_voice


def _output_sample_rate(settings: Any, synthesizer: Any, pending: str | None) -> int:
    """What the audio of the admin's selection carries: during a switch the target's, as new requests wait for it."""
    if pending:
        return engine_output_sample_rate(settings, pending)
    return int(getattr(synthesizer, 'sample_rate', settings.sample_rate))


def _settings_response(settings: Any, synthesizer: Any = None, switcher: Any = None) -> ServerSettingsResponse:
    runtime_info = getattr(synthesizer, 'runtime_info', None)
    runtime = runtime_info() if callable(runtime_info) else {}
    return ServerSettingsResponse(
        model_directory=str(settings.models_root_dir),
        default_model=settings.active_model,
        loaded_models=[dict(entry) for entry in loaded_entries(settings)],
        model_override_fields=list(MODEL_OVERRIDE_FIELDS),
        model_states=_model_states(settings, synthesizer),
        default_voice=settings.default_voice,
        whisper_base_url=settings.whisper_base_url,
        whisper_path='',
        vllm_base_url=settings.vllm_base_url,
        vllm_model=settings.vllm_model,
        wer_concurrency=settings.wer_concurrency,
        wer_transcription_concurrency=settings.wer_transcription_concurrency,
        retention_days=settings.retention_days,
        queue_limit=settings.max_queue_size,
        runtime_backend=settings.runtime_backend,
        allow_model_downloads=settings.allow_model_downloads,
        preferred_device=settings.preferred_device,
        attention_implementation=settings.attention_implementation,
        enable_flashinfer=bool(getattr(settings, 'enable_flashinfer', False)),
        attention_backend=runtime.get('attention_backend'),
        attention_backend_note=runtime.get('attention_backend_note'),
        torch_dtype=settings.torch_dtype,
        compile_model=settings.compile_model,
        compile_cudagraphs=settings.compile_cudagraphs,
        sdpa_prefer_cudnn=bool(getattr(settings, 'sdpa_prefer_cudnn', True)),
        packed_cfg=bool(getattr(settings, 'packed_cfg', True)),
        cuda_graph_max_rows=int(getattr(settings, 'cuda_graph_max_rows', 2) or 0),
        packed_length_bucket=int(getattr(settings, 'packed_length_bucket', 0) or 0),
        stream_first_preempt=bool(getattr(settings, 'stream_first_preempt', True)),
        cudagraph_skip_dynamic_graphs=settings.cudagraph_skip_dynamic_graphs,
        cuda_memory_trim_after_batch=settings.cuda_memory_trim_after_batch,
        cuda_memory_trim_idle_delay_s=float(getattr(settings, 'cuda_memory_trim_idle_delay_s', 0.0) or 0.0),
        warmup_on_startup=settings.warmup_on_startup,
        sample_rate=settings.sample_rate,
        poll_interval_ms=settings.frontend_poll_interval_ms,
        theme=settings.frontend_theme,
        built_in_voices=settings.built_in_voices,
        sentence_chunking=settings.sentence_chunking,
        short_sentence_merge_max_chars=settings.short_sentence_merge_max_chars,
        following_sentence_merge_min_chars=settings.following_sentence_merge_min_chars,
        max_parallel_requests=settings.max_parallel_requests,
        max_batch_size=settings.max_batch_size,
        batch_wait_ms=settings.batch_wait_ms,
        vram_budget_mb=getattr(settings, 'vram_budget_mb', 0),
        max_input_chars=getattr(settings, 'max_input_chars', 0),
        max_batch_audio_seconds=_capacity_summary(getattr(settings, 'vram_budget_mb', 0))['max_batch_audio_seconds'],
        max_chars_per_chunk=_capacity_summary(getattr(settings, 'vram_budget_mb', 0))['max_chars_per_chunk'],
        estimated_peak_vram_mb=_capacity_summary(getattr(settings, 'vram_budget_mb', 0))['estimated_peak_vram_mb'],
        stream_chunk_ms=settings.stream_chunk_ms,
        stream_prebuffer_ms=settings.stream_prebuffer_ms,
        num_step=settings.num_step,
        guidance_scale=settings.guidance_scale,
        duration=settings.duration,
        t_shift=settings.t_shift,
        denoise=settings.denoise,
        preprocess_prompt=settings.preprocess_prompt,
        postprocess_output=settings.postprocess_output,
        audio_chunk_duration=settings.audio_chunk_duration,
        audio_chunk_threshold=settings.audio_chunk_threshold,
        position_temperature=settings.position_temperature,
        class_temperature=settings.class_temperature,
        text_optimization_default=_text_optimization_default(settings),
        table_speech_default=_table_speech_default(settings),
        runtime_backend_env=env_backend_override(),
        runtime_backend_pending=switcher.pending_backend if switcher is not None else None,
        output_sample_rate=_output_sample_rate(settings, synthesizer, switcher.pending_backend if switcher is not None else None),
        ming_model_id=str(getattr(settings, 'ming_model_id', '') or ''),
        ming_model_dir=str(getattr(settings, 'ming_model_dir', '') or ''),
        ming_max_slots=int(getattr(settings, 'ming_max_slots', 16)),
        ming_cuda_graphs=bool(getattr(settings, 'ming_cuda_graphs', True)),
        ming_output_sample_rate=int(getattr(settings, 'ming_output_sample_rate', 24000)),
        ming_first_chunk_latents=int(getattr(settings, 'ming_first_chunk_latents', 2)),
        ming_max_chunk_latents=int(getattr(settings, 'ming_max_chunk_latents', 8)),
        phonon_lang=str(getattr(settings, 'phonon_lang', 'de')),
        phonon_quant=str(getattr(settings, 'phonon_quant', 'q8')),
        phonon_workers=int(getattr(settings, 'phonon_workers', 2)),
        phonon_threads=int(getattr(settings, 'phonon_threads', 0)),
        **{name: getattr(settings, name) for name in AUDIO8_SETTINGS_FIELDS},
    )


def _synth_resident(synthesizer: Any, model_id: str) -> bool:
    """`model_id` is in memory now, asked from the synthesizer itself."""
    resident_fn = getattr(synthesizer, 'model_resident', None)
    if callable(resident_fn):
        return bool(resident_fn(model_id))
    models_fn = getattr(synthesizer, 'resident_models', None)
    if callable(models_fn):
        try:
            return model_id in set(models_fn())
        except Exception:  # noqa: BLE001
            return False
    return False


def _model_states(settings: Any, synthesizer: Any) -> list[LoadedModelState]:
    default = default_model_id(settings)
    states_fn = getattr(synthesizer, 'model_states', None)
    if callable(states_fn):
        return [LoadedModelState(**state, default=state['id'] == default) for state in states_fn()]
    states = []
    for entry in loaded_entries(settings):
        loaded = _synth_resident(synthesizer, entry['id'])
        states.append(LoadedModelState(
            id=entry['id'], state='ready' if loaded else 'unloaded', loaded=loaded, default=entry['id'] == default,
            device=entry.get('preferred_device', settings.preferred_device),
            torch_dtype=entry.get('torch_dtype', settings.torch_dtype),
        ))
    return states


def _engine_switcher(request: Request) -> Any:
    return getattr(request.app.state, 'engine_switcher', None)


def _settings_response_for(request: Request) -> ServerSettingsResponse:
    state = request.app.state
    return _settings_response(state.settings, getattr(state, 'synthesizer', None), _engine_switcher(request))


def _require_finetune_engine(request: Request) -> None:
    settings = request.app.state.settings
    if not finetune_supported(settings):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f'Finetuning trains OmniVoice checkpoints; the active engine is {settings.runtime_backend}. '
            'Switch to OmniVoice first.',
        )


def _require_voice_profiles(request: Request) -> None:
    switcher = getattr(request.app.state, 'engine_switcher', None)
    if switcher is not None and not switcher.voice_profiles_active:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f'The active engine ({request.app.state.settings.runtime_backend}) does not use voice profiles.',
        )


def _text_optimization_default(settings: Any) -> str:
    value = getattr(settings, 'text_optimization_default', 'off')
    return value if value in ('off', 'deterministic') else 'off'


def _table_speech_default(settings: Any) -> str:
    value = getattr(settings, 'table_speech_default', 'off')
    return value if value in ('off', 'announce', 'narrate') else 'off'


def _text_optimization_info(job: Any) -> TextOptimizationInfo | None:
    if not getattr(job, 'text_optimization', None):
        return None
    return TextOptimizationInfo(**job.text_optimization, spoken_text=job.spoken_text)


def _text_optimization_headers(job: Any) -> dict[str, str]:
    """X-Text-Optimization: '<mode>; language=<de|en|none>; rules=<a,b,...>' (ASCII only)."""
    info = getattr(job, 'text_optimization', None)
    if not info:
        return {}
    rules = ','.join(info.get('applied_rules') or [])
    value = f"{info.get('mode')}; language={info.get('language') or 'none'}; rules={rules}"
    table_speech = info.get('table_speech')
    if table_speech and table_speech != 'off':
        value += f'; table_speech={table_speech}'
    return {'X-Text-Optimization': value}


def _voice_items(request: Request, *, include_details: bool = False) -> list[VoiceProfileListItem]:
    store = request.app.state.store
    settings = request.app.state.settings
    built_in = [
        VoiceProfileListItem(voice_id=name.lower(), name=name, source='built-in', created_at=None)
        for name in settings.built_in_voices
    ]
    custom = [
        VoiceProfileListItem(
            voice_id=voice.voice_id,
            name=voice.name,
            source=voice.source,
            created_at=voice.created_at,
            ref_text=voice.ref_text if include_details else None,
            filename=voice.filename if include_details else None,
            has_audio=bool(voice.audio_bytes) if include_details else False,
            seed=voice.seed if include_details else None,
            engine_seeds=voice.all_engine_seeds() if include_details else {},
        )
        for voice in sorted(store.voice_profiles.values(), key=lambda item: item.created_at, reverse=True)
    ]
    return built_in + custom


def _model_items(request: Request) -> list[ModelInfo]:
    """What clients can name: the loaded models (settings.loaded_models, default first), by their own ids only. The
    task variants of the OmniVoice checkpoint (AutoVoice, VoiceDesign) are not listed; a request naming one of them is
    still served by that checkpoint, so older clients keep working. Never a model that is not loaded."""
    settings = request.app.state.settings
    synthesizer = getattr(request.app.state, 'synthesizer', None)
    default = default_model_id(settings)
    return [
        ModelInfo(
            model_id=model_id,
            loaded=_synth_resident(synthesizer, model_id),
            active=model_id == default,
            default=model_id == default,
            task_types=_listed_task_types(model_id),
        )
        for model_id in loaded_model_ids(settings)
    ]


# OpenAI voice names that clients like Open WebUI send by default; they map to
# the server default voice instead of failing, so a stock client config works.
OPENAI_STANDARD_VOICES = {'alloy', 'ash', 'ballad', 'coral', 'echo', 'fable', 'onyx', 'nova', 'sage', 'shimmer', 'verse'}


def _resolve_openai_model(request: Request, raw_model: str | None) -> str | None:
    settings = request.app.state.settings
    requested = (raw_model or '').strip()
    if not requested:
        return None
    # A model no loaded model serves is a 404 (ModelNotLoadedError), never a load.
    model = canonical_model(settings, requested)
    if model in loaded_model_ids(settings) or model in OMNIVOICE_ALIASES:
        return model
    # OpenAI's names (tts-1, tts-1-hd, gpt-4o-mini-tts) and the other engines' aliases mean the default model.
    return None


def _resolve_openai_voice(request: Request, raw_voice: str | None) -> tuple[str | None, VoiceProfileRecord | None]:
    settings = request.app.state.settings
    store = request.app.state.store
    requested = (raw_voice or '').strip()
    if not requested:
        return None, None
    lowered = requested.casefold()
    for name in settings.built_in_voices:
        if lowered == name.casefold():
            return name, None
    for profile in store.voice_profiles.values():
        if requested in (profile.voice_id, profile.name):
            return profile.voice_id, profile
    for profile in store.voice_profiles.values():
        if lowered in (str(profile.voice_id).casefold(), str(profile.name or '').casefold()):
            return profile.voice_id, profile
    if lowered in OPENAI_STANDARD_VOICES:
        return None, None
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Voice '{requested}' was not found.")


def _built_in_voice_revision(backend: str, name: str) -> str:
    return f'built-in:{backend}:{name}'


def _resolve_speech_voice(request: Request, payload: SpeechRequest) -> tuple[str | None, VoiceProfileRecord | None]:
    try:
        voice, profile = _resolve_openai_voice(request, payload.voice)
    except HTTPException as exc:
        if payload.expected_revision is not None and exc.status_code == status.HTTP_404_NOT_FOUND:
            raise VoiceRevisionMismatch from exc
        raise
    if payload.expected_revision is not None:
        if voice is None:
            raise VoiceRevisionMismatch
        state = request.app.state
        switcher = switcher_for(state.store)
        if switcher is not None and switcher.switching:
            # A running engine switch leaves backend and synthesizer inconsistent: refuse the check, not guess.
            raise VoiceRevisionMismatch
        backend = state.settings.runtime_backend
        if profile is not None and not uses_voice_profiles(backend, getattr(state, 'synthesizer', None)):
            raise VoiceRevisionMismatch
        revision = profile.revision if profile is not None else _built_in_voice_revision(backend, voice)
        if payload.expected_revision != revision:
            raise VoiceRevisionMismatch
        # The worker may start after a replacement or edit. Keep the approved prompt and engine seeds.
        snapshot = copy(profile)
        if snapshot is not None:
            snapshot.engine_seeds = dict(snapshot.engine_seeds)
        payload._voice_binding = VoiceBinding(backend, snapshot)
    return voice, profile


def _bind_voice_revision(request: Request, payload: SpeechRequest) -> SpeechRequest:
    if payload.expected_revision is None:
        return payload
    voice, _ = _resolve_speech_voice(request, payload)
    return payload.model_copy(update={'voice': voice})


def _coerce_openai_speech_request(request: Request, payload: OpenAISpeechRequest) -> OpenAISpeechRequest:
    voice, profile = _resolve_speech_voice(request, payload)
    settings = request.app.state.settings
    model = _resolve_openai_model(request, payload.model)
    update: dict[str, Any] = {'model': model, 'voice': voice}
    if profile is not None:
        if model and model.startswith('local/'):
            # A loaded finetune the client named: it clones the profile itself.
            update['task_type'] = payload.task_type or TaskType.base
        else:
            # Custom voice profiles only synthesize through the Base (voice clone) alias.
            update['model'] = next((m for m in settings.supported_models if m.endswith('Base')), model)
    return payload.model_copy(update=update)


def _openai_model_entries(request: Request) -> list[dict[str, Any]]:
    return [
        {
            'id': item.model_id,
            'object': 'model',
            'created': 0,
            'owned_by': 'omnivoice-local',
            'name': item.model_id,
            'active': item.active,
            'default': item.default,
            'loaded': item.loaded,
        }
        for item in _model_items(request)
    ]


def _openai_voice_entries(request: Request, *, include_revision: bool = False) -> list[dict[str, Any]]:
    entries = []
    state = request.app.state
    for item in _voice_items(request):
        entry = {
            'id': item.voice_id,
            'object': 'voice',
            'name': item.name,
            'source': item.source,
        }
        if include_revision:
            entry['revision'] = (
                _built_in_voice_revision(state.settings.runtime_backend, item.name)
                if item.source == 'built-in' else state.store.voice_profiles[item.voice_id].revision
            )
        entries.append(entry)
    return entries


def _model_download_storage_root(settings: Any, storage_path: str | None = None) -> Path:
    raw = (storage_path or '').strip()
    if not raw:
        return Path(settings.models_root_dir).expanduser()
    return Path(raw).expanduser()


def _model_download_key(storage_root: Path) -> tuple[str, str]:
    return (OMNIVOICE_MODEL_ID, os.path.normcase(str(storage_root.resolve(strict=False))))


def _normalize_http_base_url(value: str) -> str:
    normalized = str(value or '').strip().rstrip('/')
    if normalized and '://' not in normalized:
        normalized = f'http://{normalized}'
    parsed = urlsplit(normalized)
    if parsed.scheme and parsed.netloc:
        return urlunsplit((parsed.scheme, parsed.netloc, parsed.path.rstrip('/'), '', '')).rstrip('/')
    return normalized


def _normalize_vllm_base_url(value: str) -> str:
    normalized = _normalize_http_base_url(value)
    for suffix in ('/v1/models', '/v1/chat/completions', '/v1/completions', '/v1'):
        if normalized.lower().endswith(suffix):
            return normalized[: -len(suffix)].rstrip('/')
    return normalized


def _repo_cache_root(storage_root: Path) -> Path:
    return storage_root / f"models--{OMNIVOICE_MODEL_ID.replace('/', '--')}"


def _local_omnivoice_dir(storage_root: Path) -> Path:
    return storage_root / 'OmniVoice'


def _latest_hf_snapshot(storage_root: Path) -> Path | None:
    snapshots_root = _repo_cache_root(storage_root) / 'snapshots'
    if not snapshots_root.exists():
        return None
    snapshots = [item for item in snapshots_root.iterdir() if item.is_dir()]
    if not snapshots:
        return None
    return max(snapshots, key=lambda item: item.stat().st_mtime)


def _directory_size_gb(path: Path | None) -> float | None:
    if path is None or not path.exists():
        return None
    total = 0
    try:
        for item in path.rglob('*'):
            if item.is_file():
                try:
                    total += item.stat().st_size
                except OSError:
                    pass
    except OSError:
        return None
    return round(total / (1024 ** 3), 3)


def _engine_model_statuses(request: Request) -> list[ModelDownloadStatus]:
    """Model status for an engine that is not OmniVoice: its weights folder, as the engine registry sees it."""
    from ..engines import engine_info

    settings = request.app.state.settings
    store = request.app.state.store
    spec = engine_spec(settings.runtime_backend)
    info = engine_info(spec, settings)
    key = (f'engine:{spec.id}', os.path.normcase(str(info.model_dir or '')))
    with store.model_download_lock:
        job = dict(store.model_download_jobs.get(key) or {})
    if job.get('status') == 'downloading':
        state = 'downloading'
    elif info.model_present:
        state = 'ready'
    elif job.get('status') == 'error':
        state = 'error'
    else:
        state = 'missing'
    model_dir = Path(info.model_dir) if info.model_dir else None
    return [
        ModelDownloadStatus(
            id=model_id,
            label=f'{info.label} ({info.model_id})',
            kind='model',
            status=state,
            local_path=str(model_dir) if info.model_present and model_dir else None,
            cache_path=str(model_dir) if model_dir and model_dir.exists() else None,
            error=str(job.get('error')) if state == 'error' and job.get('error') else None,
            updated_at=str(job.get('updated_at')) if job.get('updated_at') else None,
            storage_root=str(model_dir.parent) if model_dir else '',
            approx_size_gb=spec.approx_size_gb,
            size_on_disk_gb=_directory_size_gb(model_dir) if model_dir and model_dir.exists() else None,
        )
        for model_id in selectable_models(settings)
    ]


def _engine_download_source(settings: Any, backend: str) -> tuple[str, str | None, Path] | None:
    """(repo, pinned revision, target folder) of an engine the server downloads itself, None for a manual download.
    Audio8 runs model code from its folder, so only the reviewed revision of audio8/variants.py gets there."""
    if backend == 'ming':
        return MING_REPO_ID, None, Path(settings.ming_model_dir)
    if backend in AUDIO8_VARIANTS:
        variant = AUDIO8_VARIANTS[backend]
        return variant.repo_id, variant.revision, audio8_model_dir(settings, backend)
    return None


def _queue_engine_model_download(request: Request, model_id: str, engine: str | None = None) -> dict[str, Any]:
    """Ming and Audio8: snapshot of the public repo into the engine's folder, also before the engine is selected
    (engine='ming'). Phonon's checkpoint is gated (manual download)."""
    settings = request.app.state.settings
    store = request.app.state.store
    if engine is None and model_id not in settings.supported_models:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail='Unsupported model id')
    backend = engine or settings.runtime_backend
    source = _engine_download_source(settings, backend)
    if source is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f'{backend} checkpoints are downloaded by hand (gated repository, CC-BY-NC-4.0).',
        )
    repo_id, revision, target = source
    key = (f'engine:{backend}', os.path.normcase(str(target)))
    with store.model_download_lock:
        existing = store.model_download_jobs.get(key)
        if existing and existing.get('status') == 'downloading':
            return dict(existing)
        job = {
            'model_id': model_id,
            'repo_id': repo_id,
            'storage_root': str(target),
            'status': 'downloading',
            'error': None,
            'updated_at': utcnow().isoformat(),
        }
        store.model_download_jobs[key] = job

    def worker() -> None:
        try:
            from huggingface_hub import snapshot_download

            target.mkdir(parents=True, exist_ok=True)
            snapshot_download(repo_id, local_dir=str(target), **({'revision': revision} if revision else {}))
            next_job = {**job, 'status': 'ready', 'error': None, 'updated_at': utcnow().isoformat()}
        except Exception as exc:
            next_job = {**job, 'status': 'error', 'error': str(exc), 'updated_at': utcnow().isoformat()}
        with store.model_download_lock:
            store.model_download_jobs[key] = next_job

    threading.Thread(target=worker, daemon=True).start()
    return job


def _engine_serves_omnivoice_models(settings: Any) -> bool:
    spec = engine_spec(settings.runtime_backend)
    return spec is None or spec.native_model_ids


def _model_download_statuses(request: Request, storage_path: str | None = None) -> list[ModelDownloadStatus]:
    settings = request.app.state.settings
    store = request.app.state.store
    if not _engine_serves_omnivoice_models(settings):
        return _engine_model_statuses(request)
    storage_root = _model_download_storage_root(settings, storage_path)
    storage_root.mkdir(parents=True, exist_ok=True)
    key = _model_download_key(storage_root)
    with store.model_download_lock:
        job = dict(store.model_download_jobs.get(key) or {})

    local_dir = _local_omnivoice_dir(storage_root)
    repo_root = _repo_cache_root(storage_root)
    snapshot = _latest_hf_snapshot(storage_root)
    ready_path = local_dir if local_dir.exists() else snapshot
    cache_path = local_dir if local_dir.exists() else repo_root if repo_root.exists() else None
    size_source = ready_path or cache_path

    if job.get('status') == 'downloading':
        status = 'downloading'
    elif ready_path or job.get('status') == 'ready':
        status = 'ready'
    elif job.get('status') == 'error':
        status = 'error'
    elif repo_root.exists():
        status = 'partial'
    else:
        status = 'missing'

    statuses: list[ModelDownloadStatus] = []
    for model_id in selectable_models(settings):
        metadata = MODEL_DOWNLOAD_META.get(model_id, {})
        statuses.append(
            ModelDownloadStatus(
                id=model_id,
                label=str(metadata.get('label') or model_id),
                kind=str(metadata.get('kind') or 'model'),
                status=status,
                local_path=str(ready_path) if ready_path else None,
                cache_path=str(cache_path) if cache_path else None,
                error=str(job.get('error')) if job.get('status') == 'error' and job.get('error') else None,
                updated_at=str(job.get('updated_at')) if job.get('updated_at') else None,
                storage_root=str(storage_root),
                approx_size_gb=metadata.get('approx_size_gb'),
                size_on_disk_gb=_directory_size_gb(size_source),
            )
        )
    return statuses


def _queue_model_download(
    request: Request, model_id: str, storage_path: str | None = None, engine: str | None = None
) -> dict[str, Any]:
    settings = request.app.state.settings
    store = request.app.state.store
    spec = engine_spec(engine or settings.runtime_backend)
    if spec is not None and not spec.native_model_ids:
        return _queue_engine_model_download(request, model_id, engine)
    if engine is None and model_id not in settings.supported_models:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail='Unsupported model id')
    storage_root = _model_download_storage_root(settings, storage_path)
    storage_root.mkdir(parents=True, exist_ok=True)
    key = _model_download_key(storage_root)

    with store.model_download_lock:
        existing = store.model_download_jobs.get(key)
        if existing and existing.get('status') == 'downloading':
            return dict(existing)
        job = {
            'model_id': model_id,
            'repo_id': OMNIVOICE_MODEL_ID,
            'storage_root': str(storage_root),
            'status': 'downloading',
            'error': None,
            'updated_at': utcnow().isoformat(),
        }
        store.model_download_jobs[key] = job

    if settings.runtime_backend.lower() == 'mock':
        with store.model_download_lock:
            store.model_download_jobs[key] = {**job, 'status': 'ready', 'updated_at': utcnow().isoformat()}
            return dict(store.model_download_jobs[key])

    def worker() -> None:
        try:
            from huggingface_hub import snapshot_download

            snapshot_download(OMNIVOICE_MODEL_ID, cache_dir=str(storage_root), resume_download=True)
            next_job = {**job, 'status': 'ready', 'error': None, 'updated_at': utcnow().isoformat()}
        except Exception as exc:
            next_job = {**job, 'status': 'error', 'error': str(exc), 'updated_at': utcnow().isoformat()}
        with store.model_download_lock:
            store.model_download_jobs[key] = next_job

    threading.Thread(target=worker, daemon=True).start()
    return job


def _delete_model_cache(request: Request, model_id: str, storage_path: str | None = None) -> dict[str, Any]:
    settings = request.app.state.settings
    store = request.app.state.store
    if not _engine_serves_omnivoice_models(settings):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f'Delete the {settings.runtime_backend} model folder by hand; the server does not remove it.',
        )
    if model_id not in settings.supported_models:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail='Unsupported model id')
    if model_id.startswith('local/'):
        # This removes the shared base weights, whatever id it is given. A checkpoint has its own delete.
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail='A promoted checkpoint has no model cache here. Delete it under Finetune, Training.',
        )
    storage_root = _model_download_storage_root(settings, storage_path)
    key = _model_download_key(storage_root)
    with store.model_download_lock:
        existing = store.model_download_jobs.get(key)
        if existing and existing.get('status') == 'downloading':
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail='Model is still downloading')

    local_dir = _local_omnivoice_dir(storage_root)
    repo_root = _repo_cache_root(storage_root)
    target = local_dir if local_dir.exists() else repo_root if repo_root.exists() else None
    removed = False
    removed_path = None
    if target is not None:
        shutil.rmtree(target, ignore_errors=False)
        removed = True
        removed_path = str(target)

    with store.model_download_lock:
        store.model_download_jobs.pop(key, None)
    return {'ok': True, 'removed': removed, 'removed_path': removed_path}


def _job_item(request: Request, job_id: str) -> JobListItem:
    job = request.app.state.store.jobs[job_id]
    return JobListItem(
        job_id=job.job_id,
        status=job.status,
        model=job.model_used or job.request.model,
        task_type=_effective_task_type(job.request.model or job.model_used, job.request.task_type),
        voice=job.request.voice,
        input_preview=job.preview(),
        queue_position=job.queue_position,
        eta_ms=job.eta_ms,
        created_at=job.created_at,
        updated_at=job.updated_at,
        metrics=job.metrics,
        error_message=job.error_message,
    )


def _job_detail(request: Request, job_id: str) -> JobDetailResponse:
    job = request.app.state.store.jobs[job_id]
    return JobDetailResponse(
        job_id=job.job_id,
        status=job.status,
        model=job.model_used or job.request.model,
        task_type=_effective_task_type(job.request.model or job.model_used, job.request.task_type),
        voice=job.request.voice,
        input_preview=job.preview(),
        queue_position=job.queue_position,
        eta_ms=job.eta_ms,
        created_at=job.created_at,
        updated_at=job.updated_at,
        metrics=job.metrics,
        error_message=job.error_message,
        started_at=job.started_at,
        first_audio_at=job.first_audio_at,
        completed_at=job.completed_at,
        sentences_total=job.sentences_total,
        batch_count=int(job.metrics.get('batch_count') or 0),
        text_optimization=_text_optimization_info(job),
    )


def _dashboard_snapshot(request: Request) -> DashboardSnapshot:
    store = request.app.state.store
    stats = request.app.state.stats_service.build_stats(store)
    gpu: GpuStatsResponse = request.app.state.stats_service.build_gpu_stats()
    current_batch = None
    if store.current_batch:
        current_batch = BatchSnapshot(
            batch_id=store.current_batch['batch_id'],
            model_id=store.current_batch['model_id'],
            task_type=TaskType(store.current_batch['task_type']),
            voice=store.current_batch.get('voice'),
            language=store.current_batch.get('language'),
            size=store.current_batch['size'],
            started_at=store.current_batch['started_at'],
            request_ids=list(store.current_batch.get('request_ids', [])),
            sentence_indices=list(store.current_batch.get('sentence_indices', [])),
        )

    recent_batches = [
        BatchSnapshot(
            batch_id=item['batch_id'],
            model_id=item['model_id'],
            task_type=TaskType(item['task_type']),
            voice=item.get('voice'),
            language=item.get('language'),
            size=item['size'],
            started_at=item['started_at'],
            request_ids=list(item.get('request_ids', [])),
            sentence_indices=list(item.get('sentence_indices', [])),
        )
        for item in list(store.recent_batches)[-10:]
    ]

    overview = DashboardOverview(
        active_model=stats.active_model,
        queue_depth=stats.queue_depth,
        active_requests=store.active_requests(),
        worker_state=stats.worker_state,
        ttfa_ms_avg=stats.rolling.ttfa_ms_avg,
        queue_wait_ms_avg=stats.rolling.queue_wait_ms_avg,
        job_wall_ms_avg=stats.rolling.job_wall_ms_avg,
        realtime_x_avg=stats.rolling.realtime_x_avg,
        realtime_x_live=live_throughput_x(store.audio_output_events, time.monotonic()),
        ttfa_ms_live=live_mean(store.ttfa_events, time.monotonic()),
        jobs_total=stats.global_.jobs_total,
        jobs_failed_total=store.total_jobs_failed,
        audio_seconds_total=stats.global_.audio_seconds_total,
        gpu_name=gpu.name,
        gpu_memory_used_mb=gpu.memory_used_mb,
        gpu_memory_total_mb=gpu.memory_total_mb,
        gpu_utilization_pct=gpu.utilization_percent,
        gpu_temperature_c=gpu.temperature_c,
        gpu_process_memory_mb=gpu.process_memory_mb,
        gpu_index=gpu.nvml_index,
    )
    jobs = [_job_item(request, job_id) for job_id in sorted(store.jobs, key=lambda value: store.jobs[value].created_at, reverse=True)[:24]]
    return DashboardSnapshot(
        overview=overview,
        settings=_settings_response_for(request),
        models=_model_items(request),
        selectable_models=selectable_models(request.app.state.settings),
        voices=_voice_items(request, include_details=True),
        jobs=jobs,
        current_batch=current_batch,
        recent_batches=recent_batches,
    )


async def _submit_or_429(
    queue: QueueService,
    payload: SpeechRequest,
    *,
    owner_scope: str = 'public',
    api_key_id: str | None = None,
    stream_consumer: str | None = None,
    load_client: str | None = None,
):
    switcher = switcher_for(queue.store)
    if switcher is not None:
        # During a live engine switch new requests wait and then go to the new engine.
        await switcher.wait_ready()
    # Only a model the admin loaded may be named (ModelNotLoadedError -> 404); nothing is loaded for a request.
    model = canonical_model(queue.settings, payload.model)
    if model != payload.model:
        payload = payload.model_copy(update={'model': model})
    # A model id the active engine does not serve (e.g. an OmniVoice id while Ming runs) uses its default.
    payload = map_speech_request(queue.settings, payload)
    try:
        return await queue.submit(
            payload,
            owner_scope=owner_scope,
            api_key_id=api_key_id,
            stream_consumer=stream_consumer,
            load_client=load_client,
        )
    except QueueSaturatedError as exc:
        # Genuine rate limit -> retryable.
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)) from exc
    except RequestTooLargeError as exc:
        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail=str(exc)) from exc
    except InvalidRequestFieldsError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except RuntimeError as exc:
        # Validation failures (empty input, bad voice/model) are permanent -> 400, not 429.
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@health.get('/health')
async def healthcheck() -> dict[str, bool]:
    return {'ok': True}


@router.get('/api/health')
async def healthcheck_api() -> dict[str, bool]:
    return await healthcheck()


# --- Auth: username/password login backed by an httpOnly session cookie ---
@router.post('/api/admin/auth/login')
async def admin_login(payload: LoginPayload, request: Request, response: Response) -> dict[str, Any]:
    require_same_origin(request)
    store = request.app.state.store
    if login_rate_limited(request):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail='Too many failed logins. Wait a minute and try again.',
        )
    user = await asyncio.to_thread(store.verify_user, payload.username, payload.password)
    if not user:
        record_login_failure(request)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail='Invalid username or password.')
    clear_login_failures(request)
    token = store.create_session(user['username'])
    store.touch_login(user['username'])
    set_session_cookie(response, request, token)
    return {'username': user['username'], 'must_change_password': bool(user.get('must_change_password'))}


@router.get('/api/admin/auth/setup')
async def admin_auth_setup(request: Request) -> dict[str, bool]:
    """Public: whether the initial password still has to be changed (the login page shows the default then)."""
    return {'setup_pending': request.app.state.store.setup_pending()}


@router.post('/api/admin/auth/logout')
async def admin_logout(request: Request, response: Response, _: dict = Depends(require_session)) -> dict[str, bool]:
    request.app.state.store.delete_session(request.cookies.get(SESSION_COOKIE_NAME))
    clear_session_cookie(response)
    return {'ok': True}


@router.get('/api/admin/auth/whoami')
async def admin_whoami(ctx: dict = Depends(require_session)) -> dict[str, Any]:
    return {'username': ctx['username'], 'must_change_password': ctx['must_change_password']}


@router.post('/api/admin/auth/change-password')
async def admin_change_password(
    payload: ChangePasswordPayload, request: Request, response: Response, ctx: dict = Depends(require_session)
) -> dict[str, Any]:
    store = request.app.state.store
    if not store.verify_user(ctx['username'], payload.current_password):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail='Current password is incorrect.')
    if len(payload.new_password or '') < 8:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail='Password must be at least 8 characters.')
    if payload.new_password == payload.current_password:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail='The new password must differ from the current one.')
    store.set_password(ctx['username'], payload.new_password)
    token = store.create_session(ctx['username'])
    set_session_cookie(response, request, token)
    return {'ok': True, 'must_change_password': False}


# --- Client API keys (admin-managed; authorize the public synthesis endpoints) ---
@admin.get('/api-keys')
async def list_admin_api_keys(request: Request) -> dict[str, Any]:
    return {'keys': request.app.state.store.list_api_keys()}


@admin.post('/api-keys')
async def create_admin_api_key(payload: CreateApiKeyPayload, request: Request) -> dict[str, Any]:
    return request.app.state.store.create_api_key(payload.alias)


@admin.delete('/api-keys/{key_id}')
async def delete_admin_api_key(key_id: str, request: Request) -> dict[str, bool]:
    if not request.app.state.store.delete_api_key(key_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='API key not found.')
    return {'ok': True}


@admin.get('/settings', response_model=ServerSettingsResponse)
async def get_admin_settings(request: Request) -> ServerSettingsResponse:
    return _settings_response_for(request)


@admin.put('/settings', response_model=ServerSettingsResponse)
async def update_admin_settings(request: Request, payload: ServerSettingsUpdateRequest) -> ServerSettingsResponse:
    settings = request.app.state.settings
    store = request.app.state.store
    switcher = _engine_switcher(request)
    if switcher is not None and switcher.switching:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f'An engine switch to {switcher.status.to_backend} is running; save the settings when it is done.',
        )
    switch_target = payload.runtime_backend if payload.runtime_backend != settings.runtime_backend else None
    if switch_target is not None:
        # Fail before anything is applied when the engine cannot be switched to.
        _check_engine_target(request, switch_target)
    previous_tuned = tuned_values(settings)
    previous_loaded = loaded_entries(settings)

    # Check everything that can refuse the PUT before the first value is set: a refused save changes nothing.
    requested_models = (
        _requested_loaded_models(settings, payload)
        if payload.loaded_models is not None or payload.default_model is not None else None
    )
    preferred_device = attention_implementation = torch_dtype = None
    try:
        if payload.preferred_device is not None:
            preferred_device = normalize_runtime_device(payload.preferred_device)
        if payload.attention_implementation is not None:
            attention_implementation = normalize_attention_implementation(payload.attention_implementation)
        if payload.torch_dtype is not None:
            torch_dtype = normalize_torch_dtype(payload.torch_dtype)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if requested_models is not None:
        entries, default = requested_models
        settings.loaded_models = entries
        settings.active_model = default
        store.active_model = default
    if payload.default_voice is not None:
        settings.default_voice = payload.default_voice
    if payload.model_directory is not None:
        settings.models_root_dir = Path(payload.model_directory).expanduser()
        settings.models_root_dir.mkdir(parents=True, exist_ok=True)
    if payload.whisper_base_url is not None:
        settings.whisper_base_url = payload.whisper_base_url or None
    if payload.whisper_path is not None:
        settings.whisper_path = ''
    if payload.vllm_base_url is not None:
        settings.vllm_base_url = payload.vllm_base_url
    if payload.vllm_model is not None:
        settings.vllm_model = payload.vllm_model
    if payload.wer_concurrency is not None:
        settings.wer_concurrency = payload.wer_concurrency
    if payload.wer_transcription_concurrency is not None:
        settings.wer_transcription_concurrency = payload.wer_transcription_concurrency
    if payload.retention_days is not None:
        settings.retention_days = payload.retention_days
    if payload.queue_limit is not None:
        settings.max_queue_size = payload.queue_limit
        store.max_queue_size = payload.queue_limit
    if payload.allow_model_downloads is not None:
        settings.allow_model_downloads = payload.allow_model_downloads
    if preferred_device is not None:
        settings.preferred_device = preferred_device
    if attention_implementation is not None:
        settings.attention_implementation = attention_implementation
    if payload.enable_flashinfer is not None:
        settings.enable_flashinfer = payload.enable_flashinfer
    if torch_dtype is not None:
        settings.torch_dtype = torch_dtype
    if payload.compile_model is not None:
        settings.compile_model = payload.compile_model
    if payload.compile_cudagraphs is not None:
        settings.compile_cudagraphs = payload.compile_cudagraphs
    if payload.sdpa_prefer_cudnn is not None:
        settings.sdpa_prefer_cudnn = payload.sdpa_prefer_cudnn
    if payload.packed_cfg is not None:
        settings.packed_cfg = payload.packed_cfg
    if payload.cuda_graph_max_rows is not None:
        settings.cuda_graph_max_rows = payload.cuda_graph_max_rows
    if payload.packed_length_bucket is not None:
        settings.packed_length_bucket = payload.packed_length_bucket
    if payload.stream_first_preempt is not None:
        settings.stream_first_preempt = payload.stream_first_preempt
    if payload.cudagraph_skip_dynamic_graphs is not None:
        settings.cudagraph_skip_dynamic_graphs = payload.cudagraph_skip_dynamic_graphs
    if payload.cuda_memory_trim_after_batch is not None:
        settings.cuda_memory_trim_after_batch = payload.cuda_memory_trim_after_batch
    if payload.cuda_memory_trim_idle_delay_s is not None:
        settings.cuda_memory_trim_idle_delay_s = payload.cuda_memory_trim_idle_delay_s
    if payload.warmup_on_startup is not None:
        settings.warmup_on_startup = payload.warmup_on_startup
    if payload.poll_interval_ms is not None:
        settings.frontend_poll_interval_ms = payload.poll_interval_ms
    if payload.theme is not None:
        settings.frontend_theme = payload.theme
    if payload.sentence_chunking is not None:
        settings.sentence_chunking = payload.sentence_chunking
    if payload.short_sentence_merge_max_chars is not None:
        settings.short_sentence_merge_max_chars = payload.short_sentence_merge_max_chars
    if payload.following_sentence_merge_min_chars is not None:
        settings.following_sentence_merge_min_chars = payload.following_sentence_merge_min_chars
    if payload.max_parallel_requests is not None:
        settings.max_parallel_requests = payload.max_parallel_requests
    if payload.max_batch_size is not None:
        settings.max_batch_size = payload.max_batch_size
    if payload.batch_wait_ms is not None:
        settings.batch_wait_ms = payload.batch_wait_ms
    if payload.vram_budget_mb is not None:
        settings.vram_budget_mb = payload.vram_budget_mb
    if payload.max_input_chars is not None:
        settings.max_input_chars = payload.max_input_chars
    if payload.stream_chunk_ms is not None:
        settings.stream_chunk_ms = payload.stream_chunk_ms
    if payload.stream_prebuffer_ms is not None:
        settings.stream_prebuffer_ms = payload.stream_prebuffer_ms
    if payload.num_step is not None:
        settings.num_step = payload.num_step
    if payload.guidance_scale is not None:
        settings.guidance_scale = payload.guidance_scale
    if payload.duration is not None:
        settings.duration = payload.duration
    if payload.t_shift is not None:
        settings.t_shift = payload.t_shift
    if payload.denoise is not None:
        settings.denoise = payload.denoise
    if payload.preprocess_prompt is not None:
        settings.preprocess_prompt = payload.preprocess_prompt
    if payload.postprocess_output is not None:
        settings.postprocess_output = payload.postprocess_output
    if payload.audio_chunk_duration is not None:
        settings.audio_chunk_duration = payload.audio_chunk_duration
    if payload.audio_chunk_threshold is not None:
        settings.audio_chunk_threshold = payload.audio_chunk_threshold
    if payload.position_temperature is not None:
        settings.position_temperature = payload.position_temperature
    if payload.class_temperature is not None:
        settings.class_temperature = payload.class_temperature
    if payload.text_optimization_default is not None:
        settings.text_optimization_default = payload.text_optimization_default
    if payload.table_speech_default is not None:
        settings.table_speech_default = payload.table_speech_default
    # Ming engine knobs: read when the Ming model loads (switch, reload or restart).
    if payload.ming_model_id is not None and payload.ming_model_id.strip():
        settings.ming_model_id = payload.ming_model_id.strip()
    if payload.ming_model_dir is not None and payload.ming_model_dir.strip():
        settings.ming_model_dir = Path(payload.ming_model_dir.strip()).expanduser()
    if payload.ming_max_slots is not None:
        settings.ming_max_slots = payload.ming_max_slots
    if payload.ming_cuda_graphs is not None:
        settings.ming_cuda_graphs = payload.ming_cuda_graphs
    if payload.ming_output_sample_rate is not None:
        settings.ming_output_sample_rate = payload.ming_output_sample_rate
    if payload.ming_first_chunk_latents is not None:
        settings.ming_first_chunk_latents = payload.ming_first_chunk_latents
    if payload.ming_max_chunk_latents is not None:
        settings.ming_max_chunk_latents = payload.ming_max_chunk_latents
    # Phonon engine knobs: read when the Phonon engines load (switch, reload or restart).
    if payload.phonon_lang is not None and payload.phonon_lang.strip():
        settings.phonon_lang = payload.phonon_lang.strip()
    if payload.phonon_quant is not None and payload.phonon_quant.strip():
        settings.phonon_quant = payload.phonon_quant.strip()
    if payload.phonon_workers is not None:
        settings.phonon_workers = payload.phonon_workers
    if payload.phonon_threads is not None:
        settings.phonon_threads = payload.phonon_threads
    # Audio8 engine knobs: read when an Audio8 model loads (switch, reload or restart).
    for name in AUDIO8_SETTINGS_FIELDS:
        if getattr(payload, name) is not None:
            setattr(settings, name, getattr(payload, name))

    if switch_target is not None:
        sent = {name for name in payload.model_fields_set if getattr(payload, name) is not None}
        stage_switch_values(settings, switch_target, previous_tuned, sent)
    else:
        settings.engine_profiles[settings.runtime_backend] = tuned_values(settings)
    save_runtime_settings(settings)
    if switch_target is not None:
        await _start_engine_switch(request, switch_target)
    elif loaded_entries(settings) != previous_loaded:
        _apply_loaded_models(request)
    return _settings_response_for(request)


def _requested_loaded_models(settings: Any, payload: ServerSettingsUpdateRequest) -> tuple[list[dict[str, Any]], str]:
    """(loaded_models, default) after a settings PUT; HTTP 400 for anything the server would not serve.

    loaded_models replaces the whole list. A PUT with only default_model (older admin pages) makes that model the
    default: a loaded one directly, any other catalog model takes the place of the default entry (of the entry of the
    same checkpoint, keeping its overrides)."""
    current = loaded_entries(settings)
    spec = engine_spec(settings.runtime_backend)
    if payload.loaded_models is not None:
        try:
            entries = clean_loaded_models(list(payload.loaded_models), strict=True)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        if not entries:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail='loaded_models needs at least one model')
    else:
        entries = [dict(entry) for entry in current]
    keys: set[str] = set()
    for entry in entries:
        if entry['id'] not in settings.supported_models:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=f"Unsupported model {entry['id']!r}: not a model of this server",
            )
        key = checkpoint_key(entry['id'])
        if key in keys:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=f"{entry['id']} is the same checkpoint as another loaded model",
            )
        keys.add(key)
        try:
            if 'preferred_device' in entry:
                entry['preferred_device'] = normalize_runtime_device(entry['preferred_device'])
            if 'torch_dtype' in entry:
                entry['torch_dtype'] = normalize_torch_dtype(entry['torch_dtype'])
            if 'attention_implementation' in entry:
                entry['attention_implementation'] = normalize_attention_implementation(entry['attention_implementation'])
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"{entry['id']}: {exc}") from exc
    # Ming, Audio8 and Phonon serve one model, and what is saved meanwhile is OmniVoice's own list: changed ids or
    # per-model settings would be dropped silently, so they are refused (the order alone is no change).
    if (
        payload.loaded_models is not None and spec is not None and not spec.native_model_ids
        and sorted(entries, key=lambda entry: entry['id']) != sorted(current, key=lambda entry: entry['id'])
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f'{spec.label} serves one model; loaded_models and their settings can be changed on OmniVoice.',
        )
    ids = [entry['id'] for entry in entries]
    default = payload.default_model
    if default is None:
        default = settings.active_model if settings.active_model in ids else ids[0]
    elif default not in settings.supported_models:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail='Unsupported default model')
    elif default not in ids:
        if payload.loaded_models is not None:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail='default_model must be one of loaded_models')
        same = next((entry for entry in entries if checkpoint_key(entry['id']) == checkpoint_key(default)), None)
        if same is not None:
            same['id'] = default
        else:
            entries[0] = {'id': default}
    return entries, default


def _apply_loaded_models(request: Request) -> None:
    """Load added models, release removed ones, reload the one whose overrides changed: in the background, so the save
    returns at once (model_states shows loading/ready/failed per model). The other models keep serving meanwhile."""
    state = request.app.state
    apply = getattr(state.synthesizer, 'apply_loaded_models', None)
    if not callable(apply):
        return

    async def run() -> None:
        try:
            await apply()
        finally:
            state.store.models_loaded.clear()
            resident = getattr(state.synthesizer, 'resident_models', None)
            if callable(resident):
                state.store.models_loaded.update(resident())
            await state.events.publish('dashboard.snapshot', {'reason': 'models.applied'})

    spawn_tracked_task(state.store, run(), label='apply loaded_models')


@admin.get('/runtime/devices', response_model=RuntimeDeviceListResponse)
async def list_runtime_devices(request: Request) -> RuntimeDeviceListResponse:
    settings = request.app.state.settings
    try:
        preferred_device = normalize_runtime_device(settings.preferred_device)
    except ValueError:
        preferred_device = 'cuda:0'
    devices = [RuntimeDeviceInfo(**device) for device in query_runtime_devices(preferred_device)]
    return RuntimeDeviceListResponse(preferred_device=preferred_device, devices=devices)


def _check_engine_target(request: Request, backend: str) -> None:
    switcher = _engine_switcher(request)
    if switcher is None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail='The engine cannot be switched in this app.')
    if switcher.switching:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f'An engine switch to {switcher.status.to_backend} is already running.')
    try:
        switcher.check_target(backend)
    except EngineSwitchError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


async def _start_engine_switch(request: Request, backend: str, *, wait: bool = False, drain_timeout_s: float = 120.0) -> EngineSwitchStatus:
    switcher = _engine_switcher(request)
    if switcher is None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail='The engine cannot be switched in this app.')
    try:
        result = await switcher.request_switch(backend, wait=wait, drain_timeout_s=drain_timeout_s)
    except EngineSwitchError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    return result.model_copy()


def _with_download_state(request: Request, engines: list[Any]) -> list[Any]:
    """A download can run for an engine that is not active, so its progress and error show on the engine list."""
    settings = request.app.state.settings
    store = request.app.state.store
    for info in engines:
        if info.id == 'omnivoice':
            key = _model_download_key(_model_download_storage_root(settings))
        else:
            key = (f'engine:{info.id}', os.path.normcase(str(info.model_dir or '')))
        with store.model_download_lock:
            job = dict(store.model_download_jobs.get(key) or {})
        if job.get('status') == 'downloading':
            info.downloadable = info.available = False
            info.detail = 'Download laeuft.'
            if not info.active:
                info.status = 'downloading'
        elif job.get('status') == 'error' and not info.model_present:
            info.detail = f"Download fehlgeschlagen: {job.get('error')}"
    return engines


def _engine_list(request: Request) -> EngineListResponse:
    settings = request.app.state.settings
    switcher = _engine_switcher(request)
    return EngineListResponse(
        active=settings.runtime_backend,
        env_override=env_backend_override(),
        engines=_with_download_state(request, list_engines(settings, getattr(request.app.state, 'synthesizer', None))),
        switch=switcher.status.model_copy() if switcher is not None else EngineSwitchStatus(),
        server_settings_fields=list(SERVER_SETTINGS_FIELDS),
    )


@admin.get('/runtime/engines', response_model=EngineListResponse)
async def list_runtime_engines(request: Request) -> EngineListResponse:
    """Every TTS engine with its install state, plus the progress of a running (or the last) live switch."""
    return await asyncio.to_thread(_engine_list, request)


@admin.post('/runtime/backend', response_model=EngineListResponse)
async def switch_runtime_backend(request: Request, payload: EngineSwitchRequest) -> EngineListResponse:
    """Switch the TTS engine without a restart. Running jobs finish on the old engine (cancelled after
    drain_timeout_s), queued and new requests go to the new one. The choice is saved in runtime_settings.json."""
    await _start_engine_switch(request, payload.backend, wait=payload.wait, drain_timeout_s=payload.drain_timeout_s)
    return await asyncio.to_thread(_engine_list, request)


@admin.get('/settings/presets', response_model=SettingsPresetListResponse)
async def list_settings_presets(request: Request, engine: str | None = None) -> SettingsPresetListResponse:
    data_dir = request.app.state.settings.data_dir
    # Off the event loop: card matching for the two-card tier queries the CUDA devices.
    items = await asyncio.to_thread(_list_presets, data_dir)
    if engine is not None:
        items = [item for item in items if item['engine'] == engine.strip().lower()]
    return SettingsPresetListResponse(presets=[SettingsPresetItem(**item) for item in items])


# :path because a preset name may hold a slash: the server decodes %2F before it routes.
@admin.put('/settings/presets/{name:path}', response_model=SettingsPresetItem)
async def save_settings_preset(request: Request, name: str, payload: SettingsPresetSaveRequest) -> SettingsPresetItem:
    data_dir = request.app.state.settings.data_dir
    try:
        entry = _save_preset(data_dir, name, payload.values, now_iso=utcnow().isoformat())
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return SettingsPresetItem(**entry)


@admin.delete('/settings/presets/{name:path}')
async def delete_settings_preset(request: Request, name: str) -> dict[str, bool]:
    try:
        deleted = _delete_preset(request.app.state.settings.data_dir, name)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Preset not found')
    return {'ok': True}


@admin.get('/snapshot', response_model=DashboardSnapshot)
async def admin_snapshot(request: Request) -> DashboardSnapshot:
    return _dashboard_snapshot(request)


@admin.get('/models', response_model=ModelDownloadListResponse)
async def admin_models(request: Request, storage_path: str | None = None) -> ModelDownloadListResponse:
    return ModelDownloadListResponse(models=_model_download_statuses(request, storage_path=storage_path))


@admin.get('/vllm/models', response_model=VllmModelsResponse)
async def admin_vllm_models(request: Request, base_url: str | None = None) -> VllmModelsResponse:
    settings = request.app.state.settings
    target_base_url = _normalize_vllm_base_url(base_url or settings.vllm_base_url)
    selected = settings.vllm_model or None
    if not target_base_url:
        return VllmModelsResponse(ok=False, base_url='', selected_model=selected, error='Missing vLLM Base URL.')
    if target_base_url.lower() == 'mock' or settings.runtime_backend.lower() == 'mock':
        return VllmModelsResponse(ok=True, base_url=target_base_url, models=['mock-qwen3-35b'], selected_model=selected)
    try:
        models_url = f'{target_base_url}/v1/models'
        async with httpx.AsyncClient(timeout=10, trust_env=False) as client:
            response = await client.get(models_url)
            response.raise_for_status()
            payload = response.json()
    except Exception as exc:
        return VllmModelsResponse(ok=False, base_url=target_base_url, selected_model=selected, error=str(exc))
    models = []
    seen: set[str] = set()
    for item in payload.get('data') or []:
        model_id = str(item.get('id') or item.get('model') or '').strip()
        if model_id and model_id not in seen:
            models.append(model_id)
            seen.add(model_id)
    return VllmModelsResponse(ok=bool(models), base_url=target_base_url, models=models, selected_model=selected, error=None if models else 'vLLM returned no models.')


def _admin_model(request: Request, model: str | None) -> str:
    """The loaded model an admin model action names (None = the default). Admin actions act on loaded_models only and
    never change it or the default: a model that is not in loaded_models is a 409 (add it on the Models page)."""
    settings = request.app.state.settings
    requested = (model or '').strip() or None
    if served_entry(settings, requested) is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"{requested} is not in loaded_models; add it to the loaded models first.",
        )
    return requested or settings.active_model


def _refresh_models_loaded(request: Request, fallback: str | None = None) -> None:
    store = request.app.state.store
    store.models_loaded.clear()
    resident = getattr(request.app.state.synthesizer, 'resident_models', None)
    if callable(resident):
        store.models_loaded.update(resident())
    elif fallback:
        store.models_loaded.add(fallback)


@admin.post('/models/preload', response_model=ModelOperationResponse)
async def admin_preload_model(request: Request, payload: ModelOperationRequest) -> ModelOperationResponse:
    model_id, warm_ms = await request.app.state.synthesizer.preload(_admin_model(request, payload.model))
    _refresh_models_loaded(request, model_id)
    await request.app.state.events.publish('dashboard.snapshot', {'reason': 'model.preloaded', 'model': model_id})
    return ModelOperationResponse(ok=True, model=model_id, warm_ms=warm_ms, message='Model preloaded.')


@admin.post('/models/download', response_model=ModelDownloadActionResponse)
async def admin_download_model(request: Request, payload: ModelDownloadRequest) -> ModelDownloadActionResponse:
    settings = request.app.state.settings
    engine = (payload.engine or '').strip().lower() or None
    if engine is not None and engine not in DOWNLOAD_ENGINES:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f'Unknown download engine: {engine}')
    target = engine or settings.runtime_backend
    spec = engine_spec(target)
    if spec is None or spec.native_model_ids:
        # OmniVoice's own switch for fetching weights; Ming's explicit download says nothing about it.
        settings.allow_model_downloads = True
        save_runtime_settings(settings)
    switcher = _engine_switcher(request)
    model_id = payload.model_id or payload.model or engine_model(settings, target, switcher.baseline if switcher else None)
    job = _queue_model_download(request, model_id, storage_path=payload.storage_path, engine=engine)
    await request.app.state.events.publish('dashboard.snapshot', {'reason': 'model.downloaded', 'model': model_id})
    return ModelDownloadActionResponse(
        ok=True,
        job=job,
        models=_model_download_statuses(request, storage_path=payload.storage_path),
    )


@admin.post('/models/delete', response_model=ModelDownloadActionResponse)
async def admin_delete_model_cache(request: Request, payload: ModelDownloadRequest) -> ModelDownloadActionResponse:
    model_id = payload.model_id or payload.model or request.app.state.settings.active_model
    result = _delete_model_cache(request, model_id, storage_path=payload.storage_path)
    await request.app.state.events.publish('dashboard.snapshot', {'reason': 'model.cache_deleted', 'model': model_id})
    return ModelDownloadActionResponse(
        ok=True,
        removed=result.get('removed'),
        removed_path=result.get('removed_path'),
        models=_model_download_statuses(request, storage_path=payload.storage_path),
    )


@admin.post('/models/warmup', response_model=ModelOperationResponse)
async def admin_warmup_model(request: Request, payload: ModelOperationRequest) -> ModelOperationResponse:
    warmup_request = SpeechRequest(
        input='Warmup.',
        model=_admin_model(request, payload.model),
        task_type=payload.task_type,
        voice=payload.voice,
        instructions=payload.instructions or (
            DEFAULT_VOICE_DESIGN_INSTRUCT if payload.task_type == TaskType.voice_design else None
        ),
        language=payload.language or 'Auto',
    )
    model_id, warm_ms = await request.app.state.synthesizer.warmup(warmup_request.model, warmup_request)
    _refresh_models_loaded(request, model_id)
    await request.app.state.events.publish('dashboard.snapshot', {'reason': 'model.warmed', 'model': model_id})
    return ModelOperationResponse(ok=True, model=model_id, warm_ms=warm_ms, message='Warmup completed.')


@admin.post('/models/unload', response_model=ModelOperationResponse)
async def admin_unload_model(request: Request, payload: ModelOperationRequest) -> ModelOperationResponse:
    target = _admin_model(request, payload.model)
    synthesizer = request.app.state.synthesizer
    # One model where the engine holds several (it stays configured; its next request loads it again).
    unload_model = getattr(synthesizer, 'unload_model', None)
    model_id, warm_ms = await (unload_model(target) if callable(unload_model) else synthesizer.unload())
    _refresh_models_loaded(request)
    await request.app.state.events.publish('dashboard.snapshot', {'reason': 'model.unloaded', 'model': model_id})
    return ModelOperationResponse(ok=True, model=model_id, warm_ms=warm_ms, message='Model unloaded.')


@admin.post('/models/reload', response_model=ModelOperationResponse)
async def admin_reload_model(request: Request, payload: ModelOperationRequest) -> ModelOperationResponse:
    model_id, warm_ms = await request.app.state.synthesizer.reload(_admin_model(request, payload.model))
    _refresh_models_loaded(request, model_id)
    await request.app.state.events.publish('dashboard.snapshot', {'reason': 'model.reloaded', 'model': model_id})
    return ModelOperationResponse(ok=True, model=model_id, warm_ms=warm_ms, message='Model reloaded.')


@admin.post('/runtime/free-memory', response_model=MemoryCleanupResponse)
async def admin_free_memory(request: Request) -> MemoryCleanupResponse:
    cleanup = await request.app.state.synthesizer.free_memory()
    await request.app.state.events.publish('dashboard.snapshot', {'reason': 'runtime.memory_freed'})
    return MemoryCleanupResponse(
        ok=bool(cleanup.get('ok', True)),
        message=str(cleanup.get('message') or 'CUDA cache trimmed.'),
        memory_before_mb=cleanup.get('memory_before_mb'),
        memory_after_mb=cleanup.get('memory_after_mb'),
        memory_total_mb=cleanup.get('memory_total_mb'),
        released_mb=cleanup.get('released_mb'),
    )


PERF_SERVICE_NAME = 'G3 OmniVoice'


def perf_metrics(store: Any, now: float | None = None) -> list[dict[str, Any]]:
    """Service metrics of GET /api/admin/perf (STANDARD.md 4.1): realtime factor, queue depth, TTFA.

    Realtime factor = audio seconds delivered per wall second over the last 30 s (0 when idle). TTFA is the mean
    over the jobs that finished in the last 30 s, None when none did (unknown is not 0 ms)."""
    now = time.monotonic() if now is None else now
    window = LIVE_THROUGHPUT_WINDOW_S
    has_ttfa = any(when >= now - window for when, _ in store.ttfa_events)
    return [
        {'key': 'throughput', 'label': 'Realtime factor', 'unit': 'x',
         'value': live_throughput_x(store.audio_output_events, now), 'decimals': 2, 'window_s': int(window)},
        {'key': 'queue', 'label': 'Queue depth', 'unit': '', 'value': store.queue_depth(), 'decimals': 0,
         'integer': True},
        {'key': 'latency', 'label': 'TTFA', 'unit': 'ms',
         'value': live_mean(store.ttfa_events, now) if has_ttfa else None, 'decimals': 0, 'window_s': int(window)},
    ]


@admin.get('/perf')
async def admin_perf(request: Request) -> dict[str, Any]:
    """Shared performance contract (schema 1): GPU cards matched by UUID plus the service metrics."""
    metrics = perf_metrics(request.app.state.store)
    return await asyncio.to_thread(perf_payload, PERF_SERVICE_NAME, metrics)


@admin.get('/dashboard/stream')
async def admin_dashboard_stream(request: Request) -> StreamingResponse:
    events: EventHub = request.app.state.events
    queue = await events.subscribe()

    async def iterator() -> Any:
        try:
            yield EventHub.encode_sse('dashboard.snapshot', _dashboard_snapshot(request).model_dump(mode='json'))
            while True:
                if await request.is_disconnected():
                    break
                interval_seconds = max(0.25, min(float(request.app.state.settings.frontend_poll_interval_ms) / 1000.0, 5.0))
                try:
                    await asyncio.wait_for(queue.get(), timeout=interval_seconds)
                except asyncio.TimeoutError:
                    pass
                yield EventHub.encode_sse('dashboard.snapshot', _dashboard_snapshot(request).model_dump(mode='json'))
        finally:
            events.unsubscribe(queue)

    return StreamingResponse(iterator(), media_type='text/event-stream')


@admin.get('/jobs', response_model=list[JobListItem])
async def admin_jobs(request: Request) -> list[JobListItem]:
    return [
        _job_item(request, job_id)
        for job_id in sorted(request.app.state.store.jobs, key=lambda value: request.app.state.store.jobs[value].created_at, reverse=True)
    ]


@admin.get('/jobs/{job_id}', response_model=JobDetailResponse)
async def admin_job_detail(request: Request, job_id: str) -> JobDetailResponse:
    if job_id not in request.app.state.store.jobs:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Job not found')
    return _job_detail(request, job_id)


@admin.get('/jobs/{job_id}/audio')
async def admin_job_audio(
    request: Request, job_id: str, format: str | None = None, opus_bitrate: int | None = None
) -> Response:
    return _completed_job_audio_response(request, job_id, format, opus_bitrate)


@admin.delete('/jobs/{job_id}')
async def admin_delete_job(request: Request, job_id: str) -> dict[str, bool]:
    queue: QueueService = request.app.state.queue_service
    if job_id not in request.app.state.store.jobs:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Job not found')
    await queue.delete(job_id)
    return {'ok': True}


@admin.post('/benchmarks/runs', response_model=BenchmarkRunResponse)
async def admin_create_benchmark(request: Request, payload: BenchmarkRunCreateRequest) -> BenchmarkRunResponse:
    service: BenchmarkService = request.app.state.benchmark_service
    settings = request.app.state.settings
    bound_requests = [_bind_voice_revision(request, case.request) for case in payload.cases]
    # Benchmarks run on loaded models only (an unloaded one is a 404, never loaded for the run).
    cases = [
        case.model_copy(update={'request': map_speech_request(settings, _loaded_request(settings, speech))})
        for case, speech in zip(payload.cases, bound_requests)
    ]
    payload = payload.model_copy(update={'cases': cases})
    return await service.create_run(payload)


def _loaded_request(settings: Any, speech: SpeechRequest) -> SpeechRequest:
    model = canonical_model(settings, speech.model)
    return speech if model == speech.model else speech.model_copy(update={'model': model})


@admin.get('/benchmarks/runs', response_model=list[BenchmarkRunResponse])
async def admin_list_benchmarks(request: Request) -> list[BenchmarkRunResponse]:
    service: BenchmarkService = request.app.state.benchmark_service
    return await service.list_runs()


@admin.post('/wer-benchmarks/runs', response_model=WerBenchmarkRunResponse)
async def admin_create_wer_benchmark(request: Request, payload: WerBenchmarkCreateRequest) -> WerBenchmarkRunResponse:
    service: WerBenchmarkService = request.app.state.wer_benchmark_service
    settings = request.app.state.settings
    speech = _bind_voice_revision(request, payload.request)
    payload = payload.model_copy(update={'request': map_speech_request(settings, _loaded_request(settings, speech))})
    voice = (payload.request.voice or '').strip()
    if voice and speech.expected_revision is None:
        store = request.app.state.store
        known = {p.voice_id.casefold() for p in store.voice_profiles.values()}
        known |= {p.name.casefold() for p in store.voice_profiles.values() if p.name}
        known |= {name.casefold() for name in request.app.state.settings.built_in_voices}
        if voice.casefold() not in known:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f'Voice {voice!r} not found.')
    return await service.create_run(payload)


@admin.get('/wer-benchmarks/runs/{run_id}/deviations', response_model=WerBenchmarkDeviationsResponse)
async def admin_wer_benchmark_deviations(request: Request, run_id: str, offset: int = 0, limit: int = 100) -> WerBenchmarkDeviationsResponse:
    service: WerBenchmarkService = request.app.state.wer_benchmark_service
    try:
        total, items = service.deviations(run_id, offset=max(0, offset), limit=min(max(1, limit), 500))
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='WER run not found') from exc
    return WerBenchmarkDeviationsResponse(total=total, items=items)


@admin.post('/wer-benchmarks/runs/{run_id}/cancel', response_model=WerBenchmarkRunResponse)
async def admin_cancel_wer_benchmark(request: Request, run_id: str) -> WerBenchmarkRunResponse:
    service: WerBenchmarkService = request.app.state.wer_benchmark_service
    try:
        return await service.cancel_run(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='WER run not found') from exc


@admin.get('/wer-benchmarks/runs', response_model=list[WerBenchmarkRunResponse])
async def admin_list_wer_benchmarks(request: Request) -> list[WerBenchmarkRunResponse]:
    service: WerBenchmarkService = request.app.state.wer_benchmark_service
    return await service.list_runs()


@admin.get('/voices', response_model=list[VoiceProfileListItem])
async def admin_list_voices(request: Request) -> list[VoiceProfileListItem]:
    return _voice_items(request, include_details=True)


@admin.post('/voices', response_model=VoiceProfileCreateResponse)
async def create_voice_profile(
    request: Request,
    audio_sample: UploadFile = File(...),
    name: str = Form(...),
    consent: bool = Form(False),
    ref_text: str | None = Form(default=None),
) -> VoiceProfileCreateResponse:
    _require_voice_profiles(request)
    if not consent:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail='Consent is required to save an OmniVoice clone profile.')
    if not (ref_text or '').strip():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail='ref_text is required for OmniVoice clone profiles.')
    raw = await audio_sample.read()
    wav_bytes = await asyncio.to_thread(_transcode_to_wav, raw)
    store = request.app.state.store
    voice = VoiceProfileRecord(
        voice_id=new_id('voice'),
        name=name,
        source='custom',
        created_at=utcnow(),
        audio_bytes=wav_bytes,
        content_type='audio/wav',
        filename=(audio_sample.filename or 'sample') + '.normalized.wav',
        ref_text=ref_text,
        consent=consent,
    )
    store.voice_profiles[voice.voice_id] = voice
    store.prompt_cache.clear()
    store.save_voices(request.app.state.settings.data_dir)
    await request.app.state.events.publish('dashboard.snapshot', {'reason': 'voice.created'})
    return VoiceProfileCreateResponse(voice_id=voice.voice_id, name=voice.name, source=voice.source, created_at=voice.created_at)


def _transcode_to_wav(raw: bytes) -> bytes:
    import numpy as np
    import soundfile as sf

    buf = io.BytesIO(raw)
    try:
        audio, sr = sf.read(buf, dtype='float32', always_2d=False)
    except Exception:
        try:
            import librosa

            buf.seek(0)
            audio, sr = librosa.load(buf, sr=None, mono=True)
        except Exception as exc:
            raise RuntimeError(f'Could not decode the uploaded audio: {exc}') from exc

    if audio.ndim > 1:
        audio = np.mean(audio, axis=-1)

    target_sr = 24_000
    if sr != target_sr:
        try:
            import librosa

            audio = librosa.resample(audio.astype(np.float32), orig_sr=int(sr), target_sr=target_sr)
            sr = target_sr
        except Exception as exc:
            raise RuntimeError(f'Could not resample the uploaded audio: {exc}') from exc

    out = io.BytesIO()
    sf.write(out, audio.astype(np.float32), sr, format='WAV', subtype='PCM_16')
    return out.getvalue()


@admin.patch('/voices/{voice_id}', response_model=VoiceProfileListItem)
async def update_voice_profile(request: Request, voice_id: str, payload: VoiceProfilePatchRequest) -> VoiceProfileListItem:
    _require_voice_profiles(request)
    store = request.app.state.store
    voice = store.voice_profiles.get(voice_id)
    if voice is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Voice not found')
    # Seeds are per engine (see VoiceProfileRecord.seed_for_engine); no engine is the OmniVoice seed.
    engine = payload.engine if payload.engine is not None else 'omnivoice'
    if seed_engine_key(engine) is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f'Unknown engine: {engine}. Use one of {", ".join(SEED_ENGINES)}.',
        )
    if 'name' in payload.model_fields_set and payload.name is not None:
        name = payload.name.strip()
        if not name:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail='Name must not be empty.')
        voice.name = name
    if 'seed' in payload.model_fields_set:
        voice.set_seed_for_engine(engine, payload.seed)
    store.save_voices(request.app.state.settings.data_dir)
    await request.app.state.events.publish('dashboard.snapshot', {'reason': 'voice.updated'})
    return next(item for item in _voice_items(request, include_details=True) if item.voice_id == voice_id)


@admin.delete('/voices/{voice_id}')
async def delete_voice_profile(request: Request, voice_id: str) -> dict[str, bool]:
    _require_voice_profiles(request)
    store = request.app.state.store
    if voice_id not in store.voice_profiles:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Voice not found')
    data_dir = request.app.state.settings.data_dir
    try:
        store.delete_voice(voice_id, data_dir)
    except OSError as exc:
        logging.getLogger(__name__).error('deleting a voice failed: %s', g3_debug.describe(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail='The voice could not be deleted. Check the data folder on the server and try again.',
        ) from exc
    store.prompt_cache.clear()
    # Whichever engine runs now: the codes of a voice go with its profile.
    remove_voice(voice_cache_folder(data_dir), voice_id)
    await request.app.state.events.publish('dashboard.snapshot', {'reason': 'voice.deleted'})
    return {'ok': True}


@admin.get('/voices/{voice_id}/audio')
async def get_voice_profile_audio(request: Request, voice_id: str) -> Response:
    voice = request.app.state.store.voice_profiles.get(voice_id)
    if not voice:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Voice not found')
    if not voice.audio_bytes:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Voice sample not found')
    filename = voice.filename or f'{voice.voice_id}.wav'
    return Response(
        content=voice.audio_bytes,
        media_type=voice.content_type or 'audio/wav',
        headers={'Content-Disposition': f'inline; filename="{filename}"'},
    )


@admin.post('/voices/transcribe', response_model=TranscriptionResponse)
async def transcribe(request: Request, file: UploadFile = File(...)) -> TranscriptionResponse:
    data = await file.read()
    service: TranscriptionService = request.app.state.transcription_service
    return await service.transcribe(file.filename or 'audio.wav', file.content_type or 'audio/wav', data)


@router.get('/api/v1/voices', response_model=VoiceCatalogResponse)
async def list_public_voices(request: Request, _: str | None = Depends(authorize_api_key)) -> VoiceCatalogResponse:
    return VoiceCatalogResponse(voices=_voice_items(request))


@router.get('/v1/voices')
async def list_voices_alias(request: Request, _: str | None = Depends(authorize_api_key)) -> dict[str, Any]:
    entries = _openai_voice_entries(request, include_revision=True)
    return {'object': 'list', 'data': entries, 'voices': entries, 'capabilities': ['voice_revision']}


@router.get('/v1/audio/voices')
async def list_audio_voices(request: Request, _: str | None = Depends(authorize_api_key)) -> dict[str, Any]:
    # Open WebUI reads the 'voices' key from {base}/audio/voices.
    return {'voices': _openai_voice_entries(request)}


@router.get('/v1/audio/languages', response_model=list[str])
async def list_audio_languages() -> list[str]:
    return SUPPORTED_LANGUAGES


@router.get('/api/v1/languages', response_model=list[str])
async def list_languages_alias() -> list[str]:
    return SUPPORTED_LANGUAGES


@router.get('/api/v1/models', response_model=list[ModelInfo])
async def list_models(request: Request, _: str | None = Depends(authorize_api_key)) -> list[ModelInfo]:
    return _model_items(request)


@router.get('/v1/models')
async def list_openai_models(request: Request, _: str | None = Depends(authorize_api_key)) -> dict[str, Any]:
    # stream_formats: what a stream:true request may name as response_format; opus_bitrates: its kbit/s choices.
    return {
        'object': 'list',
        'data': _openai_model_entries(request),
        'stream_formats': await asyncio.to_thread(stream_formats),
        'opus_bitrates': list(OPUS_BITRATES_KBPS),
    }


@router.get('/v1/audio/models')
async def list_openai_audio_models(request: Request, _: str | None = Depends(authorize_api_key)) -> dict[str, Any]:
    # Open WebUI reads the 'models' key from {base}/audio/models.
    return {'models': _openai_model_entries(request)}


def _engine_languages(settings: Any, backend: str) -> list[str]:
    if backend == 'phonon':
        # One language per load (phonon_lang); the request's language is not read.
        code = settings.phonon_lang
        return [next((label for label in SUPPORTED_LANGUAGES if LANGUAGE_LABEL_TO_CODE.get(label.lower()) == code), code)]
    if backend in AUDIO8_VARIANTS:
        # No language parameter: the text alone decides (EngineSpec.option_notes says so).
        return ['Auto']
    if backend == 'ming':
        from ..ming.prompt import normalize_language_id

        # Ming has a name for these; any other language falls back to the text's language or German.
        return [
            label for label in SUPPORTED_LANGUAGES
            if label == 'Auto' or normalize_language_id(LANGUAGE_LABEL_TO_CODE[label.lower()])
        ]
    return list(SUPPORTED_LANGUAGES)


def _capabilities(request: Request) -> CapabilitiesResponse:
    """What a client gets from the admin's selection now. During a switch new requests wait for the target engine, so
    that is the one reported, as not loaded yet; this route itself never waits."""
    settings = request.app.state.settings
    switcher = _engine_switcher(request)
    pending = switcher.pending_backend if switcher is not None else None
    backend = pending or settings.runtime_backend
    spec = engine_spec(backend)
    model = engine_model(settings, backend, switcher.baseline if switcher is not None else None)
    synthesizer = getattr(request.app.state, 'synthesizer', None)
    sample_rate = _output_sample_rate(settings, synthesizer, pending)
    options = {name: name in spec.client_options for name in CapabilityOptions.model_fields}
    if backend == 'omnivoice' and (model.endswith('Base') or model.startswith('local/')):
        # Each request's task type decides, so the flag means "honored for clone requests": a clone's generate() takes
        # no instruct, also on a selected local/... that a Base request runs on. Built-in voices and the AutoVoice and
        # VoiceDesign aliases still read instructions.
        options['instructions'] = False
    return CapabilitiesResponse(
        engine=backend,
        engine_label=spec.label,
        model=model,
        loaded=not pending and engine_loaded(settings, synthesizer),
        sample_rate=sample_rate,
        voice_cloning=spec.voice_cloning,
        voice_profiles=spec.uses_voice_profiles,
        streaming='native' if spec.native_streaming else 'sentence',
        languages=_engine_languages(settings, backend),
        response_formats=[
            'wav',
            *(['mp3'] if mp3_export_available() else []),
            *(['opus'] if opus_export_available() else []),
            'pcm',
        ],
        stream_formats=stream_formats(),
        opus_bitrates=list(OPUS_BITRATES_KBPS),
        options=CapabilityOptions(**options),
        option_notes=dict(spec.option_notes),
        models=_capability_models(request, backend, model, pending),
    )


def _capability_models(request: Request, backend: str, model: str, pending: str | None) -> list[CapabilityModel]:
    """The loaded models, default first; during a switch only the target engine's model (not loaded yet)."""
    if pending:
        return [CapabilityModel(id=model, backend=backend, loaded=False, default=True)]
    settings = request.app.state.settings
    synthesizer = getattr(request.app.state, 'synthesizer', None)
    default = default_model_id(settings)
    # One engine serves every loaded model, so they share its language list.
    languages = _engine_languages(settings, backend)
    return [
        CapabilityModel(
            id=model_id,
            label=MODEL_DOWNLOAD_META.get(model_id, {}).get('label'),
            backend=backend,
            loaded=_synth_resident(synthesizer, model_id),
            default=model_id == default,
            languages=languages,
        )
        for model_id in loaded_model_ids(settings)
    ]


@router.get('/api/v1/capabilities', response_model=CapabilitiesResponse)
async def public_capabilities(request: Request, _: str | None = Depends(authorize_api_key)) -> CapabilitiesResponse:
    return _capabilities(request)


@router.get('/v1/capabilities', response_model=CapabilitiesResponse)
async def public_capabilities_alias(request: Request, _: str | None = Depends(authorize_api_key)) -> CapabilitiesResponse:
    return _capabilities(request)


@router.post('/api/v1/synthesize', response_model=SynthesisResultResponse)
async def synthesize(request: Request, payload: SpeechRequest, api_key_id: str | None = Depends(authorize_api_key)) -> SynthesisResultResponse:
    queue: QueueService = request.app.state.queue_service
    payload = _bind_voice_revision(request, payload)
    job = await _submit_or_429(queue, payload.model_copy(update={'stream': False}), owner_scope='public', api_key_id=api_key_id)
    finished = await _wait_for_result(request, queue, job)
    if finished.status == JobStatus.cancelled:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=finished.error_message or 'Synthesis cancelled')
    if finished.status != JobStatus.completed:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=finished.error_message or 'Synthesis failed')
    return SynthesisResultResponse(
        job_id=finished.job_id,
        status=finished.status,
        model=finished.model_used or finished.request.model,
        task_type=_effective_task_type(finished.request.model or finished.model_used, finished.request.task_type),
        voice=finished.request.voice,
        sample_rate=finished.sample_rate,
        metrics=finished.metrics,
        text_optimization=_text_optimization_info(finished),
    )


@router.post('/api/v1/text/optimize', response_model=TextOptimizeResponse)
async def optimize_text_preview(
    request: Request, payload: TextOptimizeRequest, api_key_id: str | None = Depends(authorize_api_key)
) -> TextOptimizeResponse:
    """Dry run of the deterministic text optimization: the spoken text and the sentences
    a synthesis request with text_optimization='deterministic' would render. table_speech
    (None = the admin default) speaks tables and code blocks; 'narrate' calls the vLLM."""
    return await _optimize_text_preview(request, payload)


@admin.post('/text/optimize', response_model=TextOptimizeResponse)
async def admin_optimize_text_preview(request: Request, payload: TextOptimizeRequest) -> TextOptimizeResponse:
    """Admin-session twin of /api/v1/text/optimize for the dashboard preview."""
    return await _optimize_text_preview(request, payload)


async def _optimize_text_preview(request: Request, payload: TextOptimizeRequest) -> TextOptimizeResponse:
    from ..prompt_batch import split_sentences
    from ..text_optimizer.omnivoice_tags import render_inline_tags
    from ..text_optimizer.modes import resolve_table_speech_mode
    from ..text_optimizer.service import optimize_request_text_async

    settings = request.app.state.settings
    text = (payload.input or '').strip()
    # Same checks and fallbacks as QueueService.submit, so the preview never shows a
    # result that synthesis would reject (400) or speak differently.
    if not text:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail='Missing input text')
    max_input = int(getattr(settings, 'max_input_chars', 0) or 0)
    if max_input > 0 and len(text) > max_input:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f'Input text is {len(text)} characters; the limit is {max_input}.',
        )
    # The admin default as a public synthesis request gets it.
    table_speech = resolve_table_speech_mode(payload.table_speech, None, _table_speech_default(settings), 'public')
    outcome = await optimize_request_text_async(
        text, payload.language, stage=payload.stage, table_speech=table_speech, settings=settings
    )
    # Inline tags as the active engine gets them (QueueService.submit does the same).
    outcome.text = render_inline_tags(outcome.text, settings.runtime_backend).strip()
    if not outcome.text:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail='Input text is empty after text optimization')
    sentences = split_sentences(
        outcome.text,
        enabled=settings.sentence_chunking,
        short_sentence_merge_max_chars=settings.short_sentence_merge_max_chars,
        following_sentence_merge_min_chars=settings.following_sentence_merge_min_chars,
        # The engine's own split length (Ming) when it has one, else the OmniVoice VRAM limit.
        max_chars=request.app.state.queue_service.max_chars_per_sentence(),
    )
    return TextOptimizeResponse(
        text=outcome.text,
        applied_rules=outcome.applied_rules,
        language=outcome.language,
        binding_origin=outcome.binding_origin,
        table_speech=outcome.table_speech,
        blocks=outcome.blocks,
        sentences=sentences,
    )


@router.get('/v1/jobs/{job_id}/audio')
async def public_job_audio(
    request: Request,
    job_id: str,
    format: str | None = None,
    opus_bitrate: int | None = None,
    _: str | None = Depends(authorize_api_key),
) -> Response:
    response = _completed_job_audio_response(request, job_id, format, opus_bitrate)
    response.headers.update(_text_optimization_headers(request.app.state.store.jobs.get(job_id)))
    return response


_ABANDONED_STREAM_CANCELS: set[asyncio.Task] = set()


def _cancel_abandoned_stream(queue: QueueService, job: Any) -> None:
    """Cancel the job of a request whose client went away before the end; a job that has ended stays as it is.

    With a stream a disconnect usually surfaces as the response task being cancelled (or the generator
    being closed), not through is_disconnected(), and an await in that finally block would be
    cancelled again, so the cancel runs as its own task."""
    if job.status in {JobStatus.completed, JobStatus.failed, JobStatus.cancelled}:
        return

    async def run() -> None:
        try:
            await queue.cancel(job.job_id)
        except Exception:
            pass

    task = asyncio.get_running_loop().create_task(run())
    _ABANDONED_STREAM_CANCELS.add(task)
    task.add_done_callback(_ABANDONED_STREAM_CANCELS.discard)


async def _wait_for_result(request: Request, queue: QueueService, job: Any) -> Any:
    """The finished job of a request without streaming. When its client goes away first, the job is cancelled.

    Only for the job this very request submitted. Jobs of POST /v1/jobs outlive their request and never come here."""

    async def client_gone() -> None:
        # The body has been read: what comes next is the disconnect. Awaited instead of polled, because
        # is_disconnected() stays False behind the http middleware of app.py.
        while (await request.receive())['type'] != 'http.disconnect':
            pass

    finished = asyncio.create_task(queue.wait_for_completion(job.job_id))
    gone = asyncio.create_task(client_gone())
    try:
        await asyncio.wait({finished, gone}, return_when=asyncio.FIRST_COMPLETED)
        if finished.done():
            return finished.result()
        gone.result()
        raise HTTPException(status_code=499, detail='Client closed the request')  # for the log, nobody reads it
    finally:
        finished.cancel()
        gone.cancel()
        _cancel_abandoned_stream(queue, job)


async def _open_opus_session(request: Request, payload: SpeechRequest) -> OpusStreamSession | None:
    """An encoder for a stream that asked for response_format "opus", else None (PCM as before). 400 without libopus,
    so the client can fall back to PCM."""
    if not wants_opus_stream(payload.response_format):
        return None
    if not await asyncio.to_thread(opus_stream_available):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail='Opus streaming is not available on this server (no libopus: neither PyAV nor an ffmpeg with '
            'libopus); request response_format "pcm".',
        )
    settings = request.app.state.settings
    switcher = _engine_switcher(request)
    sample_rate = _output_sample_rate(
        settings, getattr(request.app.state, 'synthesizer', None), switcher.pending_backend if switcher else None
    )
    return OpusStreamSession(sample_rate=sample_rate, bitrate_kbps=payload.opus_bitrate)


async def _submit_stream_job(queue: QueueService, payload: SpeechRequest, **kwargs: Any) -> Any:
    return await _submit_or_429(queue, payload.model_copy(update={'stream': True, 'response_format': 'pcm'}), **kwargs)


async def _open_encoder_or_log(session: OpusStreamSession) -> bool:
    try:
        await session.open()
        return True
    except Exception:
        logging.getLogger(__name__).warning('Opus stream: the encoder did not start', exc_info=True)
        return False


def _stop_stream_feeder(task: asyncio.Task) -> None:
    if not task.done():
        task.cancel()
    elif not task.cancelled() and task.exception() is not None:
        logging.getLogger(__name__).warning('Opus stream feeder failed: %s', g3_debug.describe(task.exception()))


async def _ogg_opus_body(request: Request, queue: QueueService, job: Any, session: OpusStreamSession) -> Any:
    """/v1/audio/speech with stream and opus: the job's PCM chunks through the encoder, whole Ogg pages out. A
    clean end carries the end-of-stream page; a failed or cancelled job ends the body without it."""

    async def feed() -> None:
        try:
            while True:
                chunk = await job.stream_chunks.get()
                if chunk is None:
                    if job.status == JobStatus.completed:
                        await session.finish()
                    else:
                        session.abort()
                    return
                await session.write(chunk, job.sample_rate)
        except asyncio.CancelledError:
            raise
        except Exception:
            session.abort()
            raise

    feeder: asyncio.Task | None = None
    try:
        # The encoder starts with the body: never one without a body that ends it.
        if not await _open_encoder_or_log(session):
            return
        feeder = asyncio.get_running_loop().create_task(feed())
        while True:
            if await request.is_disconnected():
                break
            try:
                kind, value = await asyncio.wait_for(session.output.get(), timeout=1.0)
            except asyncio.TimeoutError:
                continue
            if kind == 'end':
                break
            yield b''.join(value)
    finally:
        if feeder is not None:
            _stop_stream_feeder(feeder)
        session.close()
        job.detach_stream()
        # Client gone or encoder broken while the job still runs: stop rendering audio nobody gets.
        _cancel_abandoned_stream(queue, job)


async def _ndjson_opus_events(request: Request, queue: QueueService, job: Any, session: OpusStreamSession) -> Any:
    """/api/v1/synthesize/stream with opus: the same events, but the audio travels in 'ogg' events (whole Ogg pages,
    base64) and 'chunk' events lose pcm16_b64 (progress only). 'done' follows the last page."""

    async def feed() -> None:
        try:
            while True:
                event = await job.stream_events.get()
                if event is None:
                    if session.terminal_event is None:
                        session.terminal_event = {'type': 'error', 'message': 'Stream ended without a result'}
                        session.abort()
                    return
                kind = event.get('type')
                if kind == 'chunk':
                    pcm = base64.b64decode(event.pop('pcm16_b64', '') or '')
                    await session.write(pcm, event.get('sample_rate'))
                    session.output.put_nowait(('event', event))
                elif kind == 'start':
                    session.output.put_nowait(
                        ('event', {**event, 'response_format': 'opus', 'opus_bitrate': session.bitrate_kbps})
                    )
                elif kind == 'done':
                    session.terminal_event = event
                    if (event.get('result') or {}).get('status') == JobStatus.completed.value:
                        await session.finish()
                    else:
                        session.abort()
                elif kind == 'error':
                    session.terminal_event = event
                    session.abort()
                else:
                    session.output.put_nowait(('event', event))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            session.terminal_event = session.terminal_event or {'type': 'error', 'message': f'Opus stream failed: {exc}'}
            session.abort()
            raise

    feeder: asyncio.Task | None = None
    ended = False
    try:
        if not await _open_encoder_or_log(session):
            yield json.dumps({'type': 'error', 'message': 'Opus encoder failed to start'}) + '\n'
            return
        feeder = asyncio.get_running_loop().create_task(feed())
        while True:
            if await request.is_disconnected():
                break
            try:
                kind, value = await asyncio.wait_for(session.output.get(), timeout=1.0)
            except asyncio.TimeoutError:
                continue
            if kind == 'pages':
                yield json.dumps(
                    {
                        'type': 'ogg',
                        'job_id': job.job_id,
                        'pages': len(value),
                        'ogg_opus_b64': base64.b64encode(b''.join(value)).decode('ascii'),
                    }
                ) + '\n'
            elif kind == 'event':
                yield json.dumps(value) + '\n'
            else:
                terminal = session.terminal_event
                if value is not True and (terminal is None or terminal.get('type') == 'done'):
                    # The encoder broke: the audio is incomplete, so no 'done'.
                    terminal = {'type': 'error', 'message': 'Opus encoder stopped before the end of the audio'}
                if terminal is not None:
                    yield json.dumps(terminal) + '\n'
                ended = True
                break
    finally:
        if feeder is not None:
            _stop_stream_feeder(feeder)
        session.close()
        job.detach_stream()
        if not ended or job.status not in {JobStatus.completed, JobStatus.failed, JobStatus.cancelled}:
            _cancel_abandoned_stream(queue, job)


@router.post('/api/v1/synthesize/stream')
async def synthesize_stream(request: Request, payload: SpeechRequest, api_key_id: str | None = Depends(authorize_api_key)) -> StreamingResponse:
    queue: QueueService = request.app.state.queue_service
    payload = _bind_voice_revision(request, payload)
    session = await _open_opus_session(request, payload)
    if session is not None:
        job = await _submit_stream_job(
            queue, payload, owner_scope='public', api_key_id=api_key_id, stream_consumer=STREAM_EVENTS
        )
        return StreamingResponse(
            _ndjson_opus_events(request, queue, job, session),
            media_type='application/x-ndjson',
            headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'},
        )
    job = await _submit_or_429(
        queue,
        payload.model_copy(update={'stream': True, 'response_format': 'pcm'}),
        owner_scope='public',
        api_key_id=api_key_id,
        stream_consumer=STREAM_EVENTS,
    )

    async def iterator() -> Any:
        ended = False
        try:
            while True:
                if await request.is_disconnected():
                    break
                try:
                    event = await asyncio.wait_for(job.stream_events.get(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue
                if event is None:
                    ended = True
                    break
                yield json.dumps(event) + '\n'
        finally:
            # Client gone mid-stream: cancel so the worker stops rendering audio nobody
            # consumes. Either way stop buffering into the queue and drop what is left,
            # so the retained job holds no stream copies of its audio.
            job.detach_stream()
            if not ended:
                _cancel_abandoned_stream(queue, job)

    return StreamingResponse(iterator(), media_type='application/x-ndjson')


@router.post('/v1/audio/speech', response_model=None)
async def speech(request: Request, payload: OpenAISpeechRequest, api_key_id: str | None = Depends(authorize_api_key)) -> Response | StreamingResponse:
    queue: QueueService = request.app.state.queue_service
    payload = _coerce_openai_speech_request(request, payload)
    if payload.stream:
        session = await _open_opus_session(request, payload)
        if session is not None:
            job = await _submit_stream_job(
                queue, payload, owner_scope='public', api_key_id=api_key_id, stream_consumer=STREAM_CHUNKS
            )
            return StreamingResponse(
                _ogg_opus_body(request, queue, job, session),
                media_type=OGG_OPUS_CONTENT_TYPE,
                headers={
                    **_text_optimization_headers(job),
                    'Cache-Control': 'no-cache',
                    'X-Accel-Buffering': 'no',
                    'X-Opus-Bitrate': str(session.bitrate_kbps),
                },
            )
        job = await _submit_or_429(
            queue,
            payload.model_copy(update={'stream': True, 'response_format': 'pcm'}),
            owner_scope='public',
            api_key_id=api_key_id,
            stream_consumer=STREAM_CHUNKS,
        )

        async def stream_job() -> Any:
            ended = False
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        chunk = await asyncio.wait_for(job.stream_chunks.get(), timeout=1.0)
                    except asyncio.TimeoutError:
                        continue
                    if chunk is None:
                        ended = True
                        break
                    yield chunk
            finally:
                job.detach_stream()
                if not ended:
                    _cancel_abandoned_stream(queue, job)

        return StreamingResponse(stream_job(), media_type='audio/pcm', headers=_text_optimization_headers(job))

    job = await _submit_or_429(queue, payload.model_copy(update={'stream': False}), owner_scope='public', api_key_id=api_key_id)
    finished = await _wait_for_result(request, queue, job)
    if finished.status == JobStatus.cancelled:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=finished.error_message or 'Synthesis cancelled')
    if finished.status != JobStatus.completed or not finished.final_audio:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=finished.error_message or 'Synthesis failed')
    response = _audio_response(
        finished.final_audio,
        source_media_type=finished.content_type or 'audio/wav',
        requested_format=payload.response_format,
        filename_stem=finished.job_id,
        opus_bitrate=payload.opus_bitrate,
    )
    response.headers.update(_text_optimization_headers(finished))
    return response


@router.post('/v1/jobs', response_model=SpeechJobCreateResponse)
async def create_job(request: Request, payload: SpeechRequest, api_key_id: str | None = Depends(authorize_api_key)) -> SpeechJobCreateResponse:
    queue: QueueService = request.app.state.queue_service
    payload = _bind_voice_revision(request, payload)
    # The job runs after this response: GET /v1/load counts it for this sender until it ends.
    job = await _submit_or_429(
        queue, payload, owner_scope='public', api_key_id=api_key_id, load_client=client_id_for_request(request)
    )
    return SpeechJobCreateResponse(job_id=job.job_id, status=job.status, queue_position=job.queue_position, eta_ms=job.eta_ms)


# --- Finetune (admin-gated): data generation + human-eval (phase 1) ---------

def _finetune(request: Request) -> FinetuneService:
    return request.app.state.finetune_service


@finetune.get('/domains', response_model=DomainListResponse)
async def finetune_list_domains(request: Request) -> DomainListResponse:
    return DomainListResponse(domains=_finetune(request).list_domains())


@finetune.get('/domains/{domain_id}', response_model=DomainItem)
async def finetune_domain_detail(request: Request, domain_id: str) -> DomainItem:
    try:
        return _finetune(request).get_domain_detail(domain_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Domain not found') from exc


@finetune.post('/domains', response_model=DomainItem)
async def finetune_create_domain(request: Request, payload: DomainCreateRequest) -> DomainItem:
    try:
        return _finetune(request).create_domain(payload.name, payload.description)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@finetune.put('/domains/{domain_id}', response_model=DomainItem)
async def finetune_update_domain(request: Request, domain_id: str, payload: DomainUpdateRequest) -> DomainItem:
    try:
        return _finetune(request).update_domain(domain_id, payload.name, payload.description)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Domain not found') from exc


@finetune.delete('/domains/{domain_id}', response_model=OkResponse)
async def finetune_delete_domain(request: Request, domain_id: str) -> OkResponse:
    if not _finetune(request).delete_domain(domain_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Domain not found')
    return OkResponse(ok=True)


@finetune.post('/domains/generate', response_model=DomainGenerateResponse)
async def finetune_generate_domains(request: Request, payload: DomainGenerateRequest) -> DomainGenerateResponse:
    return await _finetune(request).generate_domains(payload)


@finetune.post('/domains/{domain_id}/sentences', response_model=SentenceGenerateResponse)
async def finetune_generate_sentences(request: Request, domain_id: str, payload: SentenceGenerateRequest) -> SentenceGenerateResponse:
    try:
        return await _finetune(request).generate_sentences(domain_id, payload)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Domain not found') from exc


def _datagen_voice_bindings(request: Request, payload: DatagenStartRequest) -> dict[str, VoiceBinding] | None:
    revisions = payload.expected_revision
    if revisions is None:
        return None
    voice_ids = set(payload.voice_ids)
    if isinstance(revisions, str) and len(voice_ids) == 1:
        revisions = {next(iter(voice_ids)): revisions}
    if payload.voice_mode == 'auto' or not voice_ids or not isinstance(revisions, dict) or revisions.keys() != voice_ids:
        raise VoiceRevisionMismatch
    bindings: dict[str, VoiceBinding] = {}
    for voice_id in payload.voice_ids:
        speech = SpeechRequest(voice=voice_id, expected_revision=revisions[voice_id])
        voice, profile = _resolve_speech_voice(request, speech)
        binding = speech._voice_binding
        if voice != voice_id or profile is None or binding is None:
            raise VoiceRevisionMismatch
        bindings[voice_id] = binding
    return bindings


@finetune.post('/generate', response_model=DatagenRunResponse)
async def finetune_start_generate(request: Request, payload: DatagenStartRequest) -> DatagenRunResponse:
    _require_finetune_engine(request)
    bindings = _datagen_voice_bindings(request, payload)
    try:
        return await _finetune(request).start_datagen(payload, voice_bindings=bindings)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@finetune.get('/generate/status', response_model=DatagenRunResponse)
async def finetune_generate_status(request: Request, run_id: str | None = None) -> DatagenRunResponse:
    run = _finetune(request).get_run(run_id)
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='No finetune run found')
    return run


@finetune.post('/generate/{run_id}/cancel', response_model=OkResponse)
async def finetune_cancel_generate(request: Request, run_id: str) -> OkResponse:
    if not _finetune(request).cancel_run(run_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Run not found')
    return OkResponse(ok=True, detail='Cancellation requested.')


@finetune.get('/generate/stream')
async def finetune_generate_stream(request: Request) -> StreamingResponse:
    events: EventHub = request.app.state.events
    service = _finetune(request)
    queue = await events.subscribe()

    async def iterator() -> Any:
        try:
            run = service.get_run()
            if run is not None:
                yield EventHub.encode_sse('finetune.progress', run.model_dump(mode='json'))
            while True:
                if await request.is_disconnected():
                    break
                interval_seconds = max(0.25, min(float(request.app.state.settings.frontend_poll_interval_ms) / 1000.0, 5.0))
                try:
                    await asyncio.wait_for(queue.get(), timeout=interval_seconds)
                except asyncio.TimeoutError:
                    pass
                run = service.get_run()
                if run is not None:
                    yield EventHub.encode_sse('finetune.progress', run.model_dump(mode='json'))
        finally:
            events.unsubscribe(queue)

    return StreamingResponse(iterator(), media_type='text/event-stream')


@finetune.get('/clips', response_model=ClipListResponse)
async def finetune_list_clips(request: Request, voice: str | None = None) -> ClipListResponse:
    return _finetune(request).list_clips(voice)


@finetune.get('/clips/{clip_id}/audio')
async def finetune_clip_audio(request: Request, clip_id: str, format: str | None = None) -> Response:
    service = _finetune(request)
    try:
        path = service.clip_wav_path(clip_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail='Invalid clip id') from exc
    if not path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Clip not found')
    return _audio_response(path.read_bytes(), source_media_type='audio/wav', requested_format=format, filename_stem=path.stem)


@finetune.delete('/clips/{clip_id}', response_model=ClipDeleteResponse)
async def finetune_delete_clip(request: Request, clip_id: str) -> ClipDeleteResponse:
    service = _finetune(request)
    try:
        removed = service.delete_clip(clip_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail='Invalid clip id') from exc
    if not removed:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Clip not found')
    return ClipDeleteResponse(ok=True, removed=removed)


@finetune.get('/dataset/summary', response_model=DatasetSummaryResponse)
async def finetune_dataset_summary(request: Request) -> DatasetSummaryResponse:
    return _finetune(request).dataset_summary()


# --- Finetune training (phase 2) -------------------------------------------

def _trainer(request: Request) -> FinetuneTrainer:
    return request.app.state.finetune_trainer


@finetune.post('/train', response_model=TrainRunResponse)
async def finetune_start_training(request: Request, payload: TrainStartRequest) -> TrainRunResponse:
    _require_finetune_engine(request)
    try:
        return await _trainer(request).start_training(payload)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@finetune.get('/train/status', response_model=TrainRunResponse)
async def finetune_train_status(request: Request, run_id: str | None = None) -> TrainRunResponse:
    run = _trainer(request).get_run(run_id)
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='No training run found')
    return run


@finetune.post('/train/{run_id}/cancel', response_model=OkResponse)
async def finetune_cancel_training(request: Request, run_id: str) -> OkResponse:
    if not _trainer(request).cancel_run(run_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Run not found')
    return OkResponse(ok=True, detail='Cancellation requested.')


@finetune.post('/train/{run_id}/promote', response_model=CheckpointItem)
async def finetune_promote_training(request: Request, run_id: str, payload: PromoteRequest) -> CheckpointItem:
    _require_finetune_engine(request)
    trainer = _trainer(request)
    try:
        item = trainer.promote_run(run_id, payload.name)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Run or checkpoint not found') from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    # The registry is the source of truth for custom models and reseeds supported_models on
    # startup; no runtime-settings write needed here (supported_models is not a persisted field).
    await request.app.state.events.publish('dashboard.snapshot', {'reason': 'finetune.promoted', 'model': item.model_id})
    return item


@finetune.get('/train/stream')
async def finetune_train_stream(request: Request) -> StreamingResponse:
    events: EventHub = request.app.state.events
    trainer = _trainer(request)
    queue = await events.subscribe()

    async def iterator() -> Any:
        try:
            run = trainer.get_run()
            if run is not None:
                yield EventHub.encode_sse('finetune.train', run.model_dump(mode='json'))
            while True:
                if await request.is_disconnected():
                    break
                interval_seconds = max(0.25, min(float(request.app.state.settings.frontend_poll_interval_ms) / 1000.0, 5.0))
                try:
                    await asyncio.wait_for(queue.get(), timeout=interval_seconds)
                except asyncio.TimeoutError:
                    pass
                run = trainer.get_run()
                if run is not None:
                    yield EventHub.encode_sse('finetune.train', run.model_dump(mode='json'))
        finally:
            events.unsubscribe(queue)

    return StreamingResponse(iterator(), media_type='text/event-stream')


@finetune.get('/checkpoints', response_model=CheckpointListResponse)
async def finetune_list_checkpoints(request: Request) -> CheckpointListResponse:
    return _trainer(request).list_checkpoints()


@finetune.delete('/checkpoints/{checkpoint_id}', response_model=OkResponse)
async def finetune_delete_checkpoint(request: Request, checkpoint_id: str) -> OkResponse:
    settings = request.app.state.settings
    switcher = _engine_switcher(request)
    # Every client id resolves to the selection (served_model): deleting it fails all of them once it is evicted. While
    # another engine runs, the selection is the one the switch back restores.
    selected = engine_model(settings, 'omnivoice', switcher.baseline if switcher is not None else None)
    entry = get_checkpoint(settings.data_dir, checkpoint_id)
    if entry is not None and entry.get('model_id') == selected:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f'{selected} is the selected model. Select another model before deleting it.',
        )
    # A loaded model is not deleted under its requests either (while another engine runs: the list it restores).
    spec = engine_spec(settings.runtime_backend)
    baseline = switcher.baseline if switcher is not None else None
    if baseline and spec is not None and not spec.native_model_ids:
        configured = [str(item.get('id')) for item in (baseline.get('loaded_models') or []) if isinstance(item, dict)]
    else:
        configured = loaded_model_ids(settings)
    if entry is not None and entry.get('model_id') in configured:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"{entry.get('model_id')} is a loaded model. Remove it from the loaded models before deleting it.",
        )
    if not _trainer(request).delete_checkpoint(checkpoint_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Checkpoint not found')
    save_runtime_settings(settings)
    await request.app.state.events.publish('dashboard.snapshot', {'reason': 'finetune.checkpoint_deleted'})
    return OkResponse(ok=True)


router.include_router(health)
router.include_router(admin)
router.include_router(finetune)
