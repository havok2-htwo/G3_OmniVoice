from __future__ import annotations

import math
import unicodedata
from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationInfo, WithJsonSchema, field_validator, model_validator

from ..reference_audio import WAV_DATA_URL_PREFIX, decode_reference_audio
from ..text_optimizer.modes import parse_table_speech_mode, parse_text_optimization_mode

if TYPE_CHECKING:
    from .state import VoiceBinding

TextOptimizationMode = Literal['off', 'deterministic']
# Tables and code blocks with text_optimization 'deterministic' (Genesis3 ttsTableSpeech).
TableSpeechMode = Literal['off', 'announce', 'narrate']
ReferenceAudio = Annotated[bytes, WithJsonSchema({'type': 'string', 'pattern': f'^{WAV_DATA_URL_PREFIX}'})]

# Upper bounds (seconds) for the per-request silence padding / fade that metadata may
# forward to omnivoice >= 0.2 (upstream default 0.1 s each).
METADATA_SECONDS_LIMITS: dict[str, float] = {'pad_duration': 2.0, 'fade_duration': 1.0}


def bounded_metadata_seconds(key: str, value: Any) -> float | None:
    """Parse metadata.pad_duration / fade_duration: None stays None, else a finite number
    in [0, limit]. Raises ValueError otherwise."""
    if value is None:
        return None
    limit = METADATA_SECONDS_LIMITS[key]
    if isinstance(value, bool):
        raise ValueError(f'metadata.{key} must be a number of seconds')
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        raise ValueError(f'metadata.{key} must be a number of seconds') from None
    if not math.isfinite(seconds) or seconds < 0 or seconds > limit:
        raise ValueError(f'metadata.{key} must be between 0 and {limit:g} seconds')
    return seconds


DeliveryEmotion = Literal['happy', 'sad', 'angry', 'fearful', 'disgusted', 'surprised', 'neutral']
DeliveryRate = Literal['slow', 'medium', 'fast']
DeliveryLevel = Literal['low', 'medium', 'high']
ReferenceMode = Literal['auto', 'full', 'speaker']

# Delivery controls (Ming only; other engines ignore them). Each field takes its English value or a German alias,
# case-insensitive; the request stores the English value.
DELIVERY_CONTROL_ALIASES: dict[str, dict[str, str]] = {
    'emotion': {
        'happy': 'happy', 'froehlich': 'happy', 'fröhlich': 'happy',
        'sad': 'sad', 'traurig': 'sad',
        'angry': 'angry', 'wuetend': 'angry', 'wütend': 'angry', 'veraergert': 'angry', 'verärgert': 'angry',
        'fearful': 'fearful', 'aengstlich': 'fearful', 'ängstlich': 'fearful',
        'disgusted': 'disgusted', 'angeekelt': 'disgusted',
        'surprised': 'surprised', 'ueberrascht': 'surprised', 'überrascht': 'surprised',
        'neutral': 'neutral',
    },
    'speaking_rate': {
        'slow': 'slow', 'langsam': 'slow',
        'medium': 'medium', 'normal': 'medium', 'mittel': 'medium',
        'fast': 'fast', 'schnell': 'fast',
    },
    'pitch': {
        'low': 'low', 'tief': 'low', 'niedrig': 'low',
        'medium': 'medium', 'mittel': 'medium', 'normal': 'medium',
        'high': 'high', 'hoch': 'high',
    },
    'volume': {
        'low': 'low', 'leise': 'low',
        'medium': 'medium', 'mittel': 'medium', 'normal': 'medium',
        'high': 'high', 'laut': 'high',
    },
    'reference_mode': {
        'auto': 'auto',
        'full': 'full', 'voll': 'full',
        'speaker': 'speaker', 'sprecher': 'speaker', 'nur sprecher': 'speaker',
    },
}
# The structured controls: one Ming caption (emotion and / or speed, pitch, volume).
STRUCTURED_DELIVERY_FIELDS = ('emotion', 'speaking_rate', 'pitch', 'volume')
DELIVERY_FIELDS = (*STRUCTURED_DELIVERY_FIELDS, 'reference_mode')


def parse_delivery_control(key: str, value: Any) -> str | None:
    """Normalize one delivery control: None / blank stay None, an alias maps to its English value.
    Raises ValueError for anything else."""
    if value is None:
        return None
    aliases = DELIVERY_CONTROL_ALIASES[key]
    if isinstance(value, str):
        # NFC first: a decomposed umlaut (u + U+0308, e.g. from macOS) is the same alias as the composed one.
        lowered = unicodedata.normalize('NFC', value).strip().casefold()
        if not lowered:
            return None
        if lowered in aliases:
            return aliases[lowered]
    allowed = ', '.join(dict.fromkeys(aliases.values()))
    raise ValueError(f'{key} must be one of {allowed} (or a German alias), got {value!r}')


def delivery_controls_conflict(request: Any) -> str | None:
    """Why a request's delivery controls cannot be combined (Ming), or None. Upstream never combines the free-form
    instruction with emotion or speed / pitch / volume: both are the same assistant caption."""
    if not (getattr(request, 'instructions', None) or '').strip():
        return None
    structured = [key for key in STRUCTURED_DELIVERY_FIELDS if getattr(request, key, None) is not None]
    if not structured:
        return None
    return (f"instructions (Ming free-form instruction) cannot be combined with {', '.join(structured)}; "
            'send either the free-form instruction or the structured controls.')


def _unset(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


class JobStatus(str, Enum):
    queued = 'queued'
    warming = 'warming'
    running = 'running'
    streaming = 'streaming'
    cancelling = 'cancelling'
    completed = 'completed'
    failed = 'failed'
    cancelled = 'cancelled'


class TaskType(str, Enum):
    custom_voice = 'CustomVoice'
    voice_design = 'VoiceDesign'
    base = 'Base'


class SpeechRequest(BaseModel):
    # Set after checking the voice catalog, and kept by model_copy.
    _voice_binding: VoiceBinding | None = PrivateAttr(default=None)

    input: str | None = None
    model: str | None = None
    voice: str | None = None
    expected_revision: str | None = None
    task_type: TaskType | None = None
    language: str | None = None
    instructions: str | None = None
    response_format: str = 'wav'
    speed: float = 1.0
    stream: bool = False
    ref_audio: ReferenceAudio | None = Field(default=None, exclude=True, repr=False)
    ref_text: str | None = None
    x_vector_only_mode: bool = False
    seed: int | None = Field(default=None, ge=0, le=2_147_483_647)
    # The client's fallback seed: used only when the request sends no `seed` and the voice has no seed of its own
    # for the active engine (Genesis3's "Standard-Seed"; owner 21.12.2026: the voice's seed comes first).
    default_seed: int | None = Field(default=None, ge=0, le=2_147_483_647)
    metadata: dict[str, Any] = Field(default_factory=dict)
    # Spoken-text optimization (dates, numbers, units, URLs, Markdown -> words) for de/en/uk.
    # None = admin default (text_optimization_default) for public requests, 'off' otherwise.
    # Also accepts true/false. 'llm' is reserved. ref_text / instructions are never touched.
    text_optimization: TextOptimizationMode | None = None
    # Tables and code blocks, only with text_optimization 'deterministic': 'off' (Markdown rules), 'announce'
    # (a short announcement per block) or 'narrate' (small tables narrated by the configured vLLM, else announced).
    # None = admin default (table_speech_default) for public requests, 'off' otherwise. Also metadata.table_speech.
    table_speech: TableSpeechMode | None = None
    # kbit/s of response_format "opus" (Ogg/Opus): 64, 96 or 128; None = 64. Other formats ignore it.
    opus_bitrate: Literal[64, 96, 128] | None = None
    # Ming delivery controls for cloned voices (English values or German aliases; other engines ignore them).
    # Also read from metadata.<field> when the top-level field is not sent. On Ming, 'instructions' is the
    # free-form instruction and cannot be combined with emotion / speaking_rate / pitch / volume.
    emotion: DeliveryEmotion | None = None
    speaking_rate: DeliveryRate | None = None
    pitch: DeliveryLevel | None = None
    volume: DeliveryLevel | None = None
    # full: reference latents + transcript + speaker embedding; speaker: speaker embedding only;
    # auto / None: ming_runtime.resolve_reference_mode decides.
    reference_mode: ReferenceMode | None = None

    @field_validator('ref_audio', mode='before')
    @classmethod
    def _validate_reference_audio(cls, value: Any, info: ValidationInfo) -> bytes | None:
        if value is None or value == '':
            return None
        if info.data.get('voice') is not None:
            raise ValueError('Use either voice or ref_audio. The two fields cannot be combined.')
        return decode_reference_audio(value)

    @model_validator(mode='before')
    @classmethod
    def _delivery_controls_from_metadata(cls, data: Any) -> Any:
        if not isinstance(data, dict) or not isinstance(data.get('metadata'), dict):
            return data
        metadata = data['metadata']
        # A metadata value counts only when the top-level field is missing (None or blank); the lifted values are
        # validated like the top-level fields, the ignored ones not at all.
        lifted = {key: metadata[key] for key in DELIVERY_FIELDS if _unset(data.get(key)) and key in metadata}
        return {**data, **lifted} if lifted else data

    @field_validator('emotion', 'speaking_rate', 'pitch', 'volume', 'reference_mode', mode='before')
    @classmethod
    def _validate_delivery_control(cls, value: Any, info: ValidationInfo) -> str | None:
        return parse_delivery_control(info.field_name, value)

    @field_validator('text_optimization', mode='before')
    @classmethod
    def _validate_text_optimization(cls, value: Any) -> str | None:
        return parse_text_optimization_mode(value)

    @field_validator('table_speech', mode='before')
    @classmethod
    def _validate_table_speech(cls, value: Any) -> str | None:
        return parse_table_speech_mode(value)

    @field_validator('metadata')
    @classmethod
    def _validate_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        # Same 422 as the top-level fields for the metadata forms OpenAI SDK clients use.
        if 'text_optimization' in value:
            parse_text_optimization_mode(value['text_optimization'])
        if 'table_speech' in value:
            parse_table_speech_mode(value['table_speech'])
        for key in METADATA_SECONDS_LIMITS:
            bounded_metadata_seconds(key, value.get(key))
        return value

    def delivery_controls(self) -> dict[str, str]:
        """The delivery controls this request sets (empty for most requests)."""
        return {key: getattr(self, key) for key in DELIVERY_FIELDS if getattr(self, key) is not None}


class TextOptimizationBlock(BaseModel):
    """What table_speech did with one table or code block."""

    kind: Literal['table', 'code']
    # 'announce': the block was announced; 'narrate': the model's narration is spoken.
    action: Literal['announce', 'narrate']
    # Why it was announced (code_block, unparseable_table, empty_table, announce_mode, size_threshold,
    # narration_limit, cut_at_token_limit, numeric_anchor_violation, empty_narration,
    # integrity_duplicated_sentence, error_<code>).
    reason: str | None = None
    rows: int | None = None
    cols: int | None = None
    lines: int | None = None


class TextOptimizationInfo(BaseModel):
    mode: TextOptimizationMode
    language: str | None = None
    binding_origin: str = 'none'
    applied_rules: list[str] = Field(default_factory=list)
    # Optional, so jobs recorded before table_speech existed still validate.
    table_speech: TableSpeechMode | None = None
    blocks: list[TextOptimizationBlock] | None = None
    spoken_text: str | None = None


class OpenAISpeechRequest(SpeechRequest):
    """Request schema for the OpenAI-compatible speech endpoint."""


class TextOptimizeRequest(BaseModel):
    input: str = Field(max_length=1_000_000)
    language: str | None = None
    stage: Literal['final', 'floor'] = 'final'
    # None = the admin default (table_speech_default), as for a public synthesis request.
    table_speech: TableSpeechMode | None = None

    @field_validator('table_speech', mode='before')
    @classmethod
    def _validate_table_speech(cls, value: Any) -> str | None:
        return parse_table_speech_mode(value)


class TextOptimizeResponse(BaseModel):
    text: str
    applied_rules: list[str] = Field(default_factory=list)
    language: str | None = None
    binding_origin: str = 'none'
    table_speech: TableSpeechMode = 'off'
    blocks: list[TextOptimizationBlock] = Field(default_factory=list)
    sentences: list[str] = Field(default_factory=list)


class JobMetrics(BaseModel):
    queue_wait_ms: int | None = None
    model_warm_ms: int | None = None
    ttfa_ms: int | None = None
    job_wall_ms: int | None = None
    audio_duration_ms: int | None = None
    realtime_x: float | None = None
    output_bytes: int | None = None
    batch_count: int | None = None
    max_batch_size_seen: int | None = None
    last_batch_size: int | None = None
    sentences_total: int | None = None
    sentences_rendered: int | None = None


class SpeechJobCreateResponse(BaseModel):
    job_id: str
    status: JobStatus
    queue_position: int
    eta_ms: int


class SynthesisResultResponse(BaseModel):
    job_id: str
    status: JobStatus
    model: str | None = None
    task_type: TaskType | None = None
    voice: str | None = None
    sample_rate: int
    metrics: JobMetrics = Field(default_factory=JobMetrics)
    audio_url: str | None = None
    error_message: str | None = None
    text_optimization: TextOptimizationInfo | None = None


class JobListItem(BaseModel):
    job_id: str
    status: JobStatus
    model: str | None = None
    task_type: TaskType | None = None
    voice: str | None = None
    input_preview: str
    queue_position: int
    eta_ms: int
    created_at: datetime
    updated_at: datetime
    metrics: JobMetrics = Field(default_factory=JobMetrics)
    error_message: str | None = None


class JobDetailResponse(JobListItem):
    started_at: datetime | None = None
    first_audio_at: datetime | None = None
    completed_at: datetime | None = None
    sentences_total: int | None = None
    batch_count: int | None = None
    text_optimization: TextOptimizationInfo | None = None


class VoiceProfileCreateResponse(BaseModel):
    voice_id: str
    name: str
    source: str
    created_at: datetime


class VoiceProfileListItem(BaseModel):
    voice_id: str
    name: str
    source: str
    created_at: datetime | None = None
    ref_text: str | None = None
    filename: str | None = None
    has_audio: bool = False
    # The OmniVoice seed (kept for older clients); engine_seeds holds every engine's seed, OmniVoice included.
    seed: int | None = None
    engine_seeds: dict[str, int] = Field(default_factory=dict)


class VoiceProfilePatchRequest(BaseModel):
    name: str | None = Field(default=None, max_length=200)
    # The seed a request for this voice uses when it sends none (the benchmarked best seed). null clears it.
    seed: int | None = Field(default=None, ge=0, le=2_147_483_647)
    # The engine the seed belongs to (omnivoice, ming, phonon, audio8_*); omitted means omnivoice.
    engine: str | None = Field(default=None, max_length=32)


class VoiceCatalogResponse(BaseModel):
    voices: list[VoiceProfileListItem] = Field(default_factory=list)


class ModelInfo(BaseModel):
    model_id: str
    # In memory right now (False while it loads, after an unload or a failed load).
    loaded: bool
    # The default model (kept as 'active' for older clients; 'default' says the same).
    active: bool
    task_types: list[TaskType]
    default: bool = False


class LoadedModelState(BaseModel):
    """One entry of loaded_models as it is in memory now."""

    id: str
    # unloaded | loading | ready | failed
    state: str = 'unloaded'
    loaded: bool = False
    default: bool = False
    device: str | None = None
    torch_dtype: str | None = None
    attention_backend: str | None = None
    attention_backend_note: str | None = None
    # Why torch_dtype differs from the setting (bf16 asked on a card without bf16, loaded in float16).
    torch_dtype_note: str | None = None
    # CUDA memory the weights took when the model loaded (torch's own count; None off CUDA or unknown).
    vram_mb: int | None = None
    load_ms: int | None = None
    error: str | None = None


class StatRolling(BaseModel):
    ttfa_ms_avg: float | None = None
    queue_wait_ms_avg: float | None = None
    job_wall_ms_avg: float | None = None
    realtime_x_avg: float | None = None


class StatGlobal(BaseModel):
    jobs_total: int
    audio_seconds_total: float
    realtime_x_avg: float | None = None


class StatsResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    active_model: str
    queue_depth: int
    worker_state: str
    rolling: StatRolling
    global_: StatGlobal = Field(alias='global')


class GpuStatsResponse(BaseModel):
    name: str
    memory_used_mb: int
    memory_total_mb: int
    utilization_percent: int
    temperature_c: int | None = None
    # This process's memory on the card (MiB, from the compute-process list); None when unknown.
    process_memory_mb: int | None = None
    # nvidia-smi number of the card (the UI shows "GPU <n>"); None when unknown.
    nvml_index: int | None = None


class RuntimeDeviceInfo(BaseModel):
    id: str
    label: str
    kind: str
    name: str
    index: int | None = None
    memory_total_mb: int | None = None
    # 'major.minor' of a CUDA card ('7.5' = Turing: no bf16), None for the CPU or when unknown.
    compute_capability: str | None = None
    available: bool = True
    selected: bool = False


class RuntimeDeviceListResponse(BaseModel):
    preferred_device: str
    devices: list[RuntimeDeviceInfo] = Field(default_factory=list)


class TranscriptionResponse(BaseModel):
    transcription: str
    voice_vector: list[float] | None = None


class ServerSettingsResponse(BaseModel):
    model_directory: str
    default_model: str
    # The models this server loads and serves, default first: [{'id', per-model overrides...}].
    loaded_models: list[dict[str, Any]] = Field(default_factory=list)
    # The keys a loaded_models entry may set for its own model (a missing key uses the global value).
    model_override_fields: list[str] = Field(default_factory=list)
    model_states: list[LoadedModelState] = Field(default_factory=list)
    default_voice: str
    whisper_base_url: str | None = None
    whisper_path: str
    vllm_base_url: str
    vllm_model: str = ''
    wer_concurrency: int
    wer_transcription_concurrency: int
    retention_days: int
    queue_limit: int
    runtime_backend: str
    allow_model_downloads: bool
    preferred_device: str
    attention_implementation: str
    enable_flashinfer: bool = False
    # Read-only: backend the resident model really runs (sdpa / flex_attention /
    # flashinfer) and why it differs from the settings, if it does.
    attention_backend: str | None = None
    attention_backend_note: str | None = None
    torch_dtype: str
    compile_model: bool
    compile_cudagraphs: bool
    sdpa_prefer_cudnn: bool = True
    packed_cfg: bool = True
    cuda_graph_max_rows: int = 2
    packed_length_bucket: int = 0
    stream_first_preempt: bool = True
    cudagraph_skip_dynamic_graphs: bool
    cuda_memory_trim_after_batch: bool
    cuda_memory_trim_idle_delay_s: float = 0.0
    warmup_on_startup: bool
    sample_rate: int
    poll_interval_ms: int
    theme: str
    built_in_voices: list[str] = Field(default_factory=list)
    sentence_chunking: bool
    short_sentence_merge_max_chars: int
    following_sentence_merge_min_chars: int
    max_parallel_requests: int
    max_batch_size: int
    batch_wait_ms: int
    vram_budget_mb: int = 0
    max_input_chars: int = 0
    # Derived from vram_budget_mb (read-only, ignored on update):
    max_batch_audio_seconds: float = 0.0
    max_chars_per_chunk: int = 0
    estimated_peak_vram_mb: int = 0
    stream_chunk_ms: int
    stream_prebuffer_ms: int
    num_step: int | None = None
    guidance_scale: float | None = None
    duration: float | None = None
    t_shift: float | None = None
    denoise: bool | None = None
    preprocess_prompt: bool | None = None
    postprocess_output: bool | None = None
    audio_chunk_duration: float | None = None
    audio_chunk_threshold: float | None = None
    position_temperature: float | None = None
    class_temperature: float | None = None
    text_optimization_default: TextOptimizationMode = 'off'
    table_speech_default: TableSpeechMode = 'off'
    # Set when OMNIVOICE_TTS_RUNTIME_BACKEND pins the engine at startup (a live switch still
    # works, but the next start uses the env value again).
    runtime_backend_env: str | None = None
    # The engine a running live switch is moving to (None when no switch runs).
    runtime_backend_pending: str | None = None
    # What streams and files of the active engine carry (the target's during a switch). sample_rate is OmniVoice's.
    output_sample_rate: int = 24000
    ming_model_id: str = 'inclusionAI/Ming-3.0-tts-0.5B'
    ming_model_dir: str = ''
    ming_max_slots: int = 16
    ming_cuda_graphs: bool = True
    ming_output_sample_rate: int = 24000
    ming_first_chunk_latents: int = 2
    ming_max_chunk_latents: int = 8
    phonon_lang: str = 'de'
    phonon_quant: str = 'q8'
    phonon_workers: int = 2
    phonon_threads: int = 0
    audio8_max_slots: int = 32
    audio8_cuda_graphs: bool = True
    audio8_output_sample_rate: int = 44100
    audio8_first_chunk_frames: int = 4
    audio8_chunk_frames: int = 12
    audio8_fragment_max_chars: int = 200
    audio8_temperature: float = 0.8
    audio8_top_p: float = 0.95
    audio8_top_k: int = 50
    audio8_onnx_workers: int = 2
    audio8_onnx_threads: int = 0
    audio8_onnx_first_chunk_frames: int = 6
    audio8_onnx_chunk_frames: int = 8


RuntimeBackendName = Literal[
    'omnivoice', 'phonon', 'ming', 'audio8_realistic', 'audio8_preview', 'audio8_mini', 'audio8_onnx', 'mock',
]


class ServerSettingsUpdateRequest(BaseModel):
    model_directory: str | None = None
    default_model: str | None = None
    # The full list of models to serve ({'id', overrides...} or bare ids). Saving it loads added models, unloads removed
    # ones and reloads the one whose overrides changed; the others keep serving.
    loaded_models: list[dict[str, Any] | str] | None = None
    default_voice: str | None = None
    whisper_base_url: str | None = None
    whisper_path: str | None = None
    vllm_base_url: str | None = None
    vllm_model: str | None = None
    wer_concurrency: int | None = Field(default=None, ge=1, le=64)
    wer_transcription_concurrency: int | None = Field(default=None, ge=1, le=64)
    retention_days: int | None = Field(default=None, ge=1, le=365)
    queue_limit: int | None = Field(default=None, ge=1, le=512)
    allow_model_downloads: bool | None = None
    preferred_device: str | None = None
    attention_implementation: str | None = None
    enable_flashinfer: bool | None = None
    torch_dtype: str | None = None
    compile_model: bool | None = None
    compile_cudagraphs: bool | None = None
    sdpa_prefer_cudnn: bool | None = None
    packed_cfg: bool | None = None
    cuda_graph_max_rows: int | None = Field(default=None, ge=0, le=64)
    packed_length_bucket: int | None = Field(default=None, ge=0, le=256)
    stream_first_preempt: bool | None = None
    cudagraph_skip_dynamic_graphs: bool | None = None
    cuda_memory_trim_after_batch: bool | None = None
    cuda_memory_trim_idle_delay_s: float | None = Field(default=None, ge=0.0, le=600.0)
    warmup_on_startup: bool | None = None
    poll_interval_ms: int | None = Field(default=None, ge=250, le=5000)
    theme: str | None = None
    sentence_chunking: bool | None = None
    short_sentence_merge_max_chars: int | None = Field(default=None, ge=0, le=512)
    following_sentence_merge_min_chars: int | None = Field(default=None, ge=0, le=1024)
    max_parallel_requests: int | None = Field(default=None, ge=1, le=128)
    max_batch_size: int | None = Field(default=None, ge=1, le=128)
    batch_wait_ms: int | None = Field(default=None, ge=0, le=1000)
    vram_budget_mb: int | None = Field(default=None, ge=0, le=80000)
    max_input_chars: int | None = Field(default=None, ge=0, le=1_000_000)
    stream_chunk_ms: int | None = Field(default=None, ge=20, le=1000)
    stream_prebuffer_ms: int | None = Field(default=None, ge=0, le=5000)
    num_step: int | None = Field(default=None, ge=1, le=256)
    guidance_scale: float | None = Field(default=None, ge=0.0, le=20.0)
    duration: float | None = Field(default=None, ge=0.1, le=120.0)
    t_shift: float | None = Field(default=None, ge=0.0, le=10.0)
    denoise: bool | None = None
    preprocess_prompt: bool | None = None
    postprocess_output: bool | None = None
    # Raised caps: set the threshold above your longest text to effectively disable
    # internal audio chunking (needed for audiobook prosody). Real ceiling is VRAM.
    audio_chunk_duration: float | None = Field(default=None, ge=0.1, le=3600.0)
    audio_chunk_threshold: float | None = Field(default=None, ge=0.1, le=3600.0)
    position_temperature: float | None = Field(default=None, ge=0.0, le=5.0)
    class_temperature: float | None = Field(default=None, ge=0.0, le=5.0)
    text_optimization_default: TextOptimizationMode | None = None
    table_speech_default: TableSpeechMode | None = None
    # A different engine than the active one starts a live switch (same as POST /api/admin/runtime/backend).
    runtime_backend: RuntimeBackendName | None = None
    ming_model_id: str | None = None
    ming_model_dir: str | None = None
    ming_max_slots: int | None = Field(default=None, ge=1, le=64)
    ming_cuda_graphs: bool | None = None
    ming_output_sample_rate: Literal[24000, 44100] | None = None
    ming_first_chunk_latents: int | None = Field(default=None, ge=1, le=8)
    ming_max_chunk_latents: int | None = Field(default=None, ge=1, le=32)
    phonon_lang: str | None = None
    phonon_quant: str | None = None
    phonon_workers: int | None = Field(default=None, ge=1, le=16)
    phonon_threads: int | None = Field(default=None, ge=0, le=64)
    audio8_max_slots: int | None = Field(default=None, ge=1, le=64)
    audio8_cuda_graphs: bool | None = None
    audio8_output_sample_rate: Literal[24000, 44100] | None = None
    audio8_first_chunk_frames: int | None = Field(default=None, ge=1, le=12)
    audio8_chunk_frames: int | None = Field(default=None, ge=1, le=32)
    audio8_fragment_max_chars: int | None = Field(default=None, ge=24, le=400)
    audio8_temperature: float | None = Field(default=None, gt=0, le=2)
    audio8_top_p: float | None = Field(default=None, gt=0, le=1)
    audio8_top_k: int | None = Field(default=None, ge=1, le=1024)
    audio8_onnx_workers: int | None = Field(default=None, ge=1, le=16)
    audio8_onnx_threads: int | None = Field(default=None, ge=0, le=64)
    audio8_onnx_first_chunk_frames: int | None = Field(default=None, ge=1, le=32)
    audio8_onnx_chunk_frames: int | None = Field(default=None, ge=1, le=64)

    @field_validator('runtime_backend', mode='before')
    @classmethod
    def _normalize_runtime_backend(cls, value: Any) -> Any:
        return value.strip().lower() if isinstance(value, str) else value


class EngineInfo(BaseModel):
    id: str
    label: str
    description: str = ''
    active: bool = False
    # installed: the Python packages import; model_present: the weights are on disk.
    installed: bool = False
    model_present: bool = False
    # available: a switch to this engine can start now (weights OmniVoice fetches itself at load count, a missing
    # Ming or Phonon model does not).
    available: bool = False
    # The admin can fetch the weights from here (POST /api/admin/models/download); Phonon is a manual download.
    downloadable: bool = False
    # The active engine really has its model in memory (from the synthesizer, always false for the others).
    loaded: bool = False
    status: str = 'missing'
    detail: str | None = None
    model_id: str | None = None
    model_dir: str | None = None
    uses_voice_profiles: bool = True
    native_streaming: bool = False
    # The mock tone generator: listed for tests and demos only.
    test_only: bool = False
    # Runs without a GPU: the GPU selection and VRAM tiers mean nothing for it.
    cpu_only: bool = False
    # The checkpoint's licence, None when not recorded here. restricted: commercial use is limited.
    license: str | None = None
    license_restricted: bool = False
    # Size of the download, None when not recorded here.
    approx_size_gb: float | None = None
    # PUT /api/admin/settings fields this engine reads (engines.ENGINE_SETTINGS_FIELDS).
    settings_fields: list[str] = Field(default_factory=list)


class EngineSwitchStatus(BaseModel):
    # idle | draining | unloading | loading | ready | failed
    state: str = 'idle'
    from_backend: str | None = None
    to_backend: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    message: str | None = None
    error: str | None = None
    drained_jobs: int = 0
    cancelled_jobs: int = 0
    requeued_jobs: int = 0


class EngineListResponse(BaseModel):
    active: str
    env_override: str | None = None
    engines: list[EngineInfo] = Field(default_factory=list)
    switch: EngineSwitchStatus = Field(default_factory=EngineSwitchStatus)
    # PUT /api/admin/settings fields of the whole service, whichever engine runs.
    server_settings_fields: list[str] = Field(default_factory=list)


class EngineSwitchRequest(BaseModel):
    backend: RuntimeBackendName
    # True: answer once the new engine serves (and its model is loaded). False: answer at once; poll
    # GET /api/admin/runtime/engines for the progress.
    wait: bool = False
    # In-flight jobs get this long to finish on the old engine; the rest are cancelled.
    drain_timeout_s: float = Field(default=120.0, ge=0.0, le=3600.0)

    @field_validator('backend', mode='before')
    @classmethod
    def _normalize_backend(cls, value: Any) -> Any:
        return value.strip().lower() if isinstance(value, str) else value


class CapabilityOptions(BaseModel):
    """Request fields the active engine really honors; the others are accepted and ignored. A note in
    CapabilitiesResponse.option_notes qualifies a field, e.g. one that is accepted but changes nothing."""

    speed: bool = False
    seed: bool = False
    language: bool = False
    instructions: bool = False
    emotion: bool = False
    speaking_rate: bool = False
    pitch: bool = False
    volume: bool = False
    reference_mode: bool = False


class CapabilityModel(BaseModel):
    id: str
    label: str | None = None
    backend: str | None = None
    loaded: bool = False
    default: bool = False
    languages: list[str] | None = None


class CapabilitiesResponse(BaseModel):
    engine: str
    engine_label: str
    # The default model (what a request without a model gets); every served model is in `models`.
    model: str
    loaded: bool
    sample_rate: int
    voice_cloning: bool
    voice_profiles: bool
    # 'native' sends audio as the engine produces it, 'sentence' renders a whole sentence and then slices it.
    streaming: Literal['native', 'sentence']
    languages: list[str]
    response_formats: list[str]
    # What a stream:true request may name as response_format ('opus' only with libopus; other formats stream as pcm)
    # and the kbit/s an opus stream or export may pick with opus_bitrate (64 when none).
    stream_formats: list[str] = Field(default_factory=lambda: ['pcm'])
    opus_bitrates: list[int] = Field(default_factory=list)
    options: CapabilityOptions
    # CapabilityOptions field -> what a client should know about it on this engine.
    option_notes: dict[str, str] = Field(default_factory=dict)
    # The models this server serves, default first (only these may be named in a request).
    models: list[CapabilityModel] = Field(default_factory=list)


class SettingsPresetItem(BaseModel):
    name: str
    values: dict[str, Any] = Field(default_factory=dict)
    # Derived for the list, never stored: the engine this preset tunes (presets.preset_engine).
    engine: str = 'omnivoice'
    created_at: str | None = None
    # Built-in GPU tiers are read-only (saving or deleting under their name is a 400).
    built_in: bool = False
    description: str = ''
    # Card size a two-card tier targets; preferred_device is picked by matching it.
    target_vram_gb: int | None = None
    # Set when no detected card matches target_vram_gb (preferred_device left out).
    note: str | None = None


class SettingsPresetListResponse(BaseModel):
    presets: list[SettingsPresetItem] = Field(default_factory=list)


class SettingsPresetSaveRequest(BaseModel):
    values: dict[str, Any] = Field(default_factory=dict)


class ModelOperationRequest(BaseModel):
    model: str | None = None
    task_type: TaskType | None = None
    voice: str | None = None
    instructions: str | None = None
    language: str | None = None


class ModelOperationResponse(BaseModel):
    ok: bool
    model: str
    warm_ms: int
    message: str


class ModelDownloadRequest(BaseModel):
    model_id: str | None = None
    model: str | None = None
    storage_path: str | None = None
    # Fetch the weights of this engine instead of the active one's, so they are there before it is selected.
    engine: str | None = None


class ModelDownloadStatus(BaseModel):
    id: str
    label: str
    kind: str
    status: str
    local_path: str | None = None
    cache_path: str | None = None
    error: str | None = None
    updated_at: str | None = None
    storage_root: str
    approx_size_gb: float | None = None
    size_on_disk_gb: float | None = None


class ModelDownloadListResponse(BaseModel):
    models: list[ModelDownloadStatus] = Field(default_factory=list)


class ModelDownloadActionResponse(ModelDownloadListResponse):
    ok: bool = True
    job: dict[str, Any] | None = None
    removed: bool | None = None
    removed_path: str | None = None


class VllmModelsResponse(BaseModel):
    ok: bool = True
    base_url: str
    models: list[str] = Field(default_factory=list)
    selected_model: str | None = None
    error: str | None = None


class MemoryCleanupResponse(BaseModel):
    ok: bool
    message: str
    memory_before_mb: int | None = None
    memory_after_mb: int | None = None
    memory_total_mb: int | None = None
    released_mb: int | None = None


class BenchmarkCaseRequest(BaseModel):
    label: str
    request: SpeechRequest = Field(default_factory=SpeechRequest)


class BenchmarkRunCreateRequest(BaseModel):
    name: str = 'OmniVoice benchmark'
    text: str = 'Hallo! Das ist ein kurzer OmniVoice Benchmark.'
    mode: str = Field(default='traffic', pattern='^(iterations|traffic)$')
    iterations: int = Field(default=3, ge=1, le=50)
    warmup_iterations: int = Field(default=1, ge=0, le=20)
    parallel_requests: int = Field(default=1, ge=1, le=64)
    duration_seconds: int = Field(default=60, ge=1, le=3600)
    requests_per_minute: float = Field(default=30.0, ge=0.1, le=6000.0)
    min_sentences_per_request: int = Field(default=1, ge=1, le=100)
    max_sentences_per_request: int = Field(default=5, ge=1, le=100)
    completion_timeout_seconds: int = Field(default=180, ge=1, le=3600)
    random_seed: int | None = Field(default=None, ge=0, le=2_147_483_647)
    exclusive: bool = True
    cases: list[BenchmarkCaseRequest] = Field(default_factory=list)


class BenchmarkIterationResult(BaseModel):
    iteration: int
    warmup: bool
    label: str
    success: bool
    metrics: JobMetrics = Field(default_factory=JobMetrics)
    request_id: str | None = None
    scheduled_at_ms: int | None = None
    submitted_at_ms: int | None = None
    completed_at_ms: int | None = None
    sentence_count: int | None = None
    text_preview: str | None = None
    error_message: str | None = None


class BenchmarkCaseSummary(BaseModel):
    label: str
    iterations: int
    success_count: int = 0
    failure_count: int = 0
    ttfa_ms_avg: float | None = None
    ttfa_ms_min: float | None = None
    ttfa_ms_p50: float | None = None
    ttfa_ms_p95: float | None = None
    ttfa_ms_p99: float | None = None
    ttfa_ms_max: float | None = None
    queue_wait_ms_avg: float | None = None
    queue_wait_ms_p95: float | None = None
    queue_wait_ms_p99: float | None = None
    job_wall_ms_avg: float | None = None
    job_wall_ms_min: float | None = None
    job_wall_ms_p50: float | None = None
    job_wall_ms_p95: float | None = None
    job_wall_ms_p99: float | None = None
    job_wall_ms_max: float | None = None
    realtime_x_avg: float | None = None
    audio_duration_ms_avg: float | None = None


class BenchmarkRunResponse(BaseModel):
    run_id: str
    name: str
    status: str
    created_at: datetime
    completed_at: datetime | None = None
    mode: str = 'traffic'
    iterations: int
    warmup_iterations: int
    parallel_requests: int
    duration_seconds: int = 60
    requests_per_minute: float = 30.0
    completion_timeout_seconds: int = 180
    total_requests: int = 0
    exclusive: bool
    cases: list[BenchmarkCaseSummary] = Field(default_factory=list)
    results: list[BenchmarkIterationResult] = Field(default_factory=list)
    error_message: str | None = None


class WerBenchmarkCreateRequest(BaseModel):
    name: str = 'G3_OmniVoice WER benchmark'
    count: int = Field(default=100, ge=1, le=1000)
    concurrency: int = Field(default=4, ge=1, le=64)
    transcription_concurrency: int = Field(default=16, ge=1, le=64)
    vllm_base_url: str = 'http://192.168.20.126:8000'
    vllm_model: str | None = None
    whisper_base_url: str = 'http://127.0.0.1:7861'
    whisper_path: str | None = None
    language: str = 'Deutsch'
    prompt: str | None = None
    exclude_sentences: list[str] = Field(default_factory=list, max_length=10_000)
    min_words: int = Field(default=5, ge=1, le=80)
    max_words: int = Field(default=16, ge=1, le=120)
    tolerance_letters_per_word: int = Field(default=2, ge=0, le=8)
    completion_timeout_seconds: int = Field(default=180, ge=1, le=3600)
    random_seed: int | None = Field(default=None, ge=0, le=2_147_483_647)
    seed_range: int = Field(default=0, ge=0, le=1024)
    seed_values: list[Annotated[int, Field(ge=0, le=2_147_483_647)]] | None = Field(default=None, max_length=1025)
    exclusive: bool = True
    request: SpeechRequest = Field(default_factory=SpeechRequest)


class WerBenchmarkItemResult(BaseModel):
    index: int
    seed: int | None = None
    success: bool
    source_text: str
    transcript: str | None = None
    normalized_source: str | None = None
    normalized_transcript: str | None = None
    wer: float | None = None
    word_count: int | None = None
    word_errors: int | None = None
    substitutions: int | None = None
    insertions: int | None = None
    deletions: int | None = None
    job_id: str | None = None
    metrics: JobMetrics = Field(default_factory=JobMetrics)
    synthesis_ms: int | None = None
    transcription_ms: int | None = None
    total_ms: int | None = None
    error_message: str | None = None


class WerBenchmarkSummary(BaseModel):
    total: int
    completed: int
    success_count: int
    failure_count: int
    wer_avg: float | None = None
    wer_p50: float | None = None
    wer_p95: float | None = None
    wer_max: float | None = None
    exact_count: int = 0
    exact_rate: float | None = None


class WerBenchmarkSeedSummary(WerBenchmarkSummary):
    seed: int | None = None


class WerBenchmarkDeviationsResponse(BaseModel):
    total: int
    items: list[WerBenchmarkItemResult] = Field(default_factory=list)


class WerBenchmarkRunResponse(BaseModel):
    run_id: str
    name: str
    status: str
    created_at: datetime
    completed_at: datetime | None = None
    count: int
    concurrency: int
    transcription_concurrency: int
    seed_start: int | None = None
    seed_range: int = 0
    seed_values: list[int | None] = Field(default_factory=list)
    vllm_base_url: str
    vllm_model: str | None = None
    whisper_base_url: str
    language: str
    min_words: int
    max_words: int
    tolerance_letters_per_word: int
    completion_timeout_seconds: int
    sentence_cache_hit: bool = False
    sentence_cache_key: str | None = None
    # Sentences the template pool filled in because the LLM did not deliver enough unique ones.
    fallback_sentence_count: int = 0
    exclusive: bool
    voice: str | None = None
    # The voice profile id the run renders with (voice, else the default voice at the start); None without one.
    resolved_voice: str | None = None
    # The engine the run renders on (the active one at its start); a switch during the run stops it.
    engine: str = 'omnivoice'
    summary: WerBenchmarkSummary
    seed_leaderboard: list[WerBenchmarkSeedSummary] = Field(default_factory=list)
    # The run list leaves the per-sample results out (a 16 x 1000 run is 16 000 items); fetch deviations separately.
    results: list[WerBenchmarkItemResult] = Field(default_factory=list)
    results_count: int = 0
    error_message: str | None = None


class DashboardOverview(BaseModel):
    active_model: str
    queue_depth: int
    active_requests: int
    worker_state: str
    ttfa_ms_avg: float | None = None
    queue_wait_ms_avg: float | None = None
    # Audio seconds delivered per wall second over the last 30 s (0 when idle); sampled like the GPU line.
    realtime_x_live: float = 0.0
    # Mean time to first audio over the jobs that finished in the last 30 s (0 when none did).
    ttfa_ms_live: float = 0.0
    job_wall_ms_avg: float | None = None
    realtime_x_avg: float | None = None
    jobs_total: int
    # Jobs that ended with an error since the server started.
    jobs_failed_total: int = 0
    audio_seconds_total: float
    gpu_name: str
    gpu_memory_used_mb: int
    gpu_memory_total_mb: int
    gpu_utilization_pct: int
    gpu_temperature_c: int | None = None
    gpu_process_memory_mb: int | None = None
    gpu_index: int | None = None


class BatchSnapshot(BaseModel):
    batch_id: str
    model_id: str
    task_type: TaskType
    voice: str | None = None
    language: str | None = None
    size: int
    started_at: datetime
    request_ids: list[str] = Field(default_factory=list)
    sentence_indices: list[int] = Field(default_factory=list)


class DashboardSnapshot(BaseModel):
    overview: DashboardOverview
    settings: ServerSettingsResponse
    models: list[ModelInfo] = Field(default_factory=list)
    # What the admin can pick: models without the client-only aliases.
    selectable_models: list[str] = Field(default_factory=list)
    voices: list[VoiceProfileListItem] = Field(default_factory=list)
    jobs: list[JobListItem] = Field(default_factory=list)
    current_batch: BatchSnapshot | None = None
    recent_batches: list[BatchSnapshot] = Field(default_factory=list)
