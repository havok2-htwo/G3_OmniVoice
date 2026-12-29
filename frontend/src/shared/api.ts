import type { PortsRequest, PortsState } from "../PortsPanel";

export type TaskType = "CustomVoice" | "VoiceDesign" | "Base";
export type JobStatus = "queued" | "warming" | "running" | "streaming" | "cancelling" | "completed" | "failed" | "cancelled";

export interface VoiceItem {
  voice_id: string;
  name: string;
  source: string;
  created_at?: string | null;
  ref_text?: string | null;
  filename?: string | null;
  has_audio?: boolean;
  /** The OmniVoice seed (older field); engine_seeds holds every engine's best seed, OmniVoice included. */
  seed?: number | null;
  engine_seeds?: Partial<Record<SeedEngine, number>>;
}

/** The Audio8 checkpoints, one engine each. */
export type Audio8Engine = "audio8_realistic" | "audio8_preview" | "audio8_mini" | "audio8_onnx";

/** Engines a voice profile stores a best seed for (mock renders like OmniVoice). */
export type SeedEngine = "omnivoice" | "ming" | "phonon" | Audio8Engine;

/** Ming delivery controls on a speech request; OmniVoice and Phonon ignore them. */
export type MingEmotion = "happy" | "sad" | "angry" | "fearful" | "disgusted" | "surprised" | "neutral";
export type MingSpeakingRate = "slow" | "medium" | "fast";
export type MingLevel = "low" | "medium" | "high";
/** auto: speaker embedding only when a structured control is set, else full cloning. */
export type ReferenceMode = "auto" | "full" | "speaker";

export interface MingDeliveryFields {
  emotion?: MingEmotion;
  speaking_rate?: MingSpeakingRate;
  pitch?: MingLevel;
  volume?: MingLevel;
  reference_mode?: ReferenceMode;
}

export interface ModelInfo {
  model_id: string;
  loaded: boolean;
  active: boolean;
  task_types: TaskType[];
}

export interface JobMetrics {
  queue_wait_ms?: number | null;
  model_warm_ms?: number | null;
  ttfa_ms?: number | null;
  job_wall_ms?: number | null;
  audio_duration_ms?: number | null;
  realtime_x?: number | null;
  output_bytes?: number | null;
  batch_count?: number | null;
  max_batch_size_seen?: number | null;
  last_batch_size?: number | null;
  sentences_total?: number | null;
  sentences_rendered?: number | null;
}

export interface GenerationControls {
  seed?: number | null;
}

export interface JobRecord {
  job_id: string;
  status: JobStatus;
  model?: string | null;
  task_type?: TaskType | null;
  voice?: string | null;
  input_preview: string;
  queue_position: number;
  eta_ms: number;
  created_at: string;
  updated_at: string;
  metrics: JobMetrics;
  error_message?: string | null;
}

/** One entry of loaded_models: a model the server loads and serves, with its own settings (a missing key = global). */
export interface LoadedModelEntry {
  id: string;
  [override: string]: string | number | boolean;
}

/** A loaded_models entry as it is in memory now. */
export interface LoadedModelState {
  id: string;
  state: "unloaded" | "loading" | "ready" | "failed" | string;
  loaded: boolean;
  default: boolean;
  device?: string | null;
  torch_dtype?: string | null;
  attention_backend?: string | null;
  attention_backend_note?: string | null;
  /** Why torch_dtype differs from the setting (bf16 asked on a card without bf16: loaded in float16). */
  torch_dtype_note?: string | null;
  vram_mb?: number | null;
  load_ms?: number | null;
  error?: string | null;
}

export interface ServerSettings {
  model_directory: string;
  default_model: string;
  /** The models this server loads and serves, default first. Saved on its own (Models tab), not with the form. */
  loaded_models?: LoadedModelEntry[];
  /** The keys a loaded_models entry may set for its own model. */
  model_override_fields?: string[];
  model_states?: LoadedModelState[];
  default_voice: string;
  whisper_base_url?: string | null;
  whisper_path: string;
  vllm_base_url: string;
  vllm_model: string;
  wer_concurrency: number;
  wer_transcription_concurrency: number;
  retention_days: number;
  queue_limit: number;
  runtime_backend: string;
  allow_model_downloads: boolean;
  preferred_device: string;
  attention_implementation: string;
  enable_flashinfer?: boolean;
  /** Read-only: backend the resident model really runs (sdpa / flex_attention / flashinfer). */
  attention_backend?: string | null;
  attention_backend_note?: string | null;
  torch_dtype: string;
  compile_model: boolean;
  compile_cudagraphs: boolean;
  sdpa_prefer_cudnn?: boolean;
  packed_cfg?: boolean;
  cuda_graph_max_rows?: number;
  packed_length_bucket?: number;
  stream_first_preempt?: boolean;
  cudagraph_skip_dynamic_graphs: boolean;
  cuda_memory_trim_after_batch: boolean;
  cuda_memory_trim_idle_delay_s?: number;
  warmup_on_startup: boolean;
  sample_rate: number;
  /** Read-only: rate of the audio the active engine sends, or the target's during a switch. */
  output_sample_rate?: number;
  poll_interval_ms: number;
  theme: string;
  built_in_voices: string[];
  sentence_chunking: boolean;
  short_sentence_merge_max_chars: number;
  following_sentence_merge_min_chars: number;
  max_parallel_requests: number;
  max_batch_size: number;
  batch_wait_ms: number;
  vram_budget_mb: number;
  max_input_chars: number;
  max_batch_audio_seconds?: number;
  max_chars_per_chunk?: number;
  estimated_peak_vram_mb?: number;
  stream_chunk_ms: number;
  stream_prebuffer_ms: number;
  num_step?: number | null;
  guidance_scale?: number | null;
  duration?: number | null;
  t_shift?: number | null;
  denoise?: boolean | null;
  preprocess_prompt?: boolean | null;
  postprocess_output?: boolean | null;
  audio_chunk_duration?: number | null;
  audio_chunk_threshold?: number | null;
  position_temperature?: number | null;
  class_temperature?: number | null;
  text_optimization_default?: TextOptimizationMode;
  table_speech_default?: TableSpeechMode;
  /** Set when OMNIVOICE_TTS_RUNTIME_BACKEND pins the engine at startup. */
  runtime_backend_env?: string | null;
  /** Engine a running live switch is moving to. */
  runtime_backend_pending?: string | null;
  ming_model_id?: string;
  ming_model_dir?: string;
  ming_max_slots?: number;
  ming_cuda_graphs?: boolean;
  ming_output_sample_rate?: number;
  ming_first_chunk_latents?: number;
  ming_max_chunk_latents?: number;
  phonon_lang?: string;
  phonon_quant?: string;
  phonon_workers?: number;
  phonon_threads?: number;
  audio8_max_slots?: number;
  audio8_cuda_graphs?: boolean;
  audio8_output_sample_rate?: number;
  audio8_first_chunk_frames?: number;
  audio8_chunk_frames?: number;
  audio8_fragment_max_chars?: number;
  audio8_temperature?: number | null;
  audio8_top_p?: number | null;
  audio8_top_k?: number;
  audio8_onnx_workers?: number;
  audio8_onnx_threads?: number;
  audio8_onnx_first_chunk_frames?: number;
  audio8_onnx_chunk_frames?: number;
}

export type RuntimeBackend = "omnivoice" | "ming" | "phonon" | Audio8Engine | "mock";

export interface EngineInfo {
  id: RuntimeBackend;
  label: string;
  description: string;
  active: boolean;
  installed: boolean;
  model_present: boolean;
  available: boolean;
  /** The admin can fetch the weights from here (POST /api/admin/models/download with `engine`). */
  downloadable: boolean;
  /** The active engine really has its model in memory; always false for the others. */
  loaded: boolean;
  /** active | ready | downloadable | downloading | missing_package | missing_model */
  status: string;
  detail?: string | null;
  model_id?: string | null;
  model_dir?: string | null;
  uses_voice_profiles: boolean;
  native_streaming: boolean;
  test_only: boolean;
  /** Runs without a GPU. */
  cpu_only?: boolean;
  /** The checkpoint's licence; restricted when commercial use is limited. */
  license?: string | null;
  license_restricted?: boolean;
  /** Size of the download. */
  approx_size_gb?: number | null;
  /** PUT /api/admin/settings fields this engine reads. */
  settings_fields: string[];
}

export interface EngineSwitchStatus {
  /** idle | draining | unloading | loading | ready | failed */
  state: string;
  from_backend?: string | null;
  to_backend?: string | null;
  started_at?: string | null;
  finished_at?: string | null;
  message?: string | null;
  error?: string | null;
  drained_jobs: number;
  cancelled_jobs: number;
  requeued_jobs: number;
}

export interface EngineListResponse {
  active: RuntimeBackend;
  env_override?: string | null;
  engines: EngineInfo[];
  switch: EngineSwitchStatus;
  /** PUT /api/admin/settings fields of the whole service, whichever engine runs. */
  server_settings_fields: string[];
}

/** GET /api/v1/capabilities: what a request gets from the selected engine. */
export interface EngineCapabilities {
  engine: string;
  sample_rate: number;
  languages: string[];
  /** Request fields the engine really reads. For OmniVoice `instructions` means clone requests. */
  options: { seed: boolean; language: boolean; instructions: boolean };
  option_notes: Record<string, string>;
}

export interface DashboardSnapshot {
  overview: {
    active_model: string;
    queue_depth: number;
    active_requests: number;
    worker_state: string;
    ttfa_ms_avg?: number | null;
    queue_wait_ms_avg?: number | null;
    job_wall_ms_avg?: number | null;
    realtime_x_avg?: number | null;
    realtime_x_live?: number | null;
    ttfa_ms_live?: number | null;
    jobs_total: number;
    /** Jobs that ended with an error since the server started (older servers: missing). */
    jobs_failed_total?: number | null;
    audio_seconds_total: number;
    gpu_name: string;
    gpu_memory_used_mb: number;
    gpu_memory_total_mb: number;
    gpu_utilization_pct: number;
    gpu_temperature_c?: number | null;
    /** This service's memory on the card (MiB); null when unknown. */
    gpu_process_memory_mb?: number | null;
    /** nvidia-smi number of the card ("GPU <n>"). */
    gpu_index?: number | null;
  };
  settings: ServerSettings;
  models: ModelInfo[];
  /** What the admin can pick: `models` without the client-only aliases. */
  selectable_models: string[];
  voices: VoiceItem[];
  jobs: JobRecord[];
  current_batch?: {
    batch_id: string;
    model_id: string;
    task_type: TaskType;
    voice?: string | null;
    language?: string | null;
    size: number;
    started_at: string;
    request_ids: string[];
    sentence_indices: number[];
  } | null;
  recent_batches: Array<{
    batch_id: string;
    model_id: string;
    task_type: TaskType;
    voice?: string | null;
    language?: string | null;
    size: number;
    started_at: string;
    request_ids: string[];
    sentence_indices: number[];
  }>;
}

export interface StreamChunkEvent {
  type: "chunk";
  job_id: string;
  sentence_index: number;
  chunk_index: number;
  sample_rate: number;
  pcm16_b64: string;
  emitted_audio_ms: number;
  preview?: boolean;
  final_chunk_of_sentence?: boolean;
  progress_step?: number;
  native_stream?: boolean;
  batch_id?: string;
}

export interface StreamDoneEvent {
  type: "done";
  result: {
    job_id: string;
    status: JobStatus;
    sample_rate: number;
    metrics: JobMetrics;
  };
}

export type TextOptimizationMode = "off" | "deterministic";

/** Tables and code blocks with text optimization 'deterministic' (Genesis3 "Tabellen & Code vorlesen"). */
export type TableSpeechMode = "off" | "announce" | "narrate";

/** What table_speech did with one table or code block. */
export interface TextOptimizationBlock {
  kind: "table" | "code";
  action: "announce" | "narrate";
  reason?: string | null;
  rows?: number | null;
  cols?: number | null;
  lines?: number | null;
}

export interface TextOptimizationInfo {
  mode: TextOptimizationMode;
  language?: string | null;
  binding_origin?: string;
  applied_rules: string[];
  table_speech?: TableSpeechMode | null;
  blocks?: TextOptimizationBlock[] | null;
  spoken_text?: string | null;
}

export interface TextOptimizeResponse {
  text: string;
  applied_rules: string[];
  language?: string | null;
  binding_origin: string;
  table_speech?: TableSpeechMode;
  blocks?: TextOptimizationBlock[];
  sentences: string[];
}

export interface StreamStartEvent {
  type: "start";
  job_id: string;
  sentence_count: number;
  queue_position: number;
  text_optimization?: TextOptimizationInfo;
}

export interface StreamBatchEvent {
  type: "batch";
  job_id: string;
  batch_id: string;
  sentence_index: number;
  batch_size: number;
}

export interface StreamErrorEvent {
  type: "error";
  message: string;
}

export type SynthStreamEvent = StreamChunkEvent | StreamDoneEvent | StreamStartEvent | StreamBatchEvent | StreamErrorEvent;

export interface ModelOperationResponse {
  ok: boolean;
  model: string;
  warm_ms: number;
  message: string;
}

export interface ModelDownloadStatus {
  id: string;
  label: string;
  kind: string;
  status: "missing" | "partial" | "downloading" | "ready" | "error" | string;
  local_path?: string | null;
  cache_path?: string | null;
  error?: string | null;
  updated_at?: string | null;
  storage_root: string;
  approx_size_gb?: number | null;
  size_on_disk_gb?: number | null;
}

export interface ModelDownloadListResponse {
  models: ModelDownloadStatus[];
  ok?: boolean;
  job?: Record<string, unknown> | null;
  removed?: boolean | null;
  removed_path?: string | null;
}

export interface MemoryCleanupResponse {
  ok: boolean;
  message: string;
  memory_before_mb?: number | null;
  memory_after_mb?: number | null;
  memory_total_mb?: number | null;
  released_mb?: number | null;
}

export interface RuntimeDeviceInfo {
  id: string;
  label: string;
  kind: string;
  name: string;
  index?: number | null;
  memory_total_mb?: number | null;
  /** "major.minor" of a CUDA card; below 8.0 (e.g. 7.5, RTX 2070 SUPER) the card has no bf16. */
  compute_capability?: string | null;
  available: boolean;
  selected: boolean;
}

export interface RuntimeDeviceListResponse {
  preferred_device: string;
  devices: RuntimeDeviceInfo[];
}

export interface VllmModelsResponse {
  ok: boolean;
  base_url: string;
  models: string[];
  selected_model?: string | null;
  error?: string | null;
}

export interface BenchmarkRunResponse {
  run_id: string;
  name: string;
  status: string;
  created_at: string;
  completed_at?: string | null;
  mode: "iterations" | "traffic" | string;
  iterations: number;
  warmup_iterations: number;
  parallel_requests: number;
  duration_seconds: number;
  requests_per_minute: number;
  completion_timeout_seconds?: number;
  total_requests: number;
  exclusive: boolean;
  cases: Array<{
    label: string;
    iterations: number;
    success_count: number;
    failure_count: number;
    ttfa_ms_avg?: number | null;
    ttfa_ms_min?: number | null;
    ttfa_ms_p50?: number | null;
    ttfa_ms_p95?: number | null;
    ttfa_ms_p99?: number | null;
    ttfa_ms_max?: number | null;
    queue_wait_ms_avg?: number | null;
    queue_wait_ms_p95?: number | null;
    queue_wait_ms_p99?: number | null;
    job_wall_ms_avg?: number | null;
    job_wall_ms_min?: number | null;
    job_wall_ms_p50?: number | null;
    job_wall_ms_p95?: number | null;
    job_wall_ms_p99?: number | null;
    job_wall_ms_max?: number | null;
    realtime_x_avg?: number | null;
    audio_duration_ms_avg?: number | null;
  }>;
  results: Array<{
    iteration: number;
    warmup: boolean;
    label: string;
    success: boolean;
    metrics: JobMetrics;
    request_id?: string | null;
    scheduled_at_ms?: number | null;
    submitted_at_ms?: number | null;
    completed_at_ms?: number | null;
    sentence_count?: number | null;
    text_preview?: string | null;
    error_message?: string | null;
  }>;
  error_message?: string | null;
}

export interface WerBenchmarkDeviationsResponse {
  total: number;
  items: WerBenchmarkRunResponse["results"];
}

export interface WerBenchmarkRunResponse {
  run_id: string;
  name: string;
  status: string;
  created_at: string;
  completed_at?: string | null;
  count: number;
  concurrency: number;
  transcription_concurrency: number;
  seed_start?: number | null;
  seed_range: number;
  seed_values: Array<number | null>;
  vllm_base_url: string;
  vllm_model?: string | null;
  whisper_base_url: string;
  language: string;
  min_words: number;
  max_words: number;
  tolerance_letters_per_word: number;
  completion_timeout_seconds: number;
  sentence_cache_hit: boolean;
  sentence_cache_key?: string | null;
  fallback_sentence_count?: number;
  exclusive: boolean;
  voice?: string | null;
  /** Voice profile id the run renders with (its voice, else the default voice at its start); null without one. */
  resolved_voice?: string | null;
  /** Engine the run renders on (active at its start); a switch during the run stops it. */
  engine: string;
  summary: {
    total: number;
    completed: number;
    success_count: number;
    failure_count: number;
    wer_avg?: number | null;
    wer_p50?: number | null;
    wer_p95?: number | null;
    wer_max?: number | null;
    exact_count: number;
    exact_rate?: number | null;
  };
  seed_leaderboard: Array<{
    seed?: number | null;
    total: number;
    completed: number;
    success_count: number;
    failure_count: number;
    wer_avg?: number | null;
    wer_p50?: number | null;
    wer_p95?: number | null;
    wer_max?: number | null;
    exact_count: number;
    exact_rate?: number | null;
  }>;
  results_count?: number;
  results: Array<{
    index: number;
    seed?: number | null;
    success: boolean;
    source_text: string;
    transcript?: string | null;
    normalized_source?: string | null;
    normalized_transcript?: string | null;
    wer?: number | null;
    word_count?: number | null;
    word_errors?: number | null;
    substitutions?: number | null;
    insertions?: number | null;
    deletions?: number | null;
    job_id?: string | null;
    metrics: JobMetrics;
    synthesis_ms?: number | null;
    transcription_ms?: number | null;
    total_ms?: number | null;
    error_message?: string | null;
  }>;
  error_message?: string | null;
}

export class ApiError extends Error {
  status?: number;
  payload?: unknown;

  constructor(message: string, status?: number, payload?: unknown) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.payload = payload;
  }
}

// Admin auth is a same-origin httpOnly session cookie now. The adminKey argument is kept
// for signature compatibility with existing callers but no longer sets a header.
function buildHeaders(_adminKey?: string, headers: HeadersInit = {}) {
  return new Headers(headers);
}

/** The readable part of an error body: a plain detail, or FastAPI's validation list as "field: reason". */
function errorDetail(payload: unknown): string | null {
  const detail = (payload as { detail?: unknown } | null | undefined)?.detail;
  if (typeof detail === "string") return detail;
  if (!Array.isArray(detail)) return null;
  const lines = detail.flatMap((item: { loc?: unknown[]; msg?: unknown }) => {
    if (typeof item?.msg !== "string") return [];
    return [item.loc?.length ? `${String(item.loc[item.loc.length - 1])}: ${item.msg}` : item.msg];
  });
  return lines.length ? lines.join("; ") : null;
}

let unauthorizedHandler: (() => void) | null = null;

/** Called once per 401 from an admin route (expired session): the app clears its state and shows the login. */
export function setUnauthorizedHandler(handler: (() => void) | null) {
  unauthorizedHandler = handler;
}

function reportUnauthorized(url: string, status: number) {
  if (status !== 401 || !unauthorizedHandler) return;
  const path = url.split("?")[0];
  if (!path.startsWith("/api/admin/") || path.startsWith("/api/admin/auth/")) return;
  unauthorizedHandler();
}

export async function apiFetch<T>(url: string, options: Omit<RequestInit, "body"> & { adminKey?: string; responseType?: "json" | "blob" | "text"; body?: unknown } = {}): Promise<T> {
  const { adminKey, responseType = "json", headers = {}, body, ...rest } = options;
  const nextHeaders = buildHeaders(adminKey, headers);
  const requestInit: RequestInit = {
    ...rest,
    credentials: "include",
    headers: nextHeaders,
  };

  if (body instanceof FormData || typeof body === "string" || body === undefined) {
    requestInit.body = body;
  } else {
    nextHeaders.set("Content-Type", "application/json");
    requestInit.body = JSON.stringify(body);
  }

  const response = await fetch(url, requestInit);
  if (!response.ok) {
    const text = await response.text();
    let payload: unknown = undefined;
    let message = text || `Request failed with ${response.status}`;
    try {
      payload = text ? JSON.parse(text) : undefined;
      message = errorDetail(payload) ?? message;
    } catch {
      // keep raw text
    }
    reportUnauthorized(url, response.status);
    throw new ApiError(message, response.status, payload);
  }

  if (responseType === "blob") {
    return (await response.blob()) as T;
  }
  if (responseType === "text") {
    return (await response.text()) as T;
  }
  return (await response.json()) as T;
}

export async function streamNdjson(
  url: string,
  options: {
    adminKey?: string;
    body?: unknown;
    signal?: AbortSignal;
    onEvent: (event: SynthStreamEvent) => Promise<void> | void;
  },
) {
  const headers = buildHeaders(options.adminKey);
  headers.set("Content-Type", "application/json");

  const response = await fetch(url, {
    method: "POST",
    credentials: "include",
    headers,
    body: JSON.stringify(options.body ?? {}),
    signal: options.signal,
  });

  if (!response.ok) {
    const text = await response.text();
    let message = text || "Streaming request failed";
    try {
      message = errorDetail(text ? JSON.parse(text) : undefined) ?? message;
    } catch {
      // keep raw text
    }
    throw new ApiError(message, response.status);
  }
  if (!response.body) {
    throw new Error("Streaming response does not include a readable body.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) {
      break;
    }
    buffer += decoder.decode(value, { stream: true });
    let newlineIndex = buffer.indexOf("\n");
    while (newlineIndex >= 0) {
      const line = buffer.slice(0, newlineIndex).trim();
      buffer = buffer.slice(newlineIndex + 1);
      if (line) {
        await options.onEvent(JSON.parse(line) as SynthStreamEvent);
      }
      if (options.signal?.aborted) {
        await reader.cancel().catch(() => undefined);
        throw new DOMException("The stream was aborted.", "AbortError");
      }
      newlineIndex = buffer.indexOf("\n");
    }
  }

  const tail = buffer.trim();
  if (tail) {
    await options.onEvent(JSON.parse(tail) as SynthStreamEvent);
  }
}

export async function streamSse(
  url: string,
  options: {
    adminKey?: string;
    signal?: AbortSignal;
    onEvent: (event: string, payload: unknown) => Promise<void> | void;
  },
) {
  const headers = buildHeaders(options.adminKey);
  const response = await fetch(url, { credentials: "include", headers, signal: options.signal });
  if (!response.ok) {
    const text = await response.text();
    let message = text || "Live update request failed";
    try {
      message = errorDetail(text ? JSON.parse(text) : undefined) ?? message;
    } catch {
      // keep raw text
    }
    throw new ApiError(message, response.status);
  }
  if (!response.body) {
    throw new Error("SSE response does not include a readable body.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) {
      break;
    }
    buffer += decoder.decode(value, { stream: true });
    let separatorIndex = buffer.indexOf("\n\n");
    while (separatorIndex >= 0) {
      const block = buffer.slice(0, separatorIndex);
      buffer = buffer.slice(separatorIndex + 2);
      let eventName = "message";
      let data = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) {
          eventName = line.slice(6).trim();
        }
        if (line.startsWith("data:")) {
          data += line.slice(5).trim();
        }
      }
      if (data) {
        await options.onEvent(eventName, JSON.parse(data));
      }
      separatorIndex = buffer.indexOf("\n\n");
    }
  }
}

export function decodePcm16Base64(value: string) {
  const raw = atob(value);
  const bytes = new Uint8Array(raw.length);
  for (let index = 0; index < raw.length; index += 1) {
    bytes[index] = raw.charCodeAt(index);
  }
  const int16 = new Int16Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
  const float32 = new Float32Array(int16.length);
  for (let index = 0; index < int16.length; index += 1) {
    float32[index] = int16[index] / 32768;
  }
  return { bytes, int16, float32 };
}

export function createWavBlobFromInt16Chunks(chunks: Int16Array[], sampleRate: number) {
  const totalSamples = chunks.reduce((sum, chunk) => sum + chunk.length, 0);
  const buffer = new ArrayBuffer(44 + totalSamples * 2);
  const view = new DataView(buffer);
  const headerText = (offset: number, text: string) => {
    for (let index = 0; index < text.length; index += 1) {
      view.setUint8(offset + index, text.charCodeAt(index));
    }
  };
  headerText(0, "RIFF");
  view.setUint32(4, 36 + totalSamples * 2, true);
  headerText(8, "WAVE");
  headerText(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  headerText(36, "data");
  view.setUint32(40, totalSamples * 2, true);
  let offset = 44;
  for (const chunk of chunks) {
    for (let index = 0; index < chunk.length; index += 1) {
      view.setInt16(offset, chunk[index], true);
      offset += 2;
    }
  }
  return new Blob([buffer], { type: "audio/wav" });
}

const pad2 = (value: number) => String(value).padStart(2, "0");

/** "2026-11-23 21:04" in local time; "—" when missing. */
export function formatDate(value?: string | null) {
  if (!value) {
    return "—";
  }
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "—";
  return `${date.getFullYear()}-${pad2(date.getMonth() + 1)}-${pad2(date.getDate())} ${pad2(date.getHours())}:${pad2(date.getMinutes())}`;
}

const numberFormat = (decimals: number) => new Intl.NumberFormat("en-US", { minimumFractionDigits: decimals, maximumFractionDigits: decimals });

function missing(value?: number | null): value is null | undefined {
  return value === null || value === undefined || Number.isNaN(Number(value));
}

/** Latency: 1 decimal below 10 ms, integer ms up to 9,999 ms, then seconds with 1 decimal. */
export function formatMs(value?: number | null) {
  if (missing(value)) return "—";
  const ms = Number(value);
  if (Math.abs(ms) < 10) return `${numberFormat(1).format(ms)} ms`;
  if (Math.abs(ms) < 10000) return `${numberFormat(0).format(Math.round(ms))} ms`;
  return `${numberFormat(1).format(ms / 1000)} s`;
}

/** Durations: "12.4 s", "3 min 4 s", "1 h 12 min". */
export function formatSeconds(value?: number | null) {
  if (missing(value)) return "—";
  const seconds = Number(value);
  if (seconds < 60) return `${numberFormat(1).format(seconds)} s`;
  const whole = Math.round(seconds);
  if (whole < 3600) return `${Math.floor(whole / 60)} min ${whole % 60} s`;
  return `${Math.floor(whole / 3600)} h ${Math.floor((whole % 3600) / 60)} min`;
}

/** Realtime factor "12.3×" (two decimals below 10×). */
export function formatRealtime(value?: number | null) {
  if (missing(value)) return "—";
  const factor = Number(value);
  return `${numberFormat(factor >= 10 ? 1 : 2).format(factor)}×`;
}

/** en-US number with fixed decimals ("1,234.5"); "—" when missing. */
export function formatNumber(value?: number | null, decimals = 0) {
  if (missing(value)) return "—";
  return numberFormat(decimals).format(Number(value));
}

/** MiB -> "3.7 GB" (MiB / 1024, like nvidia-smi); "—" when missing. */
export function formatMibAsGb(value?: number | null) {
  if (missing(value)) return "—";
  return `${numberFormat(1).format(Number(value) / 1024)} GB`;
}

export const ADMIN_KEY_STORAGE = "g3-omnivoice-admin-key";

export function readStoredAdminKey() {
  try {
    return localStorage.getItem(ADMIN_KEY_STORAGE) || sessionStorage.getItem(ADMIN_KEY_STORAGE) || "";
  } catch {
    return "";
  }
}

export function writeStoredAdminKey(value: string) {
  try {
    localStorage.setItem(ADMIN_KEY_STORAGE, value);
    sessionStorage.setItem(ADMIN_KEY_STORAGE, value);
  } catch {
    // ignore storage errors
  }
}

export function clearStoredAdminKey() {
  try {
    localStorage.removeItem(ADMIN_KEY_STORAGE);
    sessionStorage.removeItem(ADMIN_KEY_STORAGE);
  } catch {
    // ignore storage errors
  }
}

// --- Auth (username/password session) + client API keys ---
export interface WhoAmI {
  username: string;
  must_change_password: boolean;
}

export interface ApiKeyUsage {
  total_seconds_processed: number;
  request_count: number;
  /** Only the day, "2026-12-28". */
  last_used_at: string | null;
}

export interface ApiKeyInfo {
  id: string;
  alias: string;
  /** Masked preview "omnivoice_tts_AbCd…wXyZ"; null for keys created before hints existed. */
  hint?: string | null;
  created_at: string | null;
  usage: ApiKeyUsage;
}

export interface CreatedApiKey {
  id: string;
  alias: string;
  hint?: string | null;
  created_at: string;
  token: string;
}

export async function authSetup() {
  return apiFetch<{ setup_pending: boolean }>("/api/admin/auth/setup", { method: "GET" });
}

export async function login(username: string, password: string) {
  return apiFetch<WhoAmI>("/api/admin/auth/login", { method: "POST", body: { username, password } });
}

export async function logout() {
  return apiFetch<{ ok: boolean }>("/api/admin/auth/logout", { method: "POST" });
}

export async function whoami() {
  return apiFetch<WhoAmI>("/api/admin/auth/whoami", { method: "GET" });
}

export async function changePassword(currentPassword: string, newPassword: string) {
  return apiFetch<{ ok: boolean; must_change_password: boolean }>("/api/admin/auth/change-password", {
    method: "POST",
    body: { current_password: currentPassword, new_password: newPassword },
  });
}

export async function listApiKeys() {
  return apiFetch<{ keys: ApiKeyInfo[] }>("/api/admin/api-keys", { method: "GET" });
}

export async function createApiKey(alias: string) {
  return apiFetch<CreatedApiKey>("/api/admin/api-keys", { method: "POST", body: { alias } });
}

export async function deleteApiKey(id: string) {
  return apiFetch<{ ok: boolean }>(`/api/admin/api-keys/${encodeURIComponent(id)}`, { method: "DELETE" });
}

/** The addresses and ports of g3_tls.py: PUT with a body, else GET. */
export const portsRequest: PortsRequest = (body, signal) =>
  apiFetch<PortsState>("/api/admin/ports", { method: body ? "PUT" : "GET", body, signal });
