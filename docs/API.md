# G3_OmniVoice API

Base URL for the local server:

```text
http://127.0.0.1:8091
```

Interactive FastAPI docs are available at:

```text
http://127.0.0.1:8091/docs
http://127.0.0.1:8091/openapi.json
```

Public synthesis routes are intentionally open for local demo and performance
testing until at least one client API key exists. After that, public synthesis
callers send:

```http
X-API-Key: <client-api-key>
```

Admin routes use username/password login and an httpOnly session cookie:

```http
POST /api/admin/auth/login
```

The default first-run login is `admin` / `admin`, and changing that password is
required before protected admin actions are available.

## Models

All public model aliases route to the same OmniVoice checkpoint, but they select
different request behavior:

| Model | Task type | Use case |
| --- | --- | --- |
| `k2-fsa/OmniVoice-AutoVoice` | `CustomVoice` | plain automatic voice generation |
| `k2-fsa/OmniVoice-VoiceDesign` | `VoiceDesign` | voice design from `instructions` |
| `k2-fsa/OmniVoice-Base` | `Base` | voice cloning with a saved voice profile or `ref_audio` plus `ref_text` |

The aliases stay valid for clients and stay listed on the public model routes; only the admin hides
AutoVoice and VoiceDesign and selects Base or a promoted `local/...` checkpoint. A client request never
changes the admin's selection. Its id sets the task type for that request only (an explicit `task_type`
wins), and every id that does not start with `local/` runs on the selected checkpoint.

## Speech Request

Most synthesis endpoints accept this JSON body:

```json
{
  "input": "Hallo, das ist ein Test.",
  "model": "k2-fsa/OmniVoice-AutoVoice",
  "voice": null,
  "task_type": "CustomVoice",
  "language": "Auto",
  "instructions": null,
  "response_format": "wav",
  "speed": 1.0,
  "stream": false,
  "ref_audio": null,
  "ref_text": null,
  "seed": 1234,
  "metadata": {
    "num_step": 8,
    "guidance_scale": 1.0,
    "duration": null,
    "t_shift": null,
    "denoise": true,
    "preprocess_prompt": true,
    "postprocess_output": true,
    "audio_chunk_duration": null,
    "audio_chunk_threshold": null,
    "position_temperature": null,
    "class_temperature": null
  }
}
```

Useful notes:

- `input` is required.
- `model` defaults to the active runtime model.
- `task_type` is inferred from `model` when omitted.
- `voice` is a saved custom voice id for `Base` clone requests.
- `seed` and `default_seed` are optional integers from `0` to `2147483647`; values outside this range return `422`.
  The server tries `seed`, the voice's seed for the active engine, then `default_seed`. With all three absent,
  OmniVoice samples without a fixed seed, Phonon uses its own default, and Ming and all four Audio8 variants use
  seed `0`. Mock resolves the OmniVoice profile seed and generates the same test tone regardless of seed.
  Older servers ignore `default_seed`.
- A fixed seed does not guarantee the same audio on OmniVoice: requests are rendered in shared batches, and all
  sentences of a batch with one common seed draw from one random stream. If requests with the same seed run at the same
  time, the audio also depends on what else was in the batch and in which order. For repeatable audio send such requests
  one after another.
- `instructions` is used by `VoiceDesign`; unsupported instruction words are rejected by OmniVoice.
  On Ming it is the free-form delivery instruction (see "Ming delivery controls").
- For a one-request clone, send a WAV as `data:audio/wav;base64,` followed by its base64 bytes and put its
  transcript in `ref_text`. The limit is 1 MB (1,000,000 decoded bytes) and 10 seconds, at an
  ordinary sample rate from 8 to 96 kHz. Invalid WAV, excess size or duration, an odd sample rate, paths, remote URLs and any non-null `voice` sent with `ref_audio` return `422`.
  Use a saved voice ID in `voice` to reuse a profile.
- `response_format` accepts `wav`, `mp3` and `opus` for non-streaming audio responses. `opus` is Ogg/Opus
  (`audio/ogg`, file ending `.opus`), as OpenAI delivers it; it needs an ffmpeg with `libopus`.
  `opus_bitrate` picks its rate in kbit/s: `64` (default), `96` or `128`; other values give `422`.
  Unknown formats still return WAV.
- Streaming uses PCM chunks for low-latency playback; completed stream jobs can be downloaded as MP3 or Opus.
- `metadata` overrides runtime generation settings for that request.
  Besides the settings keys, three omnivoice >= 0.2 options are accepted here and only
  forwarded when set: `pad_duration` and `fade_duration` (seconds of silence padding and
  fade per side, default 0.1 each, as before; `0` gives gapless joins) and
  `normalize_text: true` (upstream text normalisation of the target text).
  `pad_duration` must be a finite number from 0 to 2 and `fade_duration` from 0 to 1;
  anything else (including `Infinity` or a non-numeric string) is rejected with `422`.
  The server forwards `normalize_text` only when the request language is one OmniVoice
  recognises (a code such as `de` / `en`, an English name such as `German`, or a UI
  label such as `Deutsch`). `Auto`, no language and tags OmniVoice does not know
  (`de-DE`, `en-US`) would make upstream guess Chinese/English, so the flag is ignored
  for them. For `en`/`zh` it also needs WeTextProcessing, which has no Windows wheels.
  Other languages use num2words (installed with the server) for bare integers only, so
  German decimals, dates and units stay unchanged. Whenever a requirement is missing the
  flag is ignored instead of failing the request.
  When `text_optimization` rewrote a German, English or Ukrainian text (at least one
  rule applied), `normalize_text` is skipped, because the text is in spoken form at that
  point.
- `text_optimization`: `"deterministic"` (or `true`) rewrites the text into its spoken
  form for German/English/Ukrainian before sentence splitting: dates, times, numbers,
  currency, units, phone numbers, URLs (domain only), Markdown, emoji, abbreviations,
  acronyms. `"off"` (or `false`) keeps today's behaviour. Omitted means the admin default
  `text_optimization_default` (default `off`) for public requests and always `off`
  for benchmark, WER and finetune jobs. `"llm"` is reserved (`422`, also as
  `metadata.text_optimization`). `Auto` / no language binds Ukrainian from the text's
  writing and de/en from the text's notation or its German/English function words;
  text in other languages (also with `24.09.2026`-style dates) and explicit other
  languages are left unchanged.
  `input`, `ref_text`, `instructions` and inline tags like `[laughter]` are never
  rewritten. OpenAI SDKs pass it via `extra_body` or `metadata.text_optimization`.
  Details: `API_DOCUMENTATION.md`, section "Text optimization".
- `table_speech` (Genesis3 "Tabellen & Code vorlesen"), only with `text_optimization`
  `deterministic`: `"off"` keeps today's reading (table rows as lists, closed code fences
  skipped), `"announce"` replaces each Markdown table and code block with a short
  announcement in the text's language (`Es folgt eine Tabelle mit zwei Zeilen und den
  Spalten Name und Punkte. Die Details stehen im Chat.`), `"narrate"` has the configured
  vLLM narrate tables of up to 8 rows and 4 columns and announces everything else and
  every narration that fails its checks (invented numbers, cut at the token limit, error,
  20 s timeout; at most four narrated tables per request, four model calls at once per
  server). A text bound to no language keeps its prose; its blocks are announced in
  English and narrations get no language rules. Omitted means the admin default `table_speech_default` (default `off`)
  for public requests; invalid values give `422`; also read from `metadata.table_speech`.
  Details: `API_DOCUMENTATION.md`, section "Tables and code".

### Ming delivery controls

Optional fields for cloned voices on the Ming engine (default `null`). OmniVoice and
Phonon accept and ignore them.

| Field | Values (German aliases) |
| --- | --- |
| `emotion` | `happy` (`fröhlich`), `sad` (`traurig`), `angry` (`wütend`, `verärgert`), `fearful` (`ängstlich`), `disgusted` (`angeekelt`), `surprised` (`überrascht`), `neutral` |
| `speaking_rate` | `slow` (`langsam`), `medium` (`normal`), `fast` (`schnell`) |
| `pitch` | `low` (`tief`), `medium` (`mittel`), `high` (`hoch`) |
| `volume` | `low` (`leise`), `medium` (`mittel`), `high` (`laut`) |
| `reference_mode` | `auto` (default), `full` (`voll`), `speaker` (`sprecher`) |

- Values are case-insensitive; the ASCII forms (`froehlich`, `wuetend`, ...) work too.
  Unknown values are `422`. `metadata.<field>` is read only when the top-level field is missing.
- Emotion and speed / pitch / volume form one structured caption. When one of speed,
  pitch or volume is set, the missing ones are sent as `medium`.
- `instructions` is Ming's free-form caption. Together with a structured control it is `422`.
  A queued job moved to Ming by an engine switch keeps the structured controls and drops it.
- `reference_mode`: `full` clones from the reference latents, transcript and speaker
  embedding; `speaker` from the speaker embedding only. `auto` uses `speaker` when a
  structured control is set, else `full`.
- Inline tags (`[Laughter]`, `[Sigh]`, `[Breathing]`, `[Cough]`, `[Uhm]`, ... and
  OmniVoice's `[laughter]`, `[question-yi]`, ...) match in any case. They are spelled
  for the active engine; a tag it does not know is removed, never read aloud.

```json
{
  "input": "Das hätte ich nicht erwartet! [Laughter] Wirklich nicht.",
  "voice": "SonjaV2",
  "language": "Deutsch",
  "emotion": "überrascht",
  "speaking_rate": "fast"
}
```

## Public Routes

### Health

```http
GET /health
GET /api/health
```

Response:

```json
{ "ok": true }
```

### HTTPS access

```http
GET /v1/tls
```

No API key needed. Off (default): `{ "schema": 1, "enabled": false }`, plus `error` when it is switched on but not
usable. On: also `port` (`18091`), `cert_sha256`, `ca_sha256`, `not_after`, `names`, `ca_pem`, `created`. Rules for clients
are in `API_DOCUMENTATION.md`, setup in the README ("HTTPS access").

### Voices

```http
GET /api/v1/voices
GET /v1/voices
GET /v1/audio/voices
```

`/api/v1/voices` returns an object:

```json
{
  "voices": [
    {
      "voice_id": "voice_abc123",
      "name": "Demo Voice",
      "source": "custom",
      "created_at": "2026-05-21T00:00:00Z",
      "ref_text": null,
      "filename": null,
      "has_audio": false
    }
  ]
}
```

The `/v1/...` aliases return OpenAI/Open-WebUI-compatible objects:

```http
GET /v1/voices        -> { "object": "list", "data": [...], "voices": [...] }
GET /v1/audio/voices  -> { "voices": [ { "id": "...", "object": "voice", "name": "...", "source": "..." } ] }
```

### Models

```http
GET /api/v1/models
```

Response:

```json
[
  {
    "model_id": "k2-fsa/OmniVoice-Base",
    "loaded": true,
    "active": true,
    "default": true,
    "task_types": ["Base"]
  }
]
```

OpenAI/Open-WebUI-compatible aliases:

```http
GET /v1/models        -> { "object": "list", "data": [ { "id": "...", "object": "model", ... } ] }
GET /v1/audio/models  -> { "models": [ { "id": "...", "object": "model", ... } ] }
```

### Capabilities

```http
GET /api/v1/capabilities
GET /v1/capabilities
```

No API key, like the other GET routes. What the admin's selection offers right now:

```json
{
  "engine": "ming",
  "engine_label": "Ming-3.0-tts 0.5B",
  "model": "inclusionAI/Ming-3.0-tts-0.5B-Base",
  "loaded": true,
  "sample_rate": 24000,
  "voice_cloning": true,
  "voice_profiles": true,
  "streaming": "native",
  "languages": ["Auto", "Deutsch", "English", "Français", "Español", "中文", "日本語", "한국어"],
  "response_formats": ["wav", "mp3", "opus", "pcm"],
  "options": {
    "speed": false, "seed": true, "language": true, "instructions": true, "emotion": true,
    "speaking_rate": true, "pitch": true, "volume": true, "reference_mode": true
  }
}
```

| Field | Meaning |
| --- | --- |
| `engine`, `engine_label` | the active engine (id and name) |
| `model` | the admin's selection, also when a request named another id |
| `loaded` | the selection is in memory now, read from the engine (`false` until the first load and during a switch) |
| `sample_rate` | output rate in Hz: 24000, or 44100 on the Audio8 engines by default and on Ming with `ming_output_sample_rate=44100` |
| `voice_cloning`, `voice_profiles` | the engine clones a reference voice; saved voice profiles work (`false` on Phonon: a profile voice is a `404` on `/v1/audio/speech`) |
| `streaming` | `native` sends audio as the engine produces it, `sentence` renders a whole sentence and then slices it |
| `languages` | labels the engine has a language for; Phonon lists its one `phonon_lang` |
| `response_formats` | `pcm` is the stream format, a non-streaming `pcm` request gets WAV; `mp3` is left out without ffmpeg, `opus` without an ffmpeg that has the `libopus` encoder |
| `options` | request fields the engine reads; the others are accepted and ignored |

| Option | `omnivoice` | `ming` | `phonon` | `audio8_*` |
| --- | --- | --- | --- | --- |
| `speed` | yes | no (see `speaking_rate`) | no | no |
| `seed` | yes | yes | yes | yes |
| `language` | yes | yes | no | accepted, no effect (see `option_notes`) |
| `instructions` | no with Base or a `local/...` selected | yes | no | no |
| `emotion`, `speaking_rate`, `pitch`, `volume`, `reference_mode` | no | yes | no | no |

`option_notes` (`{field: text}`, empty on most engines) explains an option that needs it. On the Audio8 engines
`options.language` is `true` because the field is accepted, but the model has no language parameter and the text alone
decides: `languages` is `["Auto"]`, and `option_notes.language` says so.

On OmniVoice each request's task type decides, so `instructions` here means "honored for clone requests": a clone does
not read it, also not on a selected `local/...` checkpoint. Built-in voices and requests naming the AutoVoice or
VoiceDesign alias still read `instructions`, whatever the flag says. A saved alias that is still the selection reports `true`.

During a live switch the route answers at once and reports the engine new requests will go to, with `loaded: false`.

### Synthesize Metadata

```http
POST /api/v1/synthesize
Content-Type: application/json
```

This submits a non-streaming job and waits for completion. It returns metadata,
not audio bytes. A client that disconnects before the answer cancels the job, here and
on `POST /v1/audio/speech`.

```json
{
  "input": "Hallo Welt.",
  "model": "k2-fsa/OmniVoice-AutoVoice",
  "response_format": "wav"
}
```

Response:

```json
{
  "job_id": "job_1770000000_0000",
  "status": "completed",
  "model": "k2-fsa/OmniVoice-AutoVoice",
  "task_type": "CustomVoice",
  "voice": null,
  "sample_rate": 24000,
  "metrics": {
    "queue_wait_ms": 1,
    "model_warm_ms": 0,
    "ttfa_ms": 420,
    "job_wall_ms": 900,
    "audio_duration_ms": 2200,
    "realtime_x": 2.44,
    "output_bytes": 105644,
    "batch_count": 1,
    "max_batch_size_seen": 1,
    "last_batch_size": 1,
    "sentences_total": 1,
    "sentences_rendered": 1
  },
  "audio_url": null,
  "error_message": null,
  "text_optimization": null
}
```

`text_optimization` is `{mode, language, binding_origin, applied_rules, table_speech, blocks, spoken_text}`
when the request ran with text optimization (`blocks`: one `{kind, action, reason, rows, cols, lines}` per table
or code block when `table_speech` was not `off`).

### Synthesize Event Stream

```http
POST /api/v1/synthesize/stream
Content-Type: application/json
```

Returns newline-delimited JSON with media type `application/x-ndjson`.

Request:

```json
{
  "input": "Erster Satz. Zweiter Satz.",
  "model": "k2-fsa/OmniVoice-AutoVoice",
  "stream": true
}
```

Event types:

```json
{ "type": "start", "job_id": "job_...", "sentence_count": 2, "queue_position": 0 }
{ "type": "batch", "job_id": "job_...", "batch_id": "batch_...", "batch_size": 1, "sentence_index": 0 }
{ "type": "chunk", "job_id": "job_...", "pcm16_b64": "...", "sample_rate": 24000, "duration_ms": 120, "sentence_index": 0 }
{ "type": "done", "job_id": "job_...", "metrics": { "ttfa_ms": 420, "realtime_x": 2.5 } }
{ "type": "error", "message": "..." }
```

With text optimization the `start` event also carries `text_optimization`
(including `spoken_text`).

### OpenAI-Compatible Audio

```http
POST /v1/audio/speech
Content-Type: application/json
```

Non-streaming requests return audio bytes. Use `response_format="wav"` for
`audio/wav`, `response_format="mp3"` for `audio/mpeg` or `response_format="opus"` for
`audio/ogg` (Ogg/Opus, 64 kbit/s unless `opus_bitrate` says otherwise).

OpenAI clients (e.g. Open WebUI with API base `http://<host>:8091/v1`) work out
of the box: alias models (`tts-1`, `tts-1-hd`, `gpt-4o-mini-tts`, ...) fall back
to the active model, voices resolve case-insensitively by built-in/profile id or
name (standard OpenAI voices like `alloy` map to the default voice), and a
resolved custom voice profile automatically routes to the
`k2-fsa/OmniVoice-Base` voice-clone alias.

```powershell
Invoke-WebRequest `
  -Uri http://127.0.0.1:8091/v1/audio/speech `
  -Method POST `
  -ContentType 'application/json' `
  -Body '{"input":"Hallo Welt.","model":"k2-fsa/OmniVoice-AutoVoice","response_format":"wav"}' `
  -OutFile out.wav
```

When `stream=true`, the endpoint returns raw `audio/pcm` chunks: mono, signed 16-bit
little-endian PCM at 24 kHz. The Audio8 engines stream 44.1 kHz by default; the stream has no
header, so read `sample_rate` from `GET /api/v1/capabilities`, or set
`audio8_output_sample_rate=24000`.

When text optimization ran, the response has a header like
`X-Text-Optimization: deterministic; language=de; rules=date_de_dmy,time_de_hhmm`
(with `; table_speech=announce` or `narrate` appended when tables and code were spoken that way).

### Text Optimization Preview

```http
POST /api/v1/text/optimize
Content-Type: application/json
```

```json
{ "input": "Am 24.09.2026 um 14:30 Uhr kostet es 29,90 €.", "language": "Deutsch", "table_speech": "announce" }
```

Returns the spoken text, the Genesis3 rule names that fired, the bound language and
its origin, `table_speech` and `blocks`, and the sentences a synthesis request would render
(`table_speech` omitted = the admin default; `narrate` calls the vLLM). Same API-key gate as
synthesis; `POST /api/admin/text/optimize` is the admin-session twin.

### Async Jobs

```http
POST /v1/jobs
Content-Type: application/json
```

Submits a job and returns immediately:

```json
{
  "job_id": "job_1770000000_0000",
  "status": "queued",
  "queue_position": 0,
  "eta_ms": 0
}
```

Use admin job routes to inspect or download completed job audio.
Completed public jobs can also be downloaded with:

```http
GET /v1/jobs/{job_id}/audio?format=mp3
GET /v1/jobs/{job_id}/audio?format=opus&opus_bitrate=64
```

A finished job and its audio can be fetched for 285 s after it ended. At 5 minutes
they are gone and the answer is `404` (later only while debug recording is on, see
`PUT /api/admin/debug`).

Finished audio stays in memory up to `max_retained_audio_mb` (default 256 MB,
`OMNIVOICE_TTS_MAX_RETAINED_AUDIO_MB`). Above it the least recently used jobs
lose their audio and the download returns `410 Gone`; the job itself stays listed.

## Admin Routes

Protected routes below require the admin session cookie.

### Admin Auth

```http
POST /api/admin/auth/login
POST /api/admin/auth/logout
GET /api/admin/auth/whoami
POST /api/admin/auth/change-password
```

### Client API Keys

```http
GET /api/admin/api-keys
POST /api/admin/api-keys
DELETE /api/admin/api-keys/{key_id}
```

`POST` creates a client API key and returns the new token once:

```json
{
  "id": "key_abc123",
  "alias": "local-client",
  "created_at": "2026-05-21T00:00:00Z",
  "token": "omnivoice_tts_..."
}
```

### Settings

```http
GET /api/admin/settings
PUT /api/admin/settings
```

Patch only the fields you want to change. Persisted runtime settings are stored
under `data/runtime_settings.json`.

Common fields:

```json
{
  "default_model": "k2-fsa/OmniVoice-Base",
  "default_voice": "Sonja",
  "model_directory": "X:\\dev\\G3_OmniVoice\\models",
  "allow_model_downloads": true,
  "preferred_device": "cuda:0",
  "attention_implementation": "sdpa",
  "enable_flashinfer": false,
  "torch_dtype": "bfloat16",
  "compile_model": true,
  "cudagraph_skip_dynamic_graphs": true,
  "cuda_memory_trim_after_batch": true,
  "max_parallel_requests": 8,
  "max_batch_size": 8,
  "batch_wait_ms": 0,
  "vram_budget_mb": 7000,
  "max_input_chars": 25000,
  "sentence_chunking": true,
  "stream_prebuffer_ms": 0,
  "num_step": 18,
  "guidance_scale": 2.0,
  "vllm_base_url": "http://192.168.20.126:8000",
  "vllm_model": "",
  "whisper_base_url": "http://127.0.0.1:7861",
  "wer_concurrency": 4,
  "wer_transcription_concurrency": 16,
  "text_optimization_default": "off",
  "table_speech_default": "off"
}
```

`text_optimization_default` (`off` | `deterministic`) is used by public synthesis
requests without their own `text_optimization` field.

`phonon_lang`, `phonon_quant`, `phonon_workers` (1-16) and `phonon_threads` (0-64) are read when the
Phonon engines load; `phonon_threads` needs a server restart.

The `audio8_*` settings are read when an Audio8 engine loads: `audio8_output_sample_rate` (24000 | 44100, default 44100),
`audio8_fragment_max_chars` (24-400, default 200), `audio8_temperature` (default 0.8), `audio8_top_p` (default 0.95),
`audio8_top_k` (default 50), and for the GPU engines `audio8_max_slots` (1-64), `audio8_cuda_graphs`,
`audio8_first_chunk_frames` (default 4), `audio8_chunk_frames` (default 12), each kept per engine, for `audio8_onnx`
`audio8_onnx_workers`, `audio8_onnx_threads`, `audio8_onnx_first_chunk_frames` and `audio8_onnx_chunk_frames`.
`output_sample_rate` in the response is the rate of the active engine, or of the target engine during a switch.

`max_parallel_requests`, `max_batch_size`, `batch_wait_ms`, `vram_budget_mb`, `stream_chunk_ms`,
`stream_prebuffer_ms` and `preferred_device` are kept per engine (`engine_profiles` in
`runtime_settings.json`, not part of this API), so a value tuned for one engine survives a switch
through another. A PUT that also changes `runtime_backend` stores the ones it sends for the target
engine. Which fields belong to which engine: `settings_fields` and `server_settings_fields` of
`GET /api/admin/runtime/engines`.

### Settings Presets

```http
GET    /api/admin/settings/presets[?engine=ming]
PUT    /api/admin/settings/presets/{name}
DELETE /api/admin/settings/presets/{name}
```

A preset is a named set of runtime/VRAM settings. Loading one in the admin panel
only fills the settings draft; it takes effect through the normal
`PUT /api/admin/settings`, so presets never bypass validation.

`GET` lists the built-in GPU tiers first, in this order, then saved presets by name:

| Name | Machine | Batch / parallel | `vram_budget_mb` | Process VRAM idle / peak |
| --- | --- | --- | --- | --- |
| `32GB VRAM` | RTX 5090, all G3 services on one card (whole-card peak <= 30 GB) | 8 / 8 | 7000 | ~2.6 / ~5.0 GB |
| `24GB VRAM` | RTX 4090, all G3 services on one card (whole-card peak <= 23 GB) | 4 / 4 | 5000 | ~2.6 / ~3.8 GB |
| `24+8 VRAM` | RTX 3090 (24 GB) + RTX 2070S (8 GB), OmniVoice on the 24 GB card | 4 / 4 | 5000 | ~2.6 / ~3.8 GB |

All tiers: `batch_wait_ms` 30, `cuda_memory_trim_after_batch` on, `num_step` 25,
`compile_model` on, `torch_dtype` `bfloat16`, FlashInfer off; the other preset keys
are the code defaults. The VRAM figures were measured on the RTX 5090 with the 14.4 s
`Sonja` prompt at batch 8 / batch 4 (the shorter `SonjaV2` default needs less).
Cloning throughput is ~35x realtime from batch 4 on and flat above it, so the tiers
stop at 8 and 4.

The engine tiers follow (they also set `runtime_backend=ming`, so saving one switches
the engine live; the OmniVoice tiers above never change the engine):

| Name | Machine | `ming_max_slots` / parallel | Chunks (first / later latents) |
| --- | --- | --- | --- |
| `Ming 32GB VRAM` | RTX 5090, all G3 services on one card | 32 / 32 | 2 / 8 |
| `Ming 24GB VRAM` | RTX 4090 or RTX 3090, all G3 services on one card | 16 / 16 | 2 / 8 |
| `Ming 24+8 VRAM` | 3090 + 2070S, Ming on the 24 GB card (card matching) | 16 / 16 | 2 / 8 |
| `Ming best performance` | the card belongs to Ming alone | 64 / 64 | 2 / 8 |

All Ming tiers: `ming_cuda_graphs` on, `ming_output_sample_rate` 24000, `batch_wait_ms` 0
(rows join the running decode loop at the next step). Slot counts are measured on the
RTX 5090 (docs/benchmarks/ming-3.0-tts-2026-10.md): Ming needs 4.25 GB at 16 slots,
4.4 GB at 32 and 4.7 GB at 64, idle and peak alike. For 64 parallel requests the queue
limit must be at least 64 (`queue_limit` is not a preset key).

Each Audio8 engine has its own tiers, and saving one switches to that engine live:

| Name | Engine | Machine | Slots / parallel |
| --- | --- | --- | --- |
| `Audio8 32GB VRAM` | `audio8_realistic` | RTX 5090, all G3 services on one card | 32 / 32 |
| `Audio8 24GB VRAM` | `audio8_realistic` | RTX 4090 or RTX 3090, all G3 services on one card | 16 / 16 |
| `Audio8 24+8 VRAM` | `audio8_realistic` | 3090 + 2070S, on the 24 GB card | 16 / 16 |
| `Audio8 Preview 32GB VRAM`, `... 24GB VRAM`, `... 24+8 VRAM` | `audio8_preview` | as above | 32 / 16 / 16 |
| `Audio8 Mini 32GB VRAM`, `... 24GB VRAM`, `... 24+8 VRAM` | `audio8_mini` | as above | 32 / 16 / 16 |
| `Audio8 ONNX CPU` | `audio8_onnx` | CPU only | 2 workers / 2 |

GPU tiers: `audio8_cuda_graphs` on, 44.1 kHz, chunks of 4 then 12 frames, `batch_wait_ms` 0. Measurements are in
docs/benchmarks/audio8-2026-11.md. Nothing was measured on a 3090.

First start: when `data/runtime_settings.json` does not exist yet, the server applies
`24GB VRAM` (`presets.FIRST_START_PRESET`) on top of the code defaults, validated like
`PUT /api/admin/settings`, and writes only those tier keys to that file, so
`GET /api/admin/settings` shows what runs. A tier key the environment sets explicitly
(`OMNIVOICE_TTS_<KEY>`, e.g. `OMNIVOICE_TTS_ENABLE_FLASHINFER` in the Docker image)
keeps the env value and is not written. URLs and paths stay out of the file, so
Docker's env values for them keep applying. If the file exists, nothing is applied.
Two-card tiers are never applied automatically; `24GB VRAM` sets no GPU.

The number in front names the card OmniVoice runs on; OmniVoice has no `8+24 VRAM`
tier. `24+8 VRAM` sets `preferred_device` to the CUDA card whose total memory is
within ~2 GiB of 24 GB, because machines number their cards differently. If no card
matches, `preferred_device` is left out and `note` says why. Single-card tiers never
set `preferred_device`. The server sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` (unless the
environment sets it), so `cuda:N` is `nvidia-smi` GPU N.

```json
{
  "presets": [
    {
      "name": "24+8 VRAM",
      "engine": "omnivoice",
      "built_in": true,
      "description": "3090 (24 GB) + 2070S (8 GB), OmniVoice auf der 24-GB-Karte. Batch 4, VRAM-Budget 5000 MB: ...",
      "target_vram_gb": 24,
      "note": null,
      "created_at": null,
      "values": { "preferred_device": "cuda:0", "torch_dtype": "bfloat16", "max_batch_size": 4, "vram_budget_mb": 5000 }
    }
  ]
}
```

`PUT` body: `{ "values": { ... } }`. The response is the stored preset. Only these keys
are kept, each validated and normalised exactly like `PUT /api/admin/settings`
(`bf16` -> `bfloat16`, `CUDA:1` -> `cuda:1`); everything else (URLs, paths,
voices, theme, unknown keys) is dropped, and `null` values are skipped:

`preferred_device`, `attention_implementation`, `enable_flashinfer`, `torch_dtype`,
`compile_model`, `compile_cudagraphs`, `cudagraph_skip_dynamic_graphs`,
`cuda_memory_trim_after_batch`, `warmup_on_startup`, `max_parallel_requests`,
`max_batch_size`, `batch_wait_ms`, `vram_budget_mb`, `max_input_chars`, `num_step`,
`audio_chunk_duration`, `audio_chunk_threshold`, `runtime_backend`, `ming_max_slots`,
`ming_cuda_graphs`, `ming_output_sample_rate`, `ming_first_chunk_latents`,
`ming_max_chunk_latents`, `phonon_lang`, `phonon_quant`, `phonon_workers`, `phonon_threads`,
`audio8_max_slots`, `audio8_cuda_graphs`, `audio8_output_sample_rate`, `audio8_first_chunk_frames`, `audio8_chunk_frames`,
`audio8_onnx_workers`, `audio8_onnx_threads`, `audio8_onnx_first_chunk_frames`, `audio8_onnx_chunk_frames`.

`engine` on a list item is derived, never stored: `values.runtime_backend` when set, else `ming` when
a `ming_*` key is present, `audio8_onnx` when an `audio8_onnx_*` key is present, `audio8_realistic` when another `audio8_*`
key is present, else `omnivoice`. `?engine=` keeps only that engine's presets.

Names are trimmed (inner whitespace collapsed), at most 64 characters. Saved presets
are written atomically to `data/settings_presets.json`.

Errors: `400` for a built-in name (save or delete), an empty or too long name, an
invalid value, or a preset without any preset key; `404` when deleting an unknown
preset.

### Dashboard Snapshot And SSE

```http
GET /api/admin/snapshot
GET /api/admin/dashboard/stream
```

`/snapshot` returns current queue, settings, GPU, jobs, voices, models, current
batch and recent batches. `models` keeps every alias, `selectable_models` is what the admin can pick.

`/dashboard/stream` returns Server-Sent Events:

```text
event: dashboard.snapshot
data: { ...snapshot... }
```

The stream refreshes at `poll_interval_ms` and also on relevant backend events.

### Model Ops

```http
GET  /api/admin/models
GET  /api/admin/vllm/models?base_url=http://192.168.20.126:8000
POST /api/admin/models/download
POST /api/admin/models/delete
POST /api/admin/models/preload
POST /api/admin/models/warmup
POST /api/admin/models/unload
POST /api/admin/models/reload
POST /api/admin/runtime/free-memory
```

`GET /api/admin/models` lists the selectable models only (see Dashboard Snapshot).

Download/delete body:

```json
{
  "model": "k2-fsa/OmniVoice-AutoVoice",
  "storage_path": "X:\\dev\\G3_OmniVoice\\models"
}
```

`POST /api/admin/models/download` also takes `engine`: `{ "engine": "ming" }` fetches Ming's weights
before it is selected, and the four Audio8 ids fetch their pinned revision the same way. Phonon answers `400`: its
repository is gated and CC-BY-NC-4.0, a manual download. Progress and errors show on `GET /api/admin/runtime/engines`.

Preload/warmup/reload body:

```json
{
  "model": "k2-fsa/OmniVoice-VoiceDesign",
  "task_type": "VoiceDesign",
  "language": "Auto",
  "instructions": "female, young adult, american accent"
}
```

`/runtime/free-memory` unloads stale references where possible, runs Python GC,
and trims CUDA cache/reserved memory when the runtime supports it.

### Jobs

```http
GET    /api/admin/jobs
GET    /api/admin/jobs/{job_id}
GET    /api/admin/jobs/{job_id}/audio
DELETE /api/admin/jobs/{job_id}
```

`DELETE` cancels active/queued jobs or removes completed jobs from memory.
`/audio` returns completed WAV bytes by default, MP3 with `?format=mp3` or Ogg/Opus with `?format=opus` (`&opus_bitrate=64|96|128`, default 64).

### Voice Library

```http
GET    /api/admin/voices
POST   /api/admin/voices
PATCH  /api/admin/voices/{voice_id}
GET    /api/admin/voices/{voice_id}/audio
DELETE /api/admin/voices/{voice_id}
POST   /api/admin/voices/transcribe
```

Create a voice profile with `multipart/form-data`:

| Field | Required | Description |
| --- | --- | --- |
| `audio_sample` | yes | source audio file |
| `name` | yes | display name |
| `consent` | yes | must be `true` |
| `ref_text` | yes | exact spoken text for OmniVoice clone prompting |

Uploaded samples are normalized to 24 kHz WAV and persisted under `data/voices`.

`PATCH` renames a profile and/or sets its best seed for one engine:

```json
{ "name": "SonjaV3", "seed": 41, "engine": "ming" }
```

`engine` is `omnivoice` (default when omitted), `ming`, one of the four `audio8_*` engines or `phonon` (anything else is `400`); `seed: null` clears
that engine's seed. Requests and WER runs use the voice's seed for the active engine when no seed is specified.
A job held through an engine switch resolves the voice seed and `default_seed` again for the new engine. An explicit
`seed` stays in effect. See [Speech Request](#speech-request) for the full seed order. The server hides saved profiles
while Phonon is active. Phonon accepts `seed` and falls back to `default_seed` for its built-in voices.
Responses carry `seed` (the OmniVoice seed, as before) and `engine_seeds` with every engine's seed, e.g.
`{"omnivoice": 9301, "ming": 41}`.

Transcription accepts `multipart/form-data` with field `file` and forwards it to
the configured Whisper server. It returns:

```json
{ "transcription": "..." }
```

### Debug Recording

```http
GET /api/admin/debug
PUT /api/admin/debug
```

`{"on": true, "hours": 1}` (1, 8, 24 or `null` = until switched off) records requests to `data/debug.log`;
`{"on": false}` switches it off and deletes the recording. Details: `API_DOCUMENTATION.md`.

### Ports

```http
GET /api/admin/ports
PUT /api/admin/ports
```

Shows the HTTP and HTTPS port. `{"https_port": 18800}` changes the HTTPS port while the server runs, `null` goes back to
the default. Details: `API_DOCUMENTATION.md`.

### Traffic Benchmark

```http
POST /api/admin/benchmarks/runs
GET  /api/admin/benchmarks/runs
```

Traffic benchmark request:

```json
{
  "name": "traffic smoke",
  "text": "Erster Satz. Zweiter Satz. Dritter Satz. Vierter Satz.",
  "mode": "traffic",
  "duration_seconds": 60,
  "requests_per_minute": 120,
  "min_sentences_per_request": 1,
  "max_sentences_per_request": 5,
  "completion_timeout_seconds": 180,
  "random_seed": 123,
  "exclusive": true,
  "cases": [
    {
      "label": "auto fp16 step8",
      "request": {
        "model": "k2-fsa/OmniVoice-AutoVoice",
        "response_format": "wav",
        "metadata": { "num_step": 8 }
      }
    }
  ]
}
```

`mode="iterations"` uses `iterations`, `warmup_iterations` and
`parallel_requests` instead of random traffic arrivals. Results include TTFA min,
p50, p95, p99, max, queue wait and realtime metrics. The texts of a benchmark or WER
run are deleted 5 minutes after its end, the numbers stay.

### WER Benchmark

```http
POST /api/admin/wer-benchmarks/runs
GET  /api/admin/wer-benchmarks/runs
```

WER benchmark request:

```json
{
  "name": "WER seed scan",
  "count": 100,
  "concurrency": 4,
  "transcription_concurrency": 16,
  "vllm_base_url": "http://192.168.20.126:8000",
  "vllm_model": "",
  "whisper_base_url": "http://127.0.0.1:7861",
  "language": "Deutsch",
  "min_words": 5,
  "max_words": 16,
  "tolerance_letters_per_word": 2,
  "completion_timeout_seconds": 180,
  "random_seed": 8882,
  "seed_range": 0,
  "exclusive": true,
  "request": {
    "model": "k2-fsa/OmniVoice-AutoVoice",
    "response_format": "wav",
    "metadata": { "num_step": 8 }
  }
}
```

Behavior:

- vLLM generates sentence pools in chunks of 4 sentences, with real umlauts and ß (the engines read `fuer` literally).
- A chunk that adds no new sentence is retried up to 3 times in a row; then a fixed template pool fills the rest and
  the run reports how many sentences came from it as `fallback_sentence_count` (also on a cache hit).
- For identical `count`, `language`, word limits and prompt, the sentence pool is cached.
- Changing TTS seed or generation settings does not change cached sentences.
- `seed_range > 0` runs `random_seed` through `random_seed + seed_range` and returns a sorted seed leaderboard.
- Whisper transcriptions are batched by `transcription_concurrency`.
- Before scoring, times, prices, units and ordinals get one form: `14 Uhr 35` = `14:35 Uhr`, `24 Euro und 50 Cent` =
  `24,50 €`, `kg` = `Kilogramm`, `am ersten` = `am 1.`. Misread numbers (`899` vs `809`) still count as errors.
- WER normalization tolerates common German spelling variants, number words vs digits, and joined/split compounds, while still counting real wrong words.
- The run renders on the active engine and reports it as `engine`, and the voice profile it renders with as
  `resolved_voice` (its `voice`, else the default voice at its start). Without a benchmark seed it tries that
  voice's best seed for the engine. Results and the seed leaderboard report the seed resolved on the synthesis job
  (including `default_seed` when used). `null` on a completed synthesis means the engine handled its own fallback.
  An engine switch while the run still renders stops it (`status: "failed"`, `error_message` names both engines),
  so a leaderboard never mixes engines.

Response summary includes:

```json
{
  "summary": {
    "total": 100,
    "completed": 100,
    "success_count": 100,
    "failure_count": 0,
    "wer_avg": 0.012,
    "wer_p50": 0.0,
    "wer_p95": 0.08,
    "wer_max": 0.18,
    "exact_count": 87,
    "exact_rate": 0.87
  },
  "seed_leaderboard": [
    {
      "seed": 8882,
      "wer_avg": 0.012,
      "wer_p50": 0.0,
      "wer_max": 0.18
    }
  ]
}
```

## Status Codes

Common responses:

| Code | Meaning |
| --- | --- |
| `200` | request accepted or completed |
| `400` | invalid request, unsupported model, missing consent/ref text |
| `401` | missing or invalid admin session, or missing/invalid client API key |
| `404` | job, voice, audio or API route not found |
| `409` | synthesis job was cancelled |
| `422` | invalid field value, or fields the active engine cannot combine (Ming: `instructions` with `emotion` / `speaking_rate` / `pitch` / `volume`) |
| `429` | queue saturated |
| `500` | synthesis/runtime failure |

