# API Documentation

This document describes the API surface that is currently implemented in the
repository. If this file and the code diverge, the code wins until the
documentation is updated in the same work step.

Primary server entry point:

- [backend/src/omnivoice_tts_server/main.py](backend/src/omnivoice_tts_server/main.py)

Relevant route and storage implementations:

- [backend/src/omnivoice_tts_server/app.py](backend/src/omnivoice_tts_server/app.py)
- [backend/src/omnivoice_tts_server/api/router_v2.py](backend/src/omnivoice_tts_server/api/router_v2.py)
- [backend/src/omnivoice_tts_server/security.py](backend/src/omnivoice_tts_server/security.py)
- [backend/src/omnivoice_tts_server/domain/state.py](backend/src/omnivoice_tts_server/domain/state.py)
- [backend/src/omnivoice_tts_server/config.py](backend/src/omnivoice_tts_server/config.py)
- [backend/src/omnivoice_tts_server/presets.py](backend/src/omnivoice_tts_server/presets.py)

## Base URL

Default local server URL:

- `http://127.0.0.1:8091`
- `https://<host>:18091` when the optional HTTPS port is on (`G3_TLS_ENABLED=1`, README "HTTPS access"; see `GET /v1/tls`); an admin can change the port

OpenAPI / interactive docs:

- `GET /docs`
- `GET /openapi.json`

Frontend routes served by the backend when `frontend/dist` exists:

- `GET /`
- `GET /admin`

## Authentication

Open/public routes:

- no API key required until at least one client API key exists
- once client API keys exist, public callers send `Authorization: Bearer <key>` (OpenAI SDKs do this) or `X-API-Key: <key>`; this covers synthesis, `/v1/jobs`, `/v1/jobs/{id}/audio`, the model and voice listings and the capabilities routes (`/health`, `/v1/audio/languages` and `/v1/tls` stay open)
- intended for local demo, compatibility clients, and performance testing

Protected admin routes:

- use username/password login via `/api/admin/auth/login`
- store the browser session in an httpOnly cookie
- the default first-run login is `admin` / `admin`
- changing the default password is required before protected admin actions are available

Client API key header for public synthesis routes after keys have been created:

```http
X-API-Key: omnivoice_tts_xxxxxxxxxxxxxxxxxxxxxxxx
```

## Local Storage And Git Safety

Default writable runtime storage is `data/` under the repository root. The path
comes from `Settings.data_dir` and can be overridden with
`OMNIVOICE_TTS_DATA_DIR`.

Persisted local files:

- `data/server_secrets.json`: admin users, sessions, and client API key hashes with their totals and the day of the last use
- `data/runtime_settings.json`: settings saved via `PUT /api/admin/settings`
- `data/settings_presets.json`: named settings presets
- `data/voice_profiles.json`: custom voice metadata, consent flag, file name, and `ref_text`
- `data/voices/<voice_id>.wav`: normalized 24 kHz WAV samples for custom voices
- `data/tls/`: key, certificate and CA of the optional HTTPS port, created at the first start with `G3_TLS_ENABLED=1`
- `data/tls-port.json`: the HTTPS port saved via `PUT /api/admin/ports`, only when it was changed
- `data/debug.json`, `data/debug.log`, `data/debug.log.1`: only while debug recording is on (`PUT /api/admin/debug`)

Presets store only settings values. They do not embed voice audio or
transcriptions.

Currently in-memory only:

- synthesis job history
- completed job WAV bytes
- admin job/audio listings
- `/api/admin/voices/transcribe` transcription responses
- benchmark and WER benchmark runs
- WER generated sentence cache and per-sample transcripts
- OmniVoice prompt cache

With debug recording off (the default) the details of a single request leave the memory at most 5 minutes after its end:
jobs with their audio, the texts of benchmark and WER runs, the sentence cache (after its last use) and voice prompts made
from a recording or transcript sent with a request (after their last use).

Model data is separate:

- default model/cache root is `models/`
- it can be changed with `OMNIVOICE_TTS_MODELS_ROOT_DIR` or the admin settings

GitHub safety:

- `.gitignore` ignores `data/`, `models/`, `uploads/`, `artifacts/`, `.conda/`, and `.conda-env/`
- voice samples, local secrets, presets, runtime settings, and model weights are not synced to GitHub by default
- they would only be committed if someone deliberately force-adds ignored files

## Models

All model aliases route to the same OmniVoice checkpoint. To the outside OmniVoice offers only `Base`: the model
lists show `k2-fsa/OmniVoice-Base` with `task_types: ["Base"]`. The other aliases and task types are still accepted
for older clients; the alias or explicit `task_type` selects request behavior:

| Model | Task type | Use case |
| --- | --- | --- |
| `k2-fsa/OmniVoice-AutoVoice` | `CustomVoice` | plain automatic voice generation |
| `k2-fsa/OmniVoice-VoiceDesign` | `VoiceDesign` | voice design from structured `instructions` |
| `k2-fsa/OmniVoice-Base` | `Base` | voice cloning with a saved voice profile or reference audio/text |

### Loaded models (only the server decides)

The admin decides which models the server loads and serves: the setting `loaded_models` (an ordered list,
`PUT /api/admin/settings`, admin UI "Served models"). Several models can be resident at once, for example
OmniVoice-Base and a promoted `local/...` finetune, each with its own settings. `default_model` (stored as
`active_model`) is one of them; a request without a model uses it.

- `/v1/models`, `/api/v1/models`, `/v1/audio/models` and capabilities `models` list **only the loaded models, default
  first**, by their checkpoint ids (`k2-fsa/OmniVoice-Base`, `local/...`). Each entry carries `"default"` (exactly one)
  and `"loaded"` (resident right now; `false` while it loads, after an admin unload or a failed load; the entry stays
  listed).
- The AutoVoice and VoiceDesign aliases are task variants of the Base checkpoint. They are **not listed**, but a
  request that names one is served by the loaded OmniVoice checkpoint (the id still sets the task type; an explicit
  `task_type` wins), so older clients keep working. Genesis3 sends `k2-fsa/OmniVoice-Base` with `task_type: Base`.
- Routing of a request's `model`: empty or missing, or OpenAI's names (`tts-1`, `tts-1-hd`, `gpt-4o-mini-tts`) and the
  other engines' aliases -> the default model. A loaded id (any case) -> that model. Anything else, also a catalog
  model or a promoted `local/...` that is not in `loaded_models`, is refused and **never loaded**:

```json
HTTP 404
{
  "error": {
    "code": "model_not_loaded",
    "message": "model 'local/other' is not loaded on this server",
    "type": "invalid_request_error",
    "loaded_models": ["k2-fsa/OmniVoice-Base"]
  },
  "detail": "model 'local/other' is not loaded on this server; loaded: k2-fsa/OmniVoice-Base"
}
```

- With a promoted `local/x` as the only OmniVoice model, a request for `k2-fsa/OmniVoice-Base` (or an alias) runs on
  `local/x` and answers with `model: local/x`, as before.
- The synthesizer's load function itself refuses an id that is not in `loaded_models` (defence in depth), so no public
  route, benchmark or queue path can load one. Public requests never download anything.
- A loaded model that is not resident right now (after an admin unload, a failed load or while it loads) is loaded
  again by the next request for it: it is admin-configured.

**Per-model settings.** A `loaded_models` entry is `{"id": "<model id>", ...overrides}`. A key it leaves out uses the
global setting. Keys (`model_override_fields` in `GET /api/admin/settings`): `preferred_device` (alias `device`, e.g.
`cuda:1` for a second card), `torch_dtype` (alias `dtype`), `attention_implementation`, `enable_flashinfer`,
`compile_model`, `packed_cfg`, `cuda_graph_max_rows`, `packed_length_bucket` (read at load), `num_step`,
`guidance_scale`, `t_shift`, `position_temperature`, `class_temperature` (read per request), `max_batch_size`,
`vram_budget_mb` (read when the queue plans a batch of that model). `compile_cudagraphs`,
`cudagraph_skip_dynamic_graphs` and `sdpa_prefer_cudnn` stay global: they set process-wide torch state. Batches never
mix models; all models share the one GPU thread, so they render one batch at a time.

**Migration.** A `data/runtime_settings.json` without `loaded_models` serves `[{"id": <active_model>}]` with no
overrides, exactly as before the setting existed. Unknown ids, a second entry of the same checkpoint (Base and
AutoVoice are one checkpoint) and invalid override values in a hand-edited file are dropped with a log line; the start
never fails on them. Presets and tiers set only global values and leave `loaded_models` untouched. The other engines
(Ming, Audio8, Phonon) serve their one model; their `loaded_models` is that model, and the OmniVoice list is kept for
the switch back.

Runtime backends (engines):

| Backend | Engine | Model ids | Voices | Streaming |
| --- | --- | --- | --- | --- |
| `omnivoice` (default) | `k2-fsa/OmniVoice` | the three aliases above, promoted `local/...` | voice profiles, `Auto Voice`, VoiceDesign | per sentence (whole sentence rendered, then sliced) |
| `ming` | `inclusionAI/Ming-3.0-tts-0.5B` (MIT) | `inclusionAI/Ming-3.0-tts-0.5B-Base` | voice profiles (clone), `Auto Voice` | native chunk streaming inside each sentence |
| `audio8_realistic` | `Edge0/Audio8-TTS-Realistic-0.6b` (Apache-2.0) | `Edge0/Audio8-TTS-Realistic-0.6b-Base` | voice profiles (clone) | native chunk streaming inside each sentence |
| `audio8_preview` | `Edge0/Audio8-TTS-Preview-0.6b` (Apache-2.0) | `Edge0/Audio8-TTS-Preview-0.6b-Base` | voice profiles (clone) | native chunk streaming inside each sentence |
| `audio8_mini` | `Edge0/Audio8-TTS-Preview-0.1b` (Audio8 Community License v1.0, commercial use only below US$2M annual revenue) | `Edge0/Audio8-TTS-Preview-0.1b-Base` | voice profiles (clone) | native chunk streaming inside each sentence |
| `audio8_onnx` | `Edge0/audio8-TTS-0.1B-ONNX-INT8` (CPU, Apache-2.0) | `Edge0/audio8-TTS-0.1B-ONNX-INT8-Base` | voice profiles (clone) | native chunk streaming inside each sentence |
| `phonon` | `gradium/phonon-40m-multilingual` (CPU) | `gradium/phonon-40m-multilingual` | its own catalog voices (no profiles) | native chunk streaming |
| `mock` | sine tone | the OmniVoice aliases | as OmniVoice | per sentence |

- The engine is switched live (`POST /api/admin/runtime/backend`, the settings PUT or the
  admin UI "Engine" panel) without a restart. Clients keep using the same endpoints;
  `/api/v1/models`, `/v1/models` and `/v1/audio/models` list the active engine's loaded model ids.
- A request that names a model id the active engine does not serve (for example
  `k2-fsa/OmniVoice-Base` while Ming runs, or an OpenAI alias like `tts-1`) is served by the
  active engine's default model, so existing clients need no change. OmniVoice takes the task
  type from every id as given and runs it on the loaded model that serves it (see above).
- Clients read what the selection offers from `GET /api/v1/capabilities` (engine, streaming,
  languages, which request fields are honored).
- **Ming** clones the saved voice profiles (the same `data/voice_profiles.json` as OmniVoice;
  `ref_text` is required, as for OmniVoice) through its `...-Base` alias, so the default voice,
  `voice` names and the OpenAI voice routing work unchanged. Inline `ref_audio` + `ref_text`
  works as well. Output is resampled 44.1 kHz -> 24 kHz with a stateful streaming resampler,
  so every endpoint keeps the **24 kHz mono PCM16** contract (`ming_output_sample_rate=44100`
  gives the native rate; raw `audio/pcm` clients must then know the rate). Ming's quality
  settings are fixed (10 flow steps, CFG 2.0, no reference trimming); `num_step`,
  `guidance_scale` and the other OmniVoice generation settings do not apply to it.
- **Audio8** is four engines that share one implementation: `audio8_realistic`, `audio8_preview` and `audio8_mini` run on
  the GPU, `audio8_onnx` runs on the CPU. They clone the saved voice profiles (`ref_text` is required) through their
  `...-Base` alias. **Their licences differ:** `audio8_mini` (0.1B) is under the Audio8 Community License v1.0, which allows
  commercial use only below US$2M annual revenue. The other three checkpoints are Apache-2.0, `audio8_onnx` included.
  The output is 44.1 kHz by default, so **unlike the other engines, raw `audio/pcm` is 44.1 kHz too** and carries no header;
  read `sample_rate` from `GET /api/v1/capabilities`, or set `audio8_output_sample_rate=24000` to get the 24 kHz contract.
  Requests read `seed`; `language` is accepted and has no effect. Sampling (`audio8_temperature`, `audio8_top_p`,
  `audio8_top_k`) is an admin setting, and the OmniVoice generation settings do not apply. The model code runs from the
  pinned model folder (`trust_remote_code` with `local_files_only`), and nothing is fetched at load.
- **Phonon** runs on the CPU with its own voice catalog; saved voice profiles are not used
  (and cannot be edited) while it is active, and a client that names one on `/v1/audio/speech` gets
  `404`. `phonon_lang`, `phonon_quant`, `phonon_workers` and `phonon_threads` are runtime settings
  (GET/PUT `/api/admin/settings`, preset keys): the saved value now beats `OMNIVOICE_TTS_PHONON_*`,
  like every other saved field. They apply at the next Phonon load; `phonon_threads` sizes a
  process-wide pool and needs a server restart.
- Finetuning (data generation, training, promotion) trains OmniVoice checkpoints and returns
  `409` while another engine is active.
- Startup order for the engine: `OMNIVOICE_TTS_RUNTIME_BACKEND` if set, else the saved
  `runtime_backend` in `data/runtime_settings.json`, else `omnivoice`.

## Speech Request Shape

Most synthesis routes accept this JSON body:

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

Notes:

- `input` is required for synthesis.
- `model` defaults to the active runtime model.
- `task_type` is inferred from the selected model when omitted.
- `voice` is a saved custom voice id for `Base` clone requests.
- For a one-request clone on OmniVoice, Ming or Audio8, use `task_type: "Base"` with `ref_audio` and the
  corresponding transcript in `ref_text`. Encode the WAV file bytes as standard base64 and prefix them with
  `data:audio/wav;base64,`. The WAV may be at most **1 MB (1,000,000 decoded bytes)** and **10 seconds**,
  at an ordinary sample rate from 8 to 96 kHz.
  Leave `voice` out or set it to `null`. Paths, remote URLs, invalid audio, oversized samples and a request
  that combines `voice` with `ref_audio` return HTTP `422`. The reference recording is excluded from logs
  and debug output. With debug recording off, its cached voice prompt expires within five minutes of last use.
  Use the multipart `POST /api/admin/voices` upload to save a voice for reuse.
- `seed` and `default_seed` are optional integers from `0` to `2147483647`. The server tries `seed`, the voice's
  seed for the active engine, then `default_seed`. With all three absent, OmniVoice samples without a fixed seed,
  Phonon uses its own default, and Ming and all four Audio8 variants use seed `0`. Mock resolves the OmniVoice
  profile seed and generates the same test tone regardless of seed.
- A fixed seed does not guarantee the same audio on OmniVoice: requests are rendered in shared batches, and all
  sentences of a batch with one common seed draw from one random stream. If requests with the same seed run at the same
  time, the audio also depends on what else was in the batch and in which order. For repeatable audio send such requests
  one after another.
- `language` is an optional synthesis hint. `Auto` (the default) and any unrecognized value let OmniVoice auto-detect the language from the text; an unrecognized value is not logged. The curated UI labels (`Deutsch`, `English`, `Français`, …) are mapped to OmniVoice language codes (`de`, `en`, `fr`, …) before generation; specifying the language can slightly improve pronunciation/quality. The label list is served by `GET /api/v1/languages` and surfaced as a dropdown in both the Demo and Admin Quick Synthesis UIs.
- `instructions` is used by `VoiceDesign`; invalid instruction terms are rejected.
  On Ming it is the free-form delivery instruction (see "Delivery controls (Ming)").
- `emotion`, `speaking_rate`, `pitch`, `volume` and `reference_mode` are Ming delivery
  controls for cloned voices (see below). Other engines ignore them.
- `response_format` accepts `wav`, `mp3` and `opus` for non-streaming audio responses. `opus` is Ogg/Opus
  (`audio/ogg`, file ending `.opus`), as OpenAI delivers it; it needs an ffmpeg with `libopus`.
  `opus_bitrate` picks its rate in kbit/s: `64` (default), `96` or `128`; other values give `422`.
  Unknown formats still return WAV.
- Streams (`stream: true`) send raw PCM unless `response_format` is `opus`: then the audio comes as Ogg/Opus,
  encoded while it is produced (see "Ogg/Opus stream" under `POST /v1/audio/speech`). Every other format, `wav`
  included, streams PCM as before. Completed stream jobs can be downloaded as MP3 or Opus.
- `metadata` overrides runtime generation settings for one request.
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
- `text_optimization` turns on spoken-text optimization for German, English and Ukrainian
  (see below).
- `table_speech` (`off`, `announce`, `narrate`) decides how tables and code blocks are spoken
  when `text_optimization` is `deterministic` (see below).

### Delivery controls (Ming)

Ming-3.0-tts can change how a cloned voice speaks. All fields are optional and
default to `null`. OmniVoice and Phonon accept and ignore them.

| Field | Values | German aliases |
| --- | --- | --- |
| `emotion` | `happy`, `sad`, `angry`, `fearful`, `disgusted`, `surprised`, `neutral` | `fröhlich`/`froehlich`, `traurig`, `wütend`/`wuetend`/`verärgert`/`veraergert`, `ängstlich`/`aengstlich`, `angeekelt`, `überrascht`/`ueberrascht`, `neutral` |
| `speaking_rate` | `slow`, `medium`, `fast` | `langsam`, `normal`, `schnell` |
| `pitch` | `low`, `medium`, `high` | `tief`, `mittel`, `hoch` |
| `volume` | `low`, `medium`, `high` | `leise`, `mittel`, `laut` |
| `reference_mode` | `auto`, `full`, `speaker` | `voll`, `sprecher` |
| `instructions` | free text (Ming: free-form instruction) | - |

Values are case-insensitive and stored as the English value. Anything else is
rejected with `422`. OpenAI SDK clients can send each field as `metadata.<field>`;
it is read (and validated) only when the top-level field is missing or blank.

Behaviour on Ming:

- `emotion`, `speaking_rate`, `pitch` and `volume` form one structured caption
  (upstream's EMOTION / BASIC tasks). Emotion alone stays an emotion-only caption.
  When one of speed, pitch or volume is set, the missing ones are sent as `medium`.
- `instructions` is a free-form caption, e.g. `"Speak slowly, in a calm and warm voice."`.
  It cannot be combined with the structured controls: such a request is `422`.
  A job accepted on another engine and moved to Ming by an engine switch keeps
  the structured controls and drops the free-form instruction.
- `reference_mode` picks what the clone uses from the voice profile. `full` uses
  the reference audio latents, its transcript and the speaker embedding (normal
  cloning). `speaker` uses the speaker embedding only, so the reference's own
  delivery does not override the caption. `auto` (or omitted) uses `speaker` when
  a structured control is set, else `full`.
- Requests with different controls share one engine batch; the controls are part
  of the queue's batch key.

Example:

```json
{
  "input": "Das hätte ich nicht erwartet! [Laughter] Wirklich nicht.",
  "voice": "SonjaV2",
  "language": "Deutsch",
  "emotion": "überrascht",
  "speaking_rate": "fast"
}
```

Inline tags: `[Breathing]`, `[Cough]`, `[Sigh]`, `[Laughter]`, `[Uhm]`,
`[Surprise-ah]`, `[Surprise-oh]`, `[Dissatisfaction-hnn]`, `[Confirmation-en]`,
`[Question-ei]`, `[Question-ah]`, `[Question-en]`, `[Question-oh]`, `[Question-huh]`
(Ming) and OmniVoice's lowercase tags (`[laughter]`, `[sigh]`, ..., plus
`[question-yi]`, `[surprise-wa]`, `[surprise-yo]`) match case-insensitively. The
server spells each tag for the active engine (`[Laughter]` on Ming, `[laughter]` on
OmniVoice) and removes a tag the engine does not know (Ming: `[question-yi]`,
`[surprise-wa]`, `[surprise-yo]`; OmniVoice: `[Breathing]`, `[Cough]`, `[Uhm]`,
`[Question-huh]`; Phonon: all), so a tag is never read aloud. This runs with and
without `text_optimization`. Glued tags (`[Uhm][Cough]`) work. A tag removed between
two words leaves one space (`Hallo[Cough]Welt` -> `Hallo Welt`). A queued sentence
that has only unknown tags left after an engine switch is skipped.

### Text optimization (`text_optimization`)

OmniVoice reads digits, dates, units and symbols poorly. With
`"text_optimization": "deterministic"` the server rewrites the text into its spoken
form before sentence splitting. The rules are a port of the Genesis3 deterministic
TTS pipeline (reference: Genesis3 `main` at `49f33c514`) for German, English and
Ukrainian; no LLM is involved:

- dates and times (`24.09.2026`, `14:30 Uhr`, `3:30 PM`, `12/24/2026`, ISO stamps),
  durations, ranges (`9-17 Uhr` -> `neun bis siebzehn Uhr`)
- numbers, decimals, thousands, ordinals, fractions, percent, currency
  (`29,90 €` -> `neunundzwanzig Euro und neunzig Cent`), units (`5 km`, `2,4 GHz`),
  temperatures, phone numbers, IPs, versions, ports, hex colours, IBANs, list markers
- full URLs are reduced to their domain (`https://heise.de/x` -> `heise punkt D-E`),
  stack-trace frames and link reference definitions are dropped
- Markdown (fences, links, bold, tables, HTML tags and entities, inline math) and emoji
  are removed; its structure is spoken as sentence boundaries (a heading ends with a
  period, list items are separated, task boxes become `Offen:`/`Erledigt:`)
- abbreviations (`z.B.`, `inkl.`, `Tel.`, `Dr.`, `e.g.`, ...) are expanded and known
  acronyms are spelled with hyphens (`API` -> `A-P-I`)
- `!` at a sentence end becomes `.`, quotation marks are dropped, en/em dashes
  become a spaced hyphen pause. These punctuation changes only happen when at least
  one rule fired; a text no rule touches is spoken exactly as sent.
- Ukrainian: numbers, dates, years, times, money (`грн`, `₴`, `€`, `$`), percent, units
  and ordinals agree with the preposition before and the noun behind them
  (`о 14:30` -> `о чотирнадцятій тридцять`, `до 5 000 грн` -> `до п'яти тисяч
  гривень`, `2 години` -> `дві години`); where the text does not settle case or gender
  (`1 користувач`, `на 5 поверсі`, `з 10 до 18`) the digits stay for the voice.
  `т. д.`, `т. п.`, `т. ін.`, `т. ч.`, `н. е.`, `напр.` and `ім.` are written out.

Values:

| Value | Meaning |
| --- | --- |
| omitted / `null` | admin default `text_optimization_default` (default `off`) for public requests; always `off` for benchmark, WER and finetune jobs |
| `"off"` or `false` | no optimization; the sentences are exactly the same as without the field |
| `"deterministic"` or `true` | deterministic optimization |
| `"llm"` | reserved for a later LLM rewrite mode; rejected with `422` (also as `metadata.text_optimization`) |

Language: an explicit `de*`/`Deutsch`/`German`, `en*`/`English` or
`uk*`/`ukr`/`Українська`/`Ukrainian` uses that rule set; any other explicit language
(`fr`, `Français`, `ru`, ...) leaves the text unchanged. `Auto` or no language (the
OpenAI SDK default) decides from the text:

0. Text written in Ukrainian (more Cyrillic than Latin letters, at least one of
   `і ї є ґ`, Russian `ы э ъ ё` in no more than the odd word) binds Ukrainian
   (`binding_origin: text_writing`), also when it carries German notation such as
   `02.12.2026`; English digit grouping (`12,500`) in it leaves the text unchanged
   (`none`). Russian text is not Ukrainian writing and falls through to step 1.
1. Language-specific notation (`14:30 Uhr`, `24.09.2026`, `29,90 €`, `3:30 PM`, month
   names, ...) binds German or English (`binding_origin: chunk_notation`), unless the
   text's frequent function words belong to another language or the text is mostly in
   a non-Latin script. Dutch, Polish, Italian, French, Spanish, Portuguese, Turkish or
   Russian text with a `24.09.2026` date or a `1.234,56` amount is therefore left
   unchanged (`other_language`).
2. Without such notation, German or English function words (`der`, `und`, `ist`,
   `the`, `and`, `is`, ...) bind the language (`text_words`), so `Das kostet 5 Euro.`
   is optimized with `Auto` too.
3. Otherwise nothing is bound and the text is left unchanged (`none`). Pass an
   explicit `language` when the text is very short or mixed.

Bracketed text is ordinary text: only the engines' control spans (the non-verbal
tags such as `[laughter]` / `[Cough]` in any case, and ARPAbet pronunciations such as
`[B EY1 S]`) are protected, so `[ca. 5 €]` or a citation `[1]` is optimized like the rest.

Limits: the rule passes have a 5-second budget per request. Number-dense input (long
digit lists, `1.1.1...` runs) can exceed it; the raw text is then spoken
(`binding_origin: timeout`). A known gap inherited from the Genesis rules (kept for
parity with the TS reference): a lone attributive `1` (`1 Person`, `Ich kaufe 1
Butter`) stays a digit in German, because its form depends on the noun's gender.

What is never changed: `request.input` stays the raw text (job lists show it),
`ref_text` and `instructions` are not touched, and inline control spans such as
`[laughter]` or CMU pronunciations like `[B EY1 S]` pass through the rules verbatim
(tags are then spelled for the active engine, see "Delivery controls (Ming)").
`max_input_chars` is checked on the raw input; the spoken text is usually longer, so
it can produce more chunks.

Where the result shows up:

- `POST /api/v1/synthesize` response and `GET /api/admin/jobs/{job_id}`:
  `text_optimization` = `{mode, language, binding_origin, applied_rules, table_speech, blocks, spoken_text}`
  (`null` when the mode was `off`)
- `POST /api/v1/synthesize/stream`: the `start` event carries the same object
- `POST /v1/audio/speech` and `GET /v1/jobs/{job_id}/audio` (for jobs created with
  `POST /v1/jobs`): header
  `X-Text-Optimization: deterministic; language=de; rules=date_de_dmy,time_de_hhmm`.
  CORS exposes it, so browser clients on other origins can read it.

OpenAI SDK clients send the field with `extra_body`, or as
`metadata.text_optimization`, which is read when the top-level field is missing:

```python
client.audio.speech.create(model="tts-1", voice="Sonja", input="Am 24.09. um 14:30 Uhr.",
                           extra_body={"text_optimization": "deterministic", "language": "de"})
```

`POST /api/v1/text/optimize` shows the spoken text without synthesizing.

#### Tables and code (`table_speech`)

Genesis3's "Tabellen & Code vorlesen" (`ttsTableSpeech`, ported from Genesis3 `main` at
`cf935b642`). It decides how Markdown tables and fenced code blocks are spoken and acts
**only together with `text_optimization: "deterministic"`**; with `text_optimization` `off`
the text is sent raw, tables and code included, whatever `table_speech` says.

| Value | Meaning |
| --- | --- |
| omitted / `null` / `""` / `"default"` | admin default `table_speech_default` (default `off`) for public requests; always `off` for benchmark, WER and finetune jobs |
| `"off"` | as before: the Markdown rules read each table row as a list (`Anna, sieben.`), a closed code fence is skipped |
| `"announce"` | each table and code block is replaced by a short announcement in the text's language (English when the text is bound to no language; the prose around it stays unchanged then) |
| `"narrate"` | a table of 1 to 8 rows and 1 to 4 columns is narrated by the language model at `vllm_base_url` (the one loaded there, unless `vllm_model` picks one); larger and empty tables, code blocks and every narration that fails a check are announced |

Any other value is rejected with `422` (also as `metadata.table_speech`). Precedence as for
`text_optimization`: the field, then `metadata.table_speech`, then the admin default.

Blocks are found in the raw request text, line by line (CRLF, CR, U+2028 and U+2029 each
count as one line break): a table needs its separator row (`|---|---|`) directly under the
header (`| A | B |`, or `A | B` without edge pipes when the separator has as many cells and
no sentence ends inside the header line, judged as Genesis3's sentence chunker judges it:
`Dr. Meier | Wert` and `1. Name | Punkte` head a table, `Preis in Euro. Menge | Datum`
stays prose); its rows run until the first other line, a blank line included. A code block opens with a line starting with ```` ``` ```` or `~~~` and ends at
the next such line (an unclosed one runs to the end). A lone `| ... |` line without a
separator stays prose. The prose around the blocks is optimized exactly as with `off`; a
text without blocks gives the same result as `off`.

Announcements name no cell value. Columns are named when there are at most six short
plain names, otherwise counted; a code block names the language of its fence
(`ts` -> TypeScript, `bash`, `py`, ...) and its non-empty lines. The language is the one
bound for the whole request text (`de`, `en`, `uk`; English when none is bound), never the
block's own: a TypeScript block in a German text is announced in German. Example
(`language: "de"`, `table_speech: "announce"`):

````text
Hier die Übersicht:

| Name | Preis | Menge |
|---|---|---|
| Äpfel | 2,50 € | 3 kg |
| Birnen | 1,99 € | 2 kg |

Das kostet 5 € und mehr.

```bash
npm install
npm test
```
````

is spoken as

```text
Hier die Übersicht:
Es folgt eine Tabelle mit zwei Zeilen und den Spalten Name, Preis und Menge. Die Details stehen im Chat.
Das kostet fünf Euro und mehr.
Es folgt ein Codeblock in Bash mit zwei Zeilen. Die Details stehen im Chat.
```

English: `A table with two rows and the columns Name and Price follows. The details are in
the chat.`, `A code block in Python with three lines follows. ...`; Ukrainian: `Далі
таблиця: два рядки, стовпці Дата і Сума. Подробиці в чаті.` With `"off"` the same table
is spoken as `Name, Preis, Menge.` / `Äpfel, zwei Euro und fünfzig Cent, drei Kilogramm.` /
... and the code block is dropped.

`narrate` sends each qualifying table (header and rows as `Table columns: ...` /
`Row 1: Name = Anna; Punkte = 7`) to `{vllm_base_url}/v1/chat/completions` with the
Genesis3 verbalize prompts (temperature 0.3, thinking off), at most 20 seconds each. The
base URL is read as the admin vLLM page reads it (`127.0.0.1:8000/v1` means
`http://127.0.0.1:8000`). Load bounds: one request narrates at most four tables (further
ones are announced with reason `narration_limit`), its calls share one connection and one
`/v1/models` lookup, and at most four narration calls run at once on the server; waiting
for a free slot counts toward the 20 seconds. A narrate request is rejected with the usual
queue-full error before any model call when the queue is full. The narration is only spoken when it was not cut at the
token limit, every number in it is literally a cell value (an invented total or average
fails), it is not empty after the deterministic rules, and no long sentence repeats
(sentences split as Genesis3's sentence chunker splits them);
otherwise, and on any error or timeout, the table is announced. The model call happens
before the job is queued, so `narrate` delays the first audio of texts with tables. With
`vllm_base_url: "mock"` (or the mock engine) no call is made and tables are announced.
A narration keeps the table's own language: with no bound language (`Auto` text in
another language, `fr`, ...) it gets no language rules, so a French narration keeps its
digits instead of getting English number words; the announcements of such a text are
English.

The result reports the resolved mode and one entry per block, in
`text_optimization.table_speech` and `text_optimization.blocks`
(`{kind: "table"|"code", action: "announce"|"narrate", reason, rows, cols, lines}`; `reason`
says why a block was announced: `code_block`, `unparseable_table`, `empty_table`,
`announce_mode`, `size_threshold`, `narration_limit`, `cut_at_token_limit`,
`numeric_anchor_violation`, `empty_narration`, `integrity_duplicated_sentence` or
`error_<code>` such as `error_timeout`). Every block carries all six keys (`rows`/`cols`
are `null` for code, `lines` for a table); `blocks` is `null` when `table_speech` is `off`,
in the job object, the stream `start` event and the synthesize response alike.
`applied_rules` gains `table_announcement`, `code_block_announcement` or
`table_narration`, and `X-Text-Optimization` ends with `; table_speech=announce` when the
mode is not `off`.

```python
client.audio.speech.create(model="tts-1", voice="Sonja", input=answer_with_a_table,
                           extra_body={"text_optimization": "deterministic", "table_speech": "announce",
                                       "language": "de"})
# or: extra_body={"metadata": {"text_optimization": "deterministic", "table_speech": "narrate"}}
```

## Public API

### `GET /health`

Purpose:

- lightweight server health check

Response:

```json
{ "ok": true }
```

### `GET /api/health`

Purpose:

- API-prefixed alias for the same health check

Response:

```json
{ "ok": true }
```

### `GET /api/v1/voices`

Purpose:

- returns built-in and saved voice profiles

Response:

```json
{
  "voices": [
    {
      "voice_id": "voice_abc123",
      "name": "Demo Voice",
      "source": "custom",
      "created_at": "2026-05-21T00:00:00Z",
      "ref_text": "Das ist die Referenz.",
      "filename": "sample.wav.normalized.wav",
      "has_audio": true
    }
  ]
}
```

### `GET /v1/voices`

Purpose:

- OpenAI-style voice list alias

Response shape:

```json
{
  "object": "list",
  "data": [
    { "id": "auto voice", "object": "voice", "name": "Auto Voice", "source": "built-in" }
  ],
  "voices": [
    { "id": "auto voice", "object": "voice", "name": "Auto Voice", "source": "built-in" }
  ]
}
```

### `GET /v1/audio/voices`

Purpose:

- Open WebUI compatibility: voice list for OpenAI-compatible TTS endpoints

Behavior:

- Open WebUI reads the `voices` key from `{base}/audio/voices`

Response shape:

```json
{
  "voices": [
    { "id": "auto voice", "object": "voice", "name": "Auto Voice", "source": "built-in" },
    { "id": "voice_abc123", "object": "voice", "name": "Demo Voice", "source": "custom" }
  ]
}
```

### `GET /api/v1/languages`

Purpose:

- returns supported language labels for synthesis UI/client selection

### `GET /v1/audio/languages`

Purpose:

- compatibility alias for the supported language list

### `GET /api/v1/models`

Purpose:

- lists the loaded models, default first (used by the demo UI). `active` and `default` both mark the default;
  `loaded` says whether it is resident now. The OmniVoice checkpoint lists only `Base`; a request that names
  `CustomVoice` or `VoiceDesign` (or their aliases) is still served as before.

Response shape:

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

### `GET /v1/models`

Purpose:

- OpenAI-compatible model list

Response shape:

```json
{
  "object": "list",
  "data": [
    {
      "id": "k2-fsa/OmniVoice-Base",
      "object": "model",
      "created": 0,
      "owned_by": "omnivoice-local",
      "name": "k2-fsa/OmniVoice-Base",
      "active": true,
      "default": true,
      "loaded": true
    }
  ],
  "stream_formats": ["pcm", "opus"],
  "opus_bitrates": [64, 96, 128]
}
```

- `stream_formats`: what a `stream: true` request may name as `response_format`. `opus` is only listed when the
  server can encode it (PyAV with libopus, or an ffmpeg with `libopus`); without it an opus stream request gets `400`.
- `opus_bitrates`: the `opus_bitrate` choices in kbit/s (default 64), for streams and Opus downloads alike.

### `GET /api/v1/capabilities`, `GET /v1/capabilities`

Purpose:

- tells a client what the admin's selection offers; no API key, like the other GET routes

Response shape:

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
  "stream_formats": ["pcm", "opus"],
  "opus_bitrates": [64, 96, 128],
  "options": {
    "speed": false, "seed": true, "language": true, "instructions": true, "emotion": true,
    "speaking_rate": true, "pitch": true, "volume": true, "reference_mode": true
  },
  "models": [
    {"id": "inclusionAI/Ming-3.0-tts-0.5B-Base", "label": null, "backend": "ming", "loaded": true, "default": true,
     "languages": ["Auto", "Deutsch", "English", "Français", "Español", "中文", "日本語", "한국어"]}
  ]
}
```

| Field | Meaning |
| --- | --- |
| `engine`, `engine_label` | the active engine (id and name) |
| `model` | the default model (what a request without a model gets) |
| `models` | every loaded model, default first: `id`, `label`, `backend`, `loaded` (resident now), `default`, `languages` |
| `loaded` | the selection is in memory now, read from the engine (`false` until the first load and during a switch) |
| `sample_rate` | output rate in Hz: 24000, or 44100 on the Audio8 engines by default and on Ming with `ming_output_sample_rate=44100` |
| `voice_cloning`, `voice_profiles` | the engine clones a reference voice; saved voice profiles work (`false` on Phonon: a profile voice is a `404` on `/v1/audio/speech`) |
| `streaming` | `native` sends audio as the engine produces it, `sentence` renders a whole sentence and then slices it |
| `languages` | labels the engine has a language for; Phonon lists its one `phonon_lang` |
| `response_formats` | `pcm` is the stream format, a non-streaming `pcm` request gets WAV; `mp3` is left out without ffmpeg, `opus` without an ffmpeg that has the `libopus` encoder |
| `stream_formats`, `opus_bitrates` | as in `GET /v1/models`: the stream formats (`opus` only when the server can encode it) and the `opus_bitrate` choices |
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

### `GET /v1/audio/models`

Purpose:

- Open WebUI compatibility: model list for OpenAI-compatible TTS endpoints

Behavior:

- Open WebUI reads the `models` key from `{base}/audio/models`

Response shape:

```json
{
  "models": [
    { "id": "k2-fsa/OmniVoice-Base", "object": "model", "created": 0, "owned_by": "omnivoice-local", "name": "k2-fsa/OmniVoice-Base", "active": true, "default": true, "loaded": true }
  ]
}
```

### `GET /v1/load`

Load of this service (shared G3 load meter `g3_load.py`, schema 1, identical in all four G3 services), same gate as
`GET /v1/models`, `Cache-Control: no-store`, answered from memory. `?history=1` adds `history`.

```json
{
  "object": "load", "schema": 1, "service": "tts", "server_time": 1797540000.123, "sample_interval_s": 1.0,
  "windows_s": [1, 5, 10, 30, 60],
  "busy": {"1": 0.0, "5": 0.0, "10": 0.0, "30": 0.0, "60": 0.0},
  "requests_per_s": {"1": 0.0, "5": 0.0, "10": 0.0, "30": 0.0, "60": 0.0},
  "inflight": 0, "queued": 0,
  "clients": {
    "self": {"busy": {"1": 0.0, "...": 0.0}, "requests_per_s": {"1": 0.0, "...": 0.0}, "inflight": 0},
    "others": {"busy": {"1": 0.0, "...": 0.0}, "requests_per_s": {"1": 0.0, "...": 0.0}, "inflight": 0}
  },
  "gpus": [{"index": 0, "uuid": "GPU-...", "name": "NVIDIA GeForce RTX 3090",
            "util": {"1": 0.0, "...": 0.0}, "mem_used_mb": 0, "mem_total_mb": 24576, "power_w": 0.0}],
  "history": {"bucket_s": 10, "points": [{"t": 1797539100, "busy": 0.0, "others_busy": 0.0, "gpu_util_max": 0.0, "requests": 0}]}
}
```

- What counts as work: `POST /v1/audio/speech`, `POST /api/v1/synthesize`, `POST /api/v1/synthesize/stream` and
  `POST /api/v1/text/optimize`, each from its start until the last byte of the response (a stream counts until it
  ends). A job created with `POST /v1/jobs` counts from its creation until it completes, fails or is cancelled, for
  the sender that created it. Benchmark, WER and finetune jobs of the admin count as `omnivoice:<scope>`, an other
  sender for every client.
- `busy[w]`: share of the last w completed seconds in which at least one of these was in progress (wall clock,
  0..1). `requests_per_s[w]`: started per second.
- `clients.self` / `clients.others`: processing time of this caller / of everyone else in the window divided by its
  length (capped at 1.0). The caller is identified by the `X-G3-Client` header (up to 64 characters
  `[A-Za-z0-9._:-]`), else a SHA-256 of its API key, else its IP.
- `queued`: requests waiting in the synthesis queue. `gpus`: the cards this service uses, NVML utilisation of the
  whole card (all processes) sampled once per second; empty without NVML.
- `history`: 15 minutes in 90 buckets of 10 s, oldest first, empty buckets as zeros; `others_busy` excludes the caller.

### `GET /v1/tls`

HTTPS access of this service (shared G3 module `g3_tls.py`, schema 1). Needs no API key, also when client keys exist,
holds public data only, `Cache-Control: no-store`. The same answer on both ports:

```json
{"schema": 1, "enabled": true, "port": 18091, "cert_sha256": "<64 lower-case hex digits>",
 "ca_sha256": "<64 lower-case hex digits>", "not_after": "2031-12-28T00:00:00Z",
 "names": ["192.0.2.10", "tts.example", "localhost", "127.0.0.1", "::1"], "ca_pem": "-----BEGIN CERTIFICATE-----\n...",
 "created": "2026-12-28T00:00:00Z"}
```

- `port`: HTTPS port on the same host, with the same routes and API keys. An admin can change it while the server runs.
  `cert_sha256`: SHA-256 of the server
  certificate (DER). `ca_pem`: the CA to trust for this service only, exactly one certificate of at most 16 KiB.
  `ca_sha256`: SHA-256 of that CA (DER); this is what a client remembers per address. Compute it from `ca_pem` yourself.
  `names`: IPs and host names in the certificate, without prefix. `not_after`: ISO 8601 in UTC.
- `created` (ISO 8601 in UTC, information only): when this service made the certificate and its CA. Missing with an own
  certificate (`G3_TLS_CERT_FILE`).
- Switched off: `{"schema": 1, "enabled": false}`. Switched on but not usable: the same plus `error`, one of
  `config_error`, `certificate_error`, `certificate_expired`, `cryptography_missing`, `port_unavailable`, `not_ready`
  (still being prepared, ask again), `listener_stopped`, `no_lifespan`, `internal_error`; the reason is in the server log.
- After `port_unavailable`, `listener_stopped`, `certificate_error` and `internal_error` the server tries again about
  every 30 s. The error stays until HTTPS is back, then the answer is `enabled: true` as before. No new certificate or CA is created on the way.
- `certificate_expired`: `not_after` has passed by the server's clock. The HTTPS port still answers, but clients that
  check the certificate refuse it. The certificate is not renewed on its own.
- For monitoring: ask this route over HTTP and alert when `enabled` is not `true`. `/health` says nothing about HTTPS.
- `curl` on Windows needs `--ssl-no-revoke` next to `--cacert`, because the CA has no revocation list.
- Servers before this version answer 404: treat it like switched off.
- No silent fallback: a client that has used HTTPS with this address once must not send keys or content over HTTP by
  itself when the answer says `enabled: false`, carries `error`, is 404 or missing. The answer over HTTP can be forged,
  and a fault would otherwise go unnoticed. Report it and let the user decide. The same goes for another `ca_sha256`.
- Ask only a service you address directly. Behind a gateway the port is not the gateway's.

### `POST /api/v1/synthesize`

Purpose:

- submits a non-streaming synthesis job
- waits for completion
- returns metadata, not audio bytes
- a client that disconnects before the answer cancels the job

Content type:

- `application/json`

Request:

```json
{
  "input": "Hallo Welt.",
  "model": "k2-fsa/OmniVoice-AutoVoice",
  "response_format": "wav"
}
```

Response shape:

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

With `text_optimization` on, the last field holds
`{"mode": "deterministic", "language": "de", "binding_origin": "request", "applied_rules": ["time_de_hour_only"], "spoken_text": "Um neun Uhr."}`.

### `POST /api/v1/synthesize/stream`

Purpose:

- submits a streaming synthesis job
- returns newline-delimited JSON events
- OmniVoice: emits chunks after sentence/batch generation because OmniVoice does not expose native partial audio streaming
- Ming, Audio8 and Phonon: native streaming; every audio chunk is sent the moment the engine produced it
  (`"native_stream": true`), on Ming the first one after a few 80 ms latents of the first sentence
  (`ming_first_chunk_latents`), on Audio8 after `audio8_first_chunk_frames` frames
- chunks always arrive in sentence order. Each chunk carries `sample_rate`: 24000, except 44100 on the Audio8 engines
  (unless `audio8_output_sample_rate` is 24000) and on Ming with `ming_output_sample_rate` 44100

Content type:

- request: `application/json`
- response: `application/x-ndjson`

Event examples:

```json
{ "type": "start", "job_id": "job_...", "sentence_count": 2, "queue_position": 0 }
```

With `text_optimization` on, `start` also has
`"text_optimization": {"mode": "deterministic", "language": "de", "binding_origin": "request", "applied_rules": [...], "spoken_text": "..."}`.

```json
{ "type": "batch", "job_id": "job_...", "batch_id": "batch_...", "batch_size": 1, "sentence_index": 0 }
```

```json
{ "type": "chunk", "job_id": "job_...", "pcm16_b64": "...", "sample_rate": 24000, "duration_ms": 120, "sentence_index": 0 }
```

```json
{ "type": "done", "job_id": "job_...", "metrics": { "ttfa_ms": 420, "realtime_x": 2.5 } }
```

```json
{ "type": "error", "message": "..." }
```

With `"response_format": "opus"` (and optional `opus_bitrate`) the audio travels as Ogg/Opus instead of PCM
(`400` when the server cannot encode Opus, see `stream_formats`):

- `start` also has `"response_format": "opus"` and `"opus_bitrate": 64`.
- `chunk` events keep their progress fields but carry no `pcm16_b64`.
- the audio comes in `ogg` events, each holding whole Ogg pages of one logical stream, in order; joined they are the
  same Ogg/Opus stream `/v1/audio/speech` sends (first event: the OpusHead and OpusTags pages with the first audio):

```json
{ "type": "ogg", "job_id": "job_...", "pages": 7, "ogg_opus_b64": "T2dnUwAC..." }
```

- `done` comes after the last `ogg` event (the one with the end-of-stream page); a failed or cancelled job ends with
  `error` instead, and its Ogg stream has no end-of-stream page.

### `POST /v1/audio/speech`

Purpose:

- OpenAI-compatible speech endpoint for TTS clients (Open WebUI, OpenAI SDKs)

Content type:

- request: `application/json`

Behavior:

- `stream=false` with `response_format="wav"`: returns `audio/wav`
- `stream=false` with `response_format="mp3"`: returns `audio/mpeg`
- `stream=false` with `response_format="opus"`: returns `audio/ogg` (Ogg/Opus, 64 kbit/s by default)
- a client that disconnects before the end cancels its job, with and without streaming. A job that should go on without
  the connection belongs to `POST /v1/jobs`.
- `stream=true`: returns raw `audio/pcm` chunks; with `response_format="opus"` an Ogg/Opus stream (below)
- streaming PCM is mono, signed 16-bit little-endian. It is 24 kHz on OmniVoice, Ming and Phonon (Ming resamples its
  44.1 kHz output per stream), but 44.1 kHz on the Audio8 engines by default: the stream has no header, so read
  `sample_rate` from `GET /api/v1/capabilities`, or set `audio8_output_sample_rate=24000`

Ogg/Opus stream (`stream=true`, `response_format="opus"`, `opus_bitrate` 64 | 96 | 128, default 64):

- `Content-Type: audio/ogg; codecs=opus`, headers `X-Opus-Bitrate` (the kbit/s used), `Cache-Control: no-cache`,
  `X-Accel-Buffering: no`. `400` when the server cannot encode Opus (`stream_formats` in `GET /v1/models` then lacks
  `opus`); the client should ask for `pcm` then.
- one Ogg logical stream (RFC 7845): page 1 OpusHead (mono, pre-skip, input rate = the engine rate when libopus takes
  it, else 48000), page 2 OpusTags, then one 20 ms Opus packet per page, each sent as soon as it is encoded. The
  headers go out with the first audio.
- a clean end is the page with the end-of-stream flag (its granule trims the padding); a failed or cancelled job ends
  the body without that page. A client that disconnects cancels the job.
- encoded in process by PyAV (libopus) when installed; otherwise by an ffmpeg child process, which holds about 40 ms
  of audio back until more audio or the end arrives.

OpenAI-client tolerance:

- `model`: exact supported model ids (case-insensitive) are used as-is; OpenAI aliases (`tts-1`, `tts-1-hd`, `gpt-4o-mini-tts`, ...) and unknown ids fall back to the active model
- `voice`: resolved case-insensitively against built-in voices and saved voice profiles (by id or name); standard OpenAI voice names (`alloy`, `echo`, `fable`, ...) fall back to the default voice; anything else returns `404`
- a resolved custom voice profile automatically routes the request to the active engine's `...-Base` (voice clone) alias (`k2-fsa/OmniVoice-Base`, `inclusionAI/Ming-3.0-tts-0.5B-Base` while Ming runs, `<Audio8 repo>-Base` while an Audio8 engine runs)
- the `Authorization: Bearer ...` header sent by OpenAI clients is accepted and ignored (the endpoint stays public, like all synthesis endpoints)
- `text_optimization` (top level via `extra_body`, or `metadata.text_optimization`) is honoured; when it ran, the response has an `X-Text-Optimization` header
- the Ming delivery controls (`emotion`, `speaking_rate`, `pitch`, `volume`, `reference_mode`) are honoured the same way (top level via `extra_body`, or `metadata.<field>`); OpenAI's own `instructions` field is Ming's free-form instruction

Example:

```powershell
Invoke-WebRequest `
  -Uri http://127.0.0.1:8091/v1/audio/speech `
  -Method POST `
  -ContentType 'application/json' `
  -Body '{"input":"Hallo Welt.","model":"k2-fsa/OmniVoice-AutoVoice","response_format":"wav"}' `
  -OutFile out.wav
```

### `POST /v1/jobs`

Purpose:

- submits a synthesis job and returns immediately
- admin job routes can inspect the job and download completed audio
- fetch the result within 285 s after the job ended; at 5 minutes the job and its audio are gone (`404`)

Content type:

- `application/json`

Response:

```json
{
  "job_id": "job_1770000000_0000",
  "status": "queued",
  "queue_position": 0,
  "eta_ms": 0
}
```

### `POST /api/v1/text/optimize`

Purpose:

- dry run of `text_optimization="deterministic"`: returns the spoken text and the
  sentences a synthesis request would render, without synthesizing
- same API-key gate as the synthesis routes; `max_input_chars` applies (`413`)
- `table_speech` (`off` | `announce` | `narrate`, omitted = the admin default
  `table_speech_default`) previews tables and code blocks as synthesis speaks them;
  `narrate` calls the vLLM here as well

Request:

```json
{ "input": "Am 24.09.2026 um 14:30 Uhr kostet es 29,90 €.", "language": "Deutsch", "stage": "final", "table_speech": "announce" }
```

`stage` is `final` (default, what synthesis uses) or `floor`. `floor` keeps bare
German four-digit numbers and determiner-bound ordinals in digits; it exists for
an LLM rewrite step and is not used for synthesis.

Response:

```json
{
  "text": "Am vierundzwanzigsten September zweitausendsechsundzwanzig um vierzehn Uhr dreißig kostet es neunundzwanzig Euro und neunzig Cent.",
  "applied_rules": ["date_de_dmy", "time_de_hhmm", "currency_suffix"],
  "language": "de",
  "binding_origin": "request",
  "table_speech": "announce",
  "blocks": [],
  "sentences": ["Am vierundzwanzigsten September ... neunzig Cent."]
}
```

`blocks` lists what `table_speech` did with each table or code block (see "Tables and
code"); it is empty with `off` or without blocks.

`binding_origin` is one of:

- `request`: explicit de/en/uk request language
- `text_writing`: bound to Ukrainian from the text's writing (`Auto` / no language)
- `chunk_notation`: bound from German/English notation (`Auto` / no language)
- `text_words`: bound from German/English function words (`Auto` / no language)
- `none`: nothing bound, text unchanged
- `other_language`: `Auto` text written in another language or script, unchanged
- `unsupported_language`: explicit non-de/en/uk language, unchanged

  For these three the prose stays unchanged, but with `table_speech` `announce` or
  `narrate` its tables and code blocks are still replaced: announcements in English,
  narrations in the table's language without language rules.
- `timeout`: the rule passes exceeded their 5 s budget, the raw text is spoken
- `error`: a rule raised, the raw text is spoken (the job's `text_optimization`
  also carries `error`)
- `tags_unprotected`: no free placeholder for the inline tags, unchanged

`applied_rules` uses the Genesis3 rule names. The dry run applies the same checks as
synthesis: empty input, or input that optimizes to nothing, returns `400`.

## Admin API

All protected endpoints in this section require a valid admin session cookie.

### `POST /api/admin/auth/login`

Purpose:

- creates an admin browser session

Request:

```json
{
  "username": "admin",
  "password": "admin"
}
```

Response:

```json
{
  "username": "admin",
  "must_change_password": true
}
```

### `POST /api/admin/auth/change-password`

Purpose:

- changes the current admin password and refreshes the session

Request:

```json
{
  "current_password": "admin",
  "new_password": "new-password"
}
```

### `GET /api/admin/auth/whoami`

Purpose:

- returns the current admin username and password-change state

### `POST /api/admin/auth/logout`

Purpose:

- clears the current browser session

### `GET /api/admin/api-keys`

Purpose:

- returns metadata for admin-managed client API keys; `usage.last_used_at` is the day of the last use (`2026-12-28`, time
  zone of the server) or `null`, never the time

### `POST /api/admin/api-keys`

Purpose:

- creates a client API key for public synthesis callers
- returns the plaintext token exactly once

Request:

```json
{
  "alias": "local-client"
}
```

Response:

```json
{
  "id": "key_abc123",
  "alias": "local-client",
  "created_at": "2026-05-21T00:10:00Z",
  "token": "omnivoice_tts_xxxxxxxxxxxxxxxxxxxxxxxx"
}
```

### `DELETE /api/admin/api-keys/{key_id}`

Purpose:

- deletes a client API key

### `GET /api/admin/settings`

Purpose:

- returns current runtime settings

Response fields include:

- model directory, active/default model, default voice
- `loaded_models` (default first, with each entry's overrides), `model_override_fields` (the keys an entry may set) and
  the read-only `model_states`: per loaded model `state` (`unloaded` | `loading` | `ready` | `failed`), `loaded`,
  `default`, `device`, `torch_dtype` (the dtype it really loaded in), `torch_dtype_note` (why that differs from the
  setting), `attention_backend`, `vram_mb` (CUDA memory its weights took at load), `load_ms`, `error`
- Whisper/vLLM URLs used by transcription and WER benchmarks
- queue and batching settings
- runtime backend, device, dtype, attention implementation, compile flags
- `enable_flashinfer` and the read-only `attention_backend` / `attention_backend_note`: the
  attention the resident model really runs (`sdpa`, `flex_attention`, `flashinfer`) and why it
  differs from the settings (for example FlashInfer requested on Windows)
- generation defaults such as `num_step`, `guidance_scale`, temperatures, and chunking controls
- `text_optimization_default` (`off` | `deterministic`)
- `table_speech_default` (`off` | `announce` | `narrate`)
- `runtime_backend` (active engine), `runtime_backend_env` (set when `OMNIVOICE_TTS_RUNTIME_BACKEND`
  pins the engine at startup) and `runtime_backend_pending` (target of a running live switch)
- Ming engine settings: `ming_model_id`, `ming_model_dir`, `ming_max_slots` (1-64, rows decoded at
  once), `ming_cuda_graphs`, `ming_output_sample_rate` (24000 | 44100), `ming_first_chunk_latents`
  (1-8, 80 ms each, first chunk of a sentence), `ming_max_chunk_latents` (1-32, later chunks). They
  apply when Ming loads (engine switch, model reload or restart).
- `output_sample_rate`: the rate of the active engine, or of the target engine during a switch
- Audio8 settings, read when an Audio8 engine loads. All four engines: `audio8_output_sample_rate` (24000 | 44100),
  `audio8_fragment_max_chars` (24-400, default 200, longest text piece rendered in one go; it is lowered automatically
  for long reference clips), `audio8_temperature` (above 0 to 2, default 0.8), `audio8_top_p` (above 0 to 1, default
  0.95), `audio8_top_k` (1-1024, default 50). GPU engines: `audio8_max_slots` (1-64), `audio8_cuda_graphs`,
  `audio8_first_chunk_frames` (1-12, default 4), `audio8_chunk_frames` (1-32, default 12), each kept per engine. CPU
  engine: `audio8_onnx_workers` (1-16, default 2), `audio8_onnx_threads` (0-64, 0 = automatic),
  `audio8_onnx_first_chunk_frames` (1-32, default 6), `audio8_onnx_chunk_frames` (1-64, default 8).

### `PUT /api/admin/settings`

Purpose:

- validates and persists runtime settings
- updates in-memory settings used by the running server

Persistence:

- writes `data/runtime_settings.json`

Common request fields:

```json
{
  "loaded_models": [
    {"id": "k2-fsa/OmniVoice-Base"},
    {"id": "local/Custom-My-FT", "preferred_device": "cuda:1", "torch_dtype": "float16"}
  ],
  "default_model": "k2-fsa/OmniVoice-Base",
  "default_voice": "Sonja",
  "model_directory": "X:\\dev\\G3_OmniVoice\\models",
  "allow_model_downloads": true,
  "preferred_device": "cuda:0",
  "attention_implementation": "sdpa",
  "enable_flashinfer": false,
  "torch_dtype": "bfloat16",
  "compile_model": true,
  "compile_cudagraphs": false,
  "cudagraph_skip_dynamic_graphs": true,
  "cuda_memory_trim_after_batch": true,
  "warmup_on_startup": true,
  "max_parallel_requests": 8,
  "max_batch_size": 8,
  "batch_wait_ms": 0,
  "vram_budget_mb": 7000,
  "max_input_chars": 25000,
  "sentence_chunking": true,
  "stream_chunk_ms": 140,
  "stream_prebuffer_ms": 0,
  "num_step": 18,
  "guidance_scale": 2.0,
  "t_shift": 0.1,
  "position_temperature": 5.0,
  "class_temperature": 0.0,
  "audio_chunk_duration": 30.1,
  "audio_chunk_threshold": 30.0,
  "denoise": true,
  "preprocess_prompt": true,
  "postprocess_output": true,
  "whisper_base_url": "http://127.0.0.1:7861",
  "vllm_base_url": "http://192.168.20.126:8000",
  "vllm_model": "",
  "wer_concurrency": 4,
  "wer_transcription_concurrency": 16,
  "text_optimization_default": "off",
  "table_speech_default": "off"
}
```

`loaded_models` replaces the whole list (at least one entry; ids from the catalog `GET /api/admin/models` lists, plus
promoted `local/...`; one entry per checkpoint; known override keys with valid values; `default_model` one of them),
else `400`; a refused PUT changes nothing, not even the fields it sent that were valid. On another engine than
OmniVoice neither the list nor an entry's overrides can change (`409`). A model whose precision is `bfloat16` or `fp8`
on a card without bf16 (compute capability below 8.0, e.g. the RTX 2070 SUPER) loads in `float16` with a log line;
`GET /api/admin/runtime/devices` reports each card's `compute_capability`. Saving applies it in the background: added
models load, removed ones are released (only their memory: their clone prompts, their device's CUDA cache), and an
entry whose overrides changed loads again; untouched entries keep serving. `model_states` shows the progress. A PUT
with only `default_model` (older admin pages) makes a loaded model the default; a catalog model that is not loaded
takes the place of the default entry.

`text_optimization_default` applies to public synthesis requests that do not send
`text_optimization` themselves (env: `OMNIVOICE_TTS_TEXT_OPTIMIZATION_DEFAULT`).
`table_speech_default` does the same for `table_speech` (env:
`OMNIVOICE_TTS_TABLE_SPEECH_DEFAULT`, default `off`); it only acts on requests whose
text optimization is `deterministic`, and `narrate` uses `vllm_base_url` / `vllm_model`.
Benchmark, WER and finetune jobs ignore both.

`vllm_model` empty or `"auto"` (default) = always the model that is loaded at `vllm_base_url` right now, the first of
its `/v1/models`. It is asked again for every speech request that reads a table aloud and every time sentences are
written, so a model change there needs no change here. A picked name counts while that server lists it; otherwise the
loaded model is used. When the list does not come in time (2 s before the first audio), the last known model counts.

`runtime_backend` (`omnivoice` | `ming` | `audio8_realistic` | `audio8_preview` | `audio8_mini` | `audio8_onnx` |
`phonon` | `mock`) different from the active engine
starts a live engine switch after the other fields are saved (same as
`POST /api/admin/runtime/backend` with `wait=false`); an unavailable engine is rejected with `400`
before anything is applied. While a switch runs, the PUT returns `409`. The engine alias of a
non-OmniVoice engine is never written to `runtime_settings.json` as `active_model`, so the next
OmniVoice start keeps its own default model.

Values that differ per engine (`max_parallel_requests`, `max_batch_size`, `batch_wait_ms`,
`vram_budget_mb`, `stream_chunk_ms`, `stream_prebuffer_ms`, `preferred_device`) are kept per engine
in `engine_profiles` in `data/runtime_settings.json` (not part of this API; the flat keys stay the
active engine's values). A PUT stores them under the active engine. A PUT that also changes
`runtime_backend` stores the ones it sends under the target engine, so they apply after the switch
and the running engine keeps its own until then; the response still shows the running engine's.

### `GET /api/admin/runtime/engines`

Purpose:

- lists every engine with its install state and the progress of the running (or last) live switch

Response:

```json
{
  "active": "omnivoice",
  "env_override": null,
  "engines": [
    {
      "id": "ming",
      "label": "Ming-3.0-tts 0.5B",
      "active": false,
      "installed": true,
      "model_present": true,
      "available": true,
      "downloadable": false,
      "loaded": false,
      "status": "ready",
      "detail": null,
      "model_id": "inclusionAI/Ming-3.0-tts-0.5B",
      "model_dir": "X:\\dev\\G3_OmniVoice\\models\\Ming-3.0-tts-0.5b",
      "uses_voice_profiles": true,
      "native_streaming": true,
      "test_only": false,
      "settings_fields": ["default_voice", "preferred_device", "max_parallel_requests", "ming_max_slots"],
      "license": "MIT",
      "license_restricted": false,
      "cpu_only": false,
      "approx_size_gb": 3.0
    }
  ],
  "switch": { "state": "idle", "drained_jobs": 0, "cancelled_jobs": 0, "requeued_jobs": 0 },
  "server_settings_fields": ["whisper_base_url", "vllm_base_url", "queue_limit", "max_input_chars"]
}
```

`status` is `active`, `ready`, `downloadable` (OmniVoice with downloads allowed: it fetches its
weights when it loads), `downloading`, `missing_package` (install `backend[ming]` / `ptts`) or
`missing_model` (`detail` says how to get the weights). `available` means a switch can start now;
a missing Ming model cannot be switched to. `downloadable` means
`POST /api/admin/models/download` can fetch the weights: OmniVoice with downloads allowed or while
its weights are missing, Ming and the Audio8 engines while their model is missing, never Phonon (gated repository,
CC-BY-NC-4.0, a manual download).
`license` is the text to show for the checkpoint, and `license_restricted` is `true` when it limits use (`audio8_mini`:
commercial use only below US$2M annual revenue; `phonon`: non-commercial). `cpu_only` is `true` on `audio8_onnx` and
`phonon`, and `approx_size_gb` is the download size. An Audio8 model counts as present only when all of its weight files exist.
A running download sets `downloadable` and `available` to `false`, a failed one shows in `detail`.
`loaded` is read from the engine and only ever `true` on the active one.
`settings_fields` lists the `PUT /api/admin/settings` fields that engine reads,
`server_settings_fields` those of the whole service. `switch.state` is `idle`, `draining`,
`unloading`, `loading`, `ready` or `failed` (`error` says why; the old engine stays active).

### `POST /api/admin/runtime/backend`

Purpose:

- switches the TTS engine without a process restart and saves the choice

Request:

```json
{ "backend": "ming", "wait": false, "drain_timeout_s": 120 }
```

Sequence:

1. new public synthesis requests wait; queued jobs are held back from the old engine
2. running jobs finish on the old engine; after `drain_timeout_s` they are cancelled
3. the queue worker stops, the old engine unloads and CUDA memory is released
4. the settings the old engine rewrote (model list, default model, built-in voices) get their
   OmniVoice values back, the old engine's per-engine values go to its profile and the new engine's
   are applied, the new engine is built and bound to the queue. Without a profile yet Ming starts
   from the values of the `Ming 24GB VRAM` tier except `ming_output_sample_rate`, which keeps its
   current value, so clients of a 44100 host get the same rate; the others keep the current values.
   The startup does the same for the engine that is saved or pinned by
   `OMNIVOICE_TTS_RUNTIME_BACKEND` (keys the environment sets explicitly keep their env value). A
   top-level `preferred_device` edited in the file wins over the profile of the engine the
   file was saved under; when it differs from that profile, the other engines' profiles take it too.
5. the held jobs go back to the front of the queue, the worker restarts and the new engine
   loads its model (`switch.message` "Modell wird geladen.")

Response: the engine list above. `wait=true` answers when the switch (including the model load)
is done. `400`: unknown or unavailable engine; `409`: a switch or a finetune run is active.
The new engine uses `preferred_device` (GPU select) like OmniVoice.

### `POST /api/admin/text/optimize`

Admin-session twin of `POST /api/v1/text/optimize` (same body and response), used by
the "Text-Vorschau" button in Quick Synthesis.

### `GET /api/admin/runtime/devices`

Purpose:

- lists selectable runtime devices
- includes CPU plus available CUDA devices
- marks the configured device as selected

### `GET /api/admin/settings/presets`

Purpose:

- lists saved settings presets

Query params:

- `engine` (optional): only the presets of this engine

Response:

```json
{
  "presets": [
    {
      "name": "Fast fp8",
      "engine": "omnivoice",
      "values": { "torch_dtype": "fp8", "num_step": 8 },
      "created_at": "2026-05-21T00:00:00Z"
    }
  ]
}
```

`engine` is derived, never stored: `values.runtime_backend` when set, else `ming` when a `ming_*`
key is present, `audio8_onnx` when an `audio8_onnx_*` key is present, `audio8_realistic` when another `audio8_*` key is
present, else `omnivoice`.

### `PUT /api/admin/settings/presets/{name}`

Purpose:

- saves a named settings preset

Persistence:

- writes `data/settings_presets.json`

Request:

```json
{
  "values": {
    "torch_dtype": "bfloat16",
    "num_step": 16,
    "guidance_scale": 1.25
  }
}
```

### `DELETE /api/admin/settings/presets/{name}`

Purpose:

- deletes a saved settings preset

Response:

```json
{ "ok": true }
```

### `GET /api/admin/snapshot`

Purpose:

- returns current dashboard state

Response content includes:

- overview metrics
- runtime settings
- model list (`models`, every alias) and `selectable_models` (what the admin can pick)
- voice list
- recent jobs
- current/recent batches
- runtime and queue status

### `GET /api/admin/dashboard/stream`

Purpose:

- streams dashboard snapshots as Server-Sent Events

Response media type:

- `text/event-stream`

Event example:

```text
event: dashboard.snapshot
data: { ...snapshot... }
```

### `GET /api/admin/models`

Purpose:

- returns local model/cache status for the selected storage root
- lists the selectable models only: the AutoVoice and VoiceDesign aliases are hidden unless one is
  the active model

Query params:

- `storage_path` (optional)

Status values:

- `missing`
- `partial`
- `downloading`
- `ready`
- `error`

### `GET /api/admin/vllm/models`

Purpose:

- asks a vLLM-compatible server for available model ids

Query params:

- `base_url` (optional): defaults to the saved `vllm_base_url`

### `POST /api/admin/models/download`

Purpose:

- starts or resumes the model download of the active engine, or of the one named in `engine`
- `engine` (optional): `ming` fetches its weights into `ming_model_dir` before it is selected,
  `omnivoice` works the same way while another engine runs, `phonon` answers `400` (gated repository,
  CC-BY-NC-4.0, a manual download). `audio8_realistic`, `audio8_preview`, `audio8_mini` and `audio8_onnx` always fetch their
  pinned revision into their own folder below `models/`; a `model` in the request cannot change the repository.
  Progress and errors of a download show on `GET /api/admin/runtime/engines`
- an OmniVoice download also enables `allow_model_downloads`; a Ming download leaves it alone

Request:

```json
{
  "model": "k2-fsa/OmniVoice-AutoVoice",
  "storage_path": "X:\\dev\\G3_OmniVoice\\models"
}
```

### `POST /api/admin/models/delete`

Purpose:

- removes cached model files for a managed model from the selected storage root

Request:

```json
{
  "model": "k2-fsa/OmniVoice-AutoVoice",
  "storage_path": "X:\\dev\\G3_OmniVoice\\models"
}
```

Every OmniVoice alias shares one cache, the base weights. A promoted `local/...` checkpoint has none here and returns
`400`; it is deleted with `DELETE /api/admin/finetune/checkpoints/{id}`, which returns `409` while it is the selected
model.

### `POST /api/admin/models/preload`

Purpose:

- loads a loaded model (one of `loaded_models`; empty = the default) into memory. The model actions never change
  `loaded_models` or the default; a model that is not in `loaded_models` is a `409`.

Request:

```json
{
  "model": "k2-fsa/OmniVoice-Base"
}
```

### `POST /api/admin/models/warmup`

Purpose:

- loads the selected model if needed
- runs a representative warmup generation

Request:

```json
{
  "model": "k2-fsa/OmniVoice-VoiceDesign",
  "task_type": "VoiceDesign",
  "language": "Auto",
  "instructions": "female, young adult, american accent"
}
```

### `POST /api/admin/models/unload`

Purpose:

- releases the named loaded model (empty = the default) and trims its device's caches; the other models keep serving.
  It stays in `loaded_models`, so its next request loads it again.

### `POST /api/admin/models/reload`

Purpose:

- unloads and loads the named loaded model again (only that one)

### `POST /api/admin/runtime/free-memory`

Purpose:

- clears prompt cache
- runs Python GC
- resets compile cache where supported
- trims CUDA cache/reserved memory

Response fields:

- `ok`
- `message`
- `memory_before_mb`
- `memory_after_mb`
- `memory_total_mb`
- `released_mb`

### `GET /api/admin/jobs`

Purpose:

- lists current in-memory jobs

Notes:

- jobs are not persisted across restart
- terminal jobs are gone at most 5 minutes after they ended. While debug recording is on they stay up to
  `retention_days` (default 7) and `max_retained_jobs` (default 500)

### `GET /api/admin/jobs/{job_id}`

Purpose:

- returns in-memory job detail
- `input_preview` is the raw input; `text_optimization` (with `spoken_text`) is set
  when the job ran with text optimization

### `GET /api/admin/jobs/{job_id}/audio`

Purpose:

- returns completed job audio

Query params:

- `format=mp3`: returns `audio/mpeg`
- `format=opus`: returns `audio/ogg` (Ogg/Opus, 64 kbit/s; `opus_bitrate=64|96|128` picks the rate)
- omitted or any other value: returns `audio/wav`

Notes:

- completed audio is kept in memory only
- it is not written under `data/`
- it can be fetched for 285 s after the job ended; at 5 minutes the job is gone and the answer is `404 Job not found`
  (later while debug recording is on)
- retained audio is capped at `max_retained_audio_mb` (default 256 MB, env
  `OMNIVOICE_TTS_MAX_RETAINED_AUDIO_MB`, `0` = unlimited). Above the cap the least
  recently used finished jobs (completion or last download) lose their audio. The
  job record stays in the job list. The newest job and jobs finished less than
  60 s ago always keep their audio.
- `404 Audio not ready`: the job has no audio yet (queued, running, failed)
- `410 Gone`: the audio was dropped by the byte cap; synthesize again

### `GET /v1/jobs/{job_id}/audio`

Purpose:

- public compatibility route for downloading completed public job audio
- supports the same `format=mp3` / `format=opus` query param as the admin job audio route
- same retention rules and `404` / `410` responses as the admin job audio route

### `DELETE /api/admin/jobs/{job_id}`

Purpose:

- cancels queued/active jobs
- removes completed jobs from memory

### `GET /api/admin/voices`

Purpose:

- lists built-in and saved voice profiles with admin details

### `POST /api/admin/voices`

Purpose:

- creates a custom OmniVoice clone profile
- requires explicit consent and exact reference text

Content type:

- `multipart/form-data`

Form fields:

| Field | Required | Description |
| --- | --- | --- |
| `audio_sample` | yes | source audio file |
| `name` | yes | display name |
| `consent` | yes | must be `true` |
| `ref_text` | yes | exact spoken text for OmniVoice clone prompting |

Persistence:

- normalized audio is stored as `data/voices/<voice_id>.wav`
- metadata is stored in `data/voice_profiles.json`

### `PATCH /api/admin/voices/{voice_id}`

Purpose:

- renames a voice profile and/or sets its best seed for one engine

Request (every field optional):

```json
{ "name": "SonjaV3", "seed": 41, "engine": "ming" }
```

| Field | Description |
| --- | --- |
| `name` | new display name (not empty) |
| `seed` | best seed `0..2147483647`; `null` clears it |
| `engine` | engine the seed belongs to: `omnivoice` (default when omitted), `ming`, `audio8_realistic`, `audio8_preview`, `audio8_mini`, `audio8_onnx` or `phonon`; anything else is `400` |

Behavior:

- seeds are per engine: a request without a seed (and a WER run without a seed) uses the voice's seed for the
  engine that is active at that moment, read live after an engine switch (`mock` uses the OmniVoice seed); a
  queued job held through an engine switch resolves the voice seed and `default_seed` again for the new engine.
  An explicit `seed` stays in effect.
- a speech request may send `default_seed` (`0..2147483647`, else `422`). See [Speech Request Shape](#speech-request-shape)
  for the full seed order and engine defaults. Genesis3 sends its "Standard-Seed" as `default_seed`. A seed typed into
  a workflow node goes in `seed` and takes precedence over the voice's seed (owner 21.12.2026).
- `seed` in the response is the OmniVoice seed (unchanged for older clients); `engine_seeds` lists every engine's
  seed, OmniVoice included, e.g. `{"omnivoice": 9301, "ming": 41}`; `GET /api/admin/voices` returns both fields
- A profile's `engine_seeds["phonon"]` can be stored while a profile-capable engine is active. The server hides
  saved profiles while Phonon is active, including before requeueing jobs during a switch. Phonon accepts `seed`
  and falls back to `default_seed` for its built-in voices.
- shipped presets may carry `engine_seeds` in `voice_presets/presets.json`; each engine's value is filled once into
  an existing preset voice that has no seed for that engine (operator values are never overwritten, cleared ones stay
  cleared, and a later shipped value for an engine that was already filled is not applied)

### `DELETE /api/admin/voices/{voice_id}`

Purpose:

- deletes a saved custom voice profile

Persistence:

- deletes `data/voices/<voice_id>.wav` and rewrites `data/voice_profiles.json`
- removes the profile from the in-memory voice map

### `GET /api/admin/voices/{voice_id}/audio`

Purpose:

- returns the saved normalized WAV sample for a voice profile

### `POST /api/admin/voices/transcribe`

Purpose:

- forwards an uploaded sample to the configured Whisper server
- helps the operator fill `ref_text` for voice cloning

Content type:

- `multipart/form-data`

Form fields:

- `file` (required)

Response:

```json
{
  "transcription": "Das ist die Referenz."
}
```

Persistence:

- response is not stored by this endpoint

### `POST /api/admin/benchmarks/runs`

Purpose:

- creates a traffic or iteration benchmark run

Request:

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

Behavior:

- `mode=traffic` creates random user-like arrivals over the time window
- `mode=iterations` uses `iterations`, `warmup_iterations`, and `parallel_requests`
- results include TTFA, queue wait, wall time, realtime, and success/failure metrics
- benchmark runs are stored in memory only
- 5 minutes after the end of a run `text_preview` is `null` and an `error_message` of a single request is replaced by a
  fixed text; the numbers stay (longer while debug recording is on)

### `GET /api/admin/benchmarks/runs`

Purpose:

- lists in-memory benchmark runs

### `POST /api/admin/wer-benchmarks/runs`

Purpose:

- generates reference sentences with vLLM
- synthesizes them with the active engine (OmniVoice, Ming, Audio8 or Phonon)
- transcribes the audio with the configured Whisper server
- computes word error rate and optional seed leaderboard

Request:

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

- vLLM generates sentence pools in chunks of 4 sentences, with real umlauts and ß (the engines read `fuer` literally)
- a chunk that adds no new sentence is retried up to 3 times in a row; after that a fixed template pool fills the
  rest, and the run reports how many sentences came from it as `fallback_sentence_count` (also on a cache hit)
- identical sentence-generation inputs reuse the in-memory sentence cache
- Whisper transcriptions are batched by `transcription_concurrency`
- WER normalization tolerates common German spelling variants, number words vs digits, and joined/split compounds
- WER normalization gives times, prices, units and ordinals one form before scoring: `14 Uhr 35` = `14:35 Uhr` =
  `14.35 Uhr`, `24 Euro und 50 Cent` = `24,50 €`, `kg` = `Kilogramm`, `am ersten` = `am 1.`, `12.500` = `12500`;
  misread numbers (`899` vs `809`) still count as errors
- WER runs, generated source text, transcripts, and sentence cache are in-memory only
- 5 minutes after the end of a run `source_text` is empty, `transcript`, `normalized_source` and `normalized_transcript`
  are `null` and an `error_message` of a single sample is replaced by a fixed text; the numbers and the leaderboard stay.
  The sentence cache is dropped 5 minutes after its last use (both longer while debug recording is on). The audio of a
  sample follows the rule for jobs, also while the run goes on.
- a run records the engine it runs on (`engine` in the response, the active engine at its start) and the voice
  profile it renders with (`resolved_voice`: its `voice`, else the default voice at its start, `null` without a
  profile); without a benchmark seed it tries that voice's best seed for the engine. WER results and the seed
  leaderboard report the seed resolved on the synthesis job (including `default_seed` when used). `null` on a
  completed synthesis means the engine handled its own fallback.
- an engine switch while the run still renders stops it with status `failed` and an `error_message` naming both
  engines, so one leaderboard never mixes two engines' results (the TTS wave that saw the switch is dropped); a
  switch during the Whisper pass after the last TTS wave does not stop it

Response summary shape:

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

### `GET /api/admin/wer-benchmarks/runs`

Purpose:

- lists in-memory WER benchmark runs

### `GET /api/admin/debug`, `PUT /api/admin/debug`

The debug recording of this server (shared G3 module `g3_debug.py`), off by default.

```json
{"on": true, "until": 1800003600, "records": "the texts to speak and reference transcripts, sender (IP address), ..."}
```

- `PUT` body: `{"on": true, "hours": 1}` with `hours` 1 (default), 8, 24 or `null` (until switched off), or `{"on": false}`.
  Another `PUT` sets the time anew. Both answer with the state above.
- `until`: Unix seconds; `null` while `on` is `true` means until switched off. `records` says what is recorded.
- On: requests, with texts and IP addresses, go to `data/debug.log` (JSON lines, mode 0600, 20 MB and one older file), and
  the 5-minute limit rests. The switch survives a restart.
- Off, or its end: `data/debug.log`, `data/debug.log.1` and `data/debug.json` are deleted, and what is older than
  5 minutes leaves the memory.
- `422`: any other body. `500` with a text in `detail`: the state could not be saved, or a file could not be deleted.

### `GET /api/admin/ports`, `PUT /api/admin/ports`

The ports of this server (shared G3 module `g3_tls.py`, schema 1), `Cache-Control: no-store`. Admin login as for the
other admin routes; a `PUT` from another site is refused with `403`.

```json
{"schema": 1, "http": {"host": "0.0.0.0", "port": 8091},
 "https": {"enabled": true, "port": 18800, "saved_port": 18800, "default_port": 18091, "error": null}}
```

- `enabled` and `error` are those of `GET /v1/tls`: only with `enabled: true` can the HTTPS port be used. `port` is the
  port in use or, with an error, the one being tried. `saved_port` is the one saved by `PUT`, else `null`; `default_port`
  applies without it (`G3_TLS_PORT` or HTTP port + 10000). All three are `null` while HTTPS is switched off or its
  settings are wrong.
- `PUT` body: `{"https_port": 18800}` changes the HTTPS port while the server runs, `{"https_port": null}` goes back to
  the default. Both answer with the state above once the new port answers and is saved. The old port then takes no new
  connections; requests that are running there are completed, also this one if it came over the old port. The same port
  again changes nothing (`200`). Certificate and CA stay the same.
- Allowed are whole numbers from 1024 to 65535 except the HTTP port, 9090 and 9091. The HTTP port cannot be changed here.
- Errors leave everything as it was: `{"code": "...", "detail": "<sentence>"}` with `400` `invalid_port`, `409`
  `port_in_use`, `409` `https_off` (HTTPS is switched off or did not start) or `500` `not_saved`.

## Runtime Notes

- OmniVoice aliases share one underlying `k2-fsa/OmniVoice` checkpoint.
- `CustomVoice` calls `model.generate(text=[...], language=[...])`.
- `VoiceDesign` calls `model.generate(..., instruct=[...])`.
- `Base` clone mode calls `model.generate(..., voice_clone_prompt=[...])`.
- Saved clone voices require explicit consent and `ref_text`.
- Non-streaming output can be returned as WAV, MP3 or Ogg/Opus (64 kbit/s by default, needs `libopus` in ffmpeg).
- MP3 export uses FFmpeg. The app first checks `ffmpeg` on `PATH`, then falls back to the bundled `imageio-ffmpeg` package.
- OmniVoice streaming is simulated by emitting PCM chunks after sentence/batch completion; Ming, Audio8 and
  Phonon stream natively (each chunk is sent the moment it is generated).
- Ming (`runtime_backend=ming`) batches continuously: requests join the running decode loop at the
  next 80 ms step, so a new stream does not wait for a running batch to finish. The Audio8 GPU engines work the same way.
- A first-audio fast path schedules the first sentence of streaming requests before larger follow-up batches.
- `fp8` uses `transformers.FineGrainedFP8Config` when the compatible `kernels` package is installed.
- On Windows, the unsupported DeepGEMM Hub lookup is disabled so fp8 uses the finegrained-fp8 Triton fallback without repeated Hub retries.

## Status Codes

Common responses:

| Code | Meaning |
| --- | --- |
| `200` | request accepted or completed |
| `400` | invalid request, unsupported model, missing consent/ref text |
| `401` | missing or invalid admin session, or missing/invalid client API key |
| `404` | job, voice, audio, model cache, preset, or route not found; `model_not_loaded` for a model that is not in `loaded_models` |
| `409` | synthesis job was cancelled; engine switch already running; finetuning or voice-profile edits while an engine that does not support them is active |
| `429` | queue saturated |
| `500` | synthesis/runtime failure |
