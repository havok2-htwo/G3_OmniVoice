# G3_OmniVoice

Windows-first OmniVoice TTS server using the active G3 control-room shape:

- FastAPI backend for synthesis, queueing, admin auth, stats, settings, model ops, and benchmarks
- React/Vite landing page and private admin panel
- Username/password admin login with httpOnly session cookies
- Admin-managed client API keys for public synthesis endpoints
- OmniVoice runtime adapter for `k2-fsa/OmniVoice` (default engine), plus more engines behind the
  same API: inclusionAI Ming-3.0-tts 0.5B and four Audio8 models (voice cloning from the same profiles, native chunk
  streaming, continuous batching) and Gradium Phonon (CPU); switched live in the admin panel
- Traffic benchmark mode for random user-like arrivals, sentence-count variation, TTFA percentiles, best/worst, and queue timing
- Streaming requests use a first-audio fast path: the first sentence of each active stream is scheduled before larger follow-up batches

## Project Layout

- `API_DOCUMENTATION.md` - endpoint reference, storage notes, and runtime API behavior
- `docs/API.md` - compact endpoint reference with request/response examples
- `backend/` - Python service
- `frontend/` - React/Vite UI
- `tools/` - local operator utilities, including benchmark scripts
- `models/` - default local model directory, ignored by git
- `data/` - runtime settings, admin users/sessions/client API key hashes, voice profiles, certificate and key of the
  optional HTTPS port (`data/tls/`), ignored by git
- `.conda-env/` - project-local Conda environment, ignored by git
- `.conda/` - project-local Conda package/cache state, ignored by git

## Quick Install

Run:

```powershell
.\install.bat
```

That workflow creates or reuses:

- local Conda env `.conda-env`
- local Conda package/cache state `.conda`
- CUDA PyTorch
- editable backend package
- frontend dependencies and `frontend/dist`

The script uses `conda create -p .\.conda-env ...` by default. Override paths
with `OMNIVOICE_TTS_CONDA_ENV_DIR`, `OMNIVOICE_TTS_LOCAL_CONDA_HOME`,
`OMNIVOICE_TTS_CONDA_EXE`, or provide a ready interpreter with
`OMNIVOICE_TTS_PYTHON`.

## Start

```powershell
.\start_server.bat
```

`start_server.bat` also sets `PYTORCH_CUDA_ALLOC_CONF`
(`garbage_collection_threshold:0.8,max_split_size_mb:256`) to keep the CUDA
caching-allocator pool small, lowering idle VRAM and leaving room for other
local models.

To start the backend and the frontend dev server together in their own named
windows:

```powershell
.\start_all.bat
```

Open:

- `http://127.0.0.1:8091/`
- `http://127.0.0.1:8091/admin`

Admin access uses username/password login at `/admin`. On first run the default
login is `admin` / `admin`, and the dashboard requires changing that password
before protected admin actions are available.

## API

- Human reference: `API_DOCUMENTATION.md`
- Interactive docs: `http://127.0.0.1:8091/docs`
- OpenAPI JSON: `http://127.0.0.1:8091/openapi.json`

## Open WebUI / OpenAI-Compatible TTS

The server exposes an OpenAI-compatible TTS surface under `/v1`, in the same
shape the previous G3_TADA3B endpoint used. In Open WebUI
(Admin Settings -> Audio -> TTS):

- TTS Engine: `OpenAI`
- API Base URL: `http://<server-ip>:8091/v1`
- API Key: any value (the endpoint is public; the Bearer header is ignored)
- TTS Model: a loaded model id, or just `tts-1` (OpenAI names mean the default
  model)
- TTS Voice: a built-in voice (`Auto Voice`) or a saved voice profile by name
  or id; standard OpenAI voices like `alloy` map to the default voice (with the
  Base model, the saved default voice profile is cloned)

Open WebUI's model/voice dropdowns are fed by `GET /v1/audio/models`
(`{ "models": [...] }`) and `GET /v1/audio/voices` (`{ "voices": [...] }`).
Selecting a saved custom voice profile automatically routes synthesis through
the `k2-fsa/OmniVoice-Base` voice-clone alias.

Only the server decides which models are loaded (`loaded_models`, admin UI "Served models"; several at once, each
with its own device, precision and other per-model settings). The model lists show only those, default first; a
request for any other model gets `404 model_not_loaded` and nothing is loaded. `k2-fsa/OmniVoice-AutoVoice` and
`k2-fsa/OmniVoice-VoiceDesign` are not listed but keep working: they run on the loaded OmniVoice checkpoint. A
settings file from before this setting serves its old default model unchanged. Details: "Loaded models" in
`API_DOCUMENTATION.md`. `GET /api/v1/capabilities` tells a client what the server offers.

## Docker

The Linux image (`Dockerfile`) builds the frontend, installs the CUDA 13.0 PyTorch stack pinned by
`requirements-lock.txt` plus the `ming`, `phonon` and `audio8` engine extras, and ships FlashInfer (build arg
`ENABLE_FLASHINFER`, default `true`). It ships no model weights. The standalone `docker-compose.yml` runs it as one
GPU container:

```bash
docker compose up -d --build                          # .env is optional (OMNIVOICE_TTS_* settings)
ENABLE_FLASHINFER=false docker compose up -d --build  # image without FlashInfer
```

- Host: Docker Engine + Compose v2 (>= 2.24.0) and the NVIDIA Container Toolkit.
- Port 8091, project `g3-omnivoice`, container `g3-omnivoice`; named volumes for `/app/models` (model weights,
  Hugging Face cache) and `/app/data` (runtime settings, admin users, API key hashes, voice profiles, finetune data).
- The first start downloads `k2-fsa/OmniVoice` (~3 GB) and warms it up, so the healthcheck (`/openapi.json`) allows
  30 minutes. Ming, Audio8 and Phonon weights are downloaded from the admin UI or copied into the models volume.
- HTTPS: put `G3_TLS_ENABLED=1` and `G3_TLS_NAMES=<IP or name of the Docker host>` into `.env` and publish the port with
  the commented `18091:18091` line in `docker-compose.yml` (same number inside and outside, `GET /v1/tls` reports the
  inner one). Before you change the HTTPS port in the admin UI, publish the new one here as well; until then nobody
  outside the container reaches it (the same goes for a firewall). The certificate lives in the `/app/data` volume and
  survives a new container; see [HTTPS access](#https-access).
- Admin login at `/admin` is username/password (default `admin` / `admin`, forced change on first login); client
  API keys are optional (see Notes).
- WER benchmarks call a Whisper server. The compose points `OMNIVOICE_TTS_WHISPER_BASE_URL` at
  `http://host.docker.internal:7861` (a Whisper on the Docker host); set it in `.env` for a separate Whisper.
  The first save in the admin Settings (or an engine switch) writes the URL into `data/runtime_settings.json`;
  after that the saved value wins over `.env`, so change it in the admin Settings.
- The g3_whisper repo has its own compose (project `g3-voice`) that builds this repo from a sibling checkout next
  to Whisper. Use either that stack or this standalone compose, not both: they share the port and container name.

## HTTPS access

Off by default. With `G3_TLS_ENABLED=1` the server also listens on `https://<host>:18091` with the same API, streaming,
admin UI and API keys (TLS 1.2 or newer, HTTP/1.1), from the same process and model. The HTTP port 8091 stays as it is.

| Variable | Meaning |
| --- | --- |
| `G3_TLS_ENABLED` | `1` switches the HTTPS port on |
| `G3_TLS_PORT` | HTTPS port (default HTTP port + 10000, i.e. `18091`); a port changed in the admin UI goes first |
| `G3_TLS_HOST` | listen address (default as for HTTP, `OMNIVOICE_TTS_HOST`) |
| `G3_TLS_NAMES` | IPs and host names clients use, comma-separated, for a new certificate, e.g. `192.0.2.10,tts.example`. Default: this machine's host name and primary IP. Set it when the machine has several networks and always in Docker. Anything that is neither an IP nor a host name is an error |
| `G3_TLS_DIR` | directory of the generated files (default `data/tls`, inside `OMNIVOICE_TTS_DATA_DIR`), writable for the service; in Docker on a volume, else the log warns |
| `G3_TLS_CERT_FILE`, `G3_TLS_KEY_FILE`, `G3_TLS_CA_FILE` | own certificate (with chain), its unencrypted key, and the CA clients should trust (PEM). Nothing is generated then. The CA file is required and holds exactly one root CA (at most 16 KiB) that issued the certificate, directly or through the chain; otherwise HTTPS does not start |

These are environment variables of the server process: set them in the shell before `start_server.bat`, in the systemd
unit (`Environment=` or `EnvironmentFile=`) or in Docker's `.env`. The server does not read `.env` itself. They are not
part of `data/runtime_settings.json` or the presets and take effect at the next start.

- The first start creates a CA of its own and a server certificate for 5 years (`server.key`, `server.pem`, `ca.pem`).
  The CA's key is never written, so nobody can issue further certificates with it. Back up `data/tls` like a password.
- Later starts use the same files. They are never replaced or renewed on their own, also not when a file is missing or
  damaged (HTTPS stays off then), because clients remember the CA. For a new certificate (other names, new term) stop
  the server, delete the directory, start again, and make the clients trust the new one.
- The end date is checked at the start and once a day: from 60 days before the end the log warns once a day. After the
  end `GET /v1/tls` shows `enabled: false` with `certificate_expired`. The port stays open, so clients report the expired
  certificate themselves, and a wrong clock on this machine cuts nobody off.
- The admin UI shows IP, port and URL of both ports and the fingerprint of the CA to copy under **Dashboard**, card **Addresses** (the same place in every G3 service).
- The HTTPS port can be changed under **Settings**, panel **Ports** (`PUT /api/admin/ports`), without a restart and
  without loading models: the new port opens, the choice is saved in `data/tls-port.json` (next to `G3_TLS_DIR`, as
  `<directory>-port.json`), then the old port closes. Requests that are running there, streams too, are completed. If
  the new port is in use or the file cannot be written, everything stays as it was. The certificate stays the same;
  programs need the new port, and Genesis3 may ask about the fingerprint again. "Reset to default" deletes the file. A
  damaged file is reported in the log and ignored. The HTTP port is only shown. Versions before this one ignore the file
  and use `G3_TLS_PORT` again.
- To renew certificates without asking clients again, use an own certificate and keep its CA key outside the service.
- The admin UI shows the state under **Settings**, panel **HTTPS access**, right above **Ports**: port, SHA-256 of the CA (in groups of four;
  copying gives the plain 64 digits, as Genesis3 expects them), names, creation and end date, and what to do when HTTPS
  does not run.
- Clients get port, fingerprints and CA from `GET /v1/tls` (see `API_DOCUMENTATION.md`). The log line
  `[G3_TLS] HTTPS on ...` shows the CA's SHA-256 too: compare it once, the answer over plain HTTP could be forged on the
  way.
- HTTPS opens together with HTTP, i.e. after the models are loaded. When it cannot start (port in use, unreadable
  certificate, mistyped setting), HTTP still runs. The log says `[G3_TLS] ERROR: HTTPS is NOT available`, and
  `GET /v1/tls` shows `enabled: false` with an `error` code. Clients that have used HTTPS before must report that and
  not fall back to HTTP on their own.
- After `port_unavailable`, `listener_stopped`, `certificate_error` and `internal_error` the server tries HTTPS again
  about every 30 s, without a restart and without ever creating a certificate or CA on the way: it uses the certificate
  it has loaded, or the files once they are restored. The log shows the fault and the recovery, not every attempt.
  `config_error` and `cryptography_missing` need a restart.
- Monitor `GET /v1/tls` over HTTP and alert when `enabled` is not `true`. `/health` and systemd stay green when only
  HTTPS is down, and clients without a fallback then lose the service.
- `curl` on Windows (Schannel) refuses the connection in spite of the right `--cacert`, because the CA has no revocation
  list; add `--ssl-no-revoke`.
- Key file rights: on Linux the generated `server.key` is 0600 and set back to it at every start; an own key that every
  user can read gets a warning and is not changed. On Windows the generated key is readable by the service account,
  SYSTEM and Administrators only, but the rights are set once, at its creation, and not checked later; for an own key
  check them yourself.
- Behind a gateway (G3 Bridge, Caddy, nginx) nothing changes: it keeps using the HTTP port. Do not pass `/v1/tls` on, its
  port belongs to this machine and not to the gateway.
- Admin UI: use one of the two addresses per browser. After a login over HTTPS browsers refuse the session cookie of the
  HTTP address on the same host until you log out there.

## Data Retention And Debug Recording

Normally the server keeps details of a single request (text, audio, reference recording, sender) for 5 minutes at most,
in memory only, and writes none of them to disk or to the log. A finished job can be fetched for 285 s. Benchmark runs
keep their numbers, not their texts. Voices, settings, users, keys with their totals and the day of their last use, and
finetune data stay until you delete them.

To look for a fault, switch on **Debug recording** on the Settings tab for 1, 8 or 24 hours or until you switch it off.
Only then does the server write requests, with texts and IP addresses, to `data/debug.log`, and finished jobs stay in
memory up to `retention_days` (default 7) and the limits by number and size. A banner on every admin page says so.
Switching it off, or its end, deletes the recording. The switch survives a restart (`data/debug.json`).

## Frontend Dev

```powershell
cd frontend
npm install
npm run dev -- --port 5181
```

The dev server proxies `/api` and `/v1` to `http://127.0.0.1:8091`.

## Shared Admin UI Files

These files are byte-identical in G3_EMBED, G3_RERANK, G3_WHISPER and G3_OmniVoice (G3 admin UI standard, schema 2).
Never edit them in one repo only: change all four copies identically and check that `sha256sum */frontend/src/<file>`
prints one hash per file.

- `frontend/src/g3-base.css`, `frontend/src/perf.css`: tokens, base look, performance graph styles
- `frontend/src/PerfPanel.tsx`, `frontend/src/ApiKeysPanel.tsx`, `frontend/src/Toasts.tsx`, `frontend/src/usePolling.ts`
- `frontend/src/ServedModelsPanel.tsx` + `frontend/src/served-models.css`: the Models page core (download, delete,
  Loaded/Default, per-model overrides, apply bar) and the header helpers `servedStateBadge` / `servedModelsChip`;
  each repo maps its API into the component's types with a small adapter in repo code
- `frontend/src/TlsPanel.tsx`: the panel "HTTPS access" on the Settings tab
- `frontend/src/PortsPanel.tsx`: the card "Addresses" on the Dashboard tab and the panel "Ports" on the Settings tab
- backend `g3_debug.py`, `g3_gpu.py`, `g3_load.py`, `g3_tls.py` with `tests/test_g3_debug.py` and `tests/test_g3_tls.py`

## Backend Dev

```powershell
& .\.conda-env\python.exe -m pip install -e .\backend[dev]
& .\.conda-env\python.exe -m pytest backend\tests -q -p no:cacheprovider
```

Without the conda env, a plain venv with CPU torch runs the suite too (GPU tests skip):

```powershell
py -V:Astral/CPython3.13.18 -m venv venv
& .\venv\Scripts\python.exe -m pip install torch==2.10.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cpu
& .\venv\Scripts\python.exe -m pip install -e .\backend[dev]
cd backend; & ..\venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider
```

## Operator Tools

Diagnostic benchmark scripts live under `tools\benchmarks`:

```powershell
& .\.conda-env\python.exe .\tools\benchmarks\bench_batchsize.py
```

Engine benchmarks (streaming TTFA, throughput, VRAM, CPU/RAM, German WER) are written up in
`docs/benchmarks/`: [tts-engine-comparison-2026-10.md](docs/benchmarks/tts-engine-comparison-2026-10.md)
compares OmniVoice, Ming-3.0-tts and Gradium Phonon,
[ming-3.0-tts-2026-10.md](docs/benchmarks/ming-3.0-tts-2026-10.md) has the Ming details, and
[audio8-2026-11.md](docs/benchmarks/audio8-2026-11.md) has the four Audio8 engines.

Pinned Windows/CUDA runtime versions are recorded in `docs/RUNTIME_VERSIONS.md`.
In particular, fp8 currently needs `kernels>=0.14.1,<0.15`; `kernels 0.15.1`
breaks `transformers 5.9.0` during `omnivoice` import.

Model downloads are enabled by default: the first start pulls `k2-fsa/OmniVoice`
(~3 GB) into `models\`. To stay offline, place the checkpoint under
`models\OmniVoice` and set:

```powershell
$env:OMNIVOICE_TTS_ALLOW_MODEL_DOWNLOADS = 'false'
```

## Default Runtime Settings

These are the code defaults (`backend/src/omnivoice_tts_server/config.py`). A fresh
install (no `data/runtime_settings.json` yet) starts with them plus the `24GB VRAM`
tier: batch / parallel 4, VRAM budget 5000 MB, batch wait 30 ms (the other tier
values match the defaults). It saves those tier keys to `data/runtime_settings.json`
and logs `startup first start: ... applied the '24GB VRAM' preset`. An explicit
`OMNIVOICE_TTS_<KEY>` env var beats the tier for that key (Docker sets
`OMNIVOICE_TTS_ENABLE_FLASHINFER` that way). Later starts and existing installs keep
their saved values, which take precedence over these defaults.

- Model `k2-fsa/OmniVoice-Base` with default voice `SonjaV2`. The `SonjaV2` (8.2 s,
  the first two sentences of `Sonja`, seed 9305), `SonjaV3` (3.9 s, the first sentence,
  seed 9301) and `Sonja` (14.4 s) clone profiles ship with the server (`backend/src/omnivoice_tts_server/voice_presets/`) and are added to the
  voice store on start when missing; requests without a voice use `SonjaV2`, and
  `Auto Voice` still renders as AutoVoice. A deleted preset is not re-added
  (`data/voice_presets_seeded.json`). A voice profile can carry a best seed per engine
  that applies to requests for that voice without their own seed: `seed` for OmniVoice
  (the shipped values come from the OmniVoice WER seed benchmark), `engine_seeds` for
  Ming, Audio8 and Phonon; the active engine picks its own, `null` means random.
- `bfloat16`, `sdpa` attention with cuDNN first (`sdpa_prefer_cudnn`), packed CFG rows
  (`packed_cfg`), CUDA graph replay for batches of 1-2 sentences (`cuda_graph_max_rows` 2),
  `torch.compile` on, CUDA cache trim when the queue is empty
  (`cuda_memory_trim_after_batch`; `cuda_memory_trim_idle_delay_s` 0), warmup on start
  (one and two rows)
- A streaming request that arrives during a batch gets its first sentence rendered at
  the batch's next diffusion step (`stream_first_preempt`); the running batch's audio
  does not change
- Queue limit 32, 8 active requests, batch size 8, batch wait 0 ms (the window counts
  from the arrival of the oldest request without a batch and ends early when the
  batch is full),
  VRAM budget 7000 MB, max 25000 input chars, stream prebuffer 0 ms
- `num_step` 25, guidance 2.0, duration auto, `t_shift` 0.1, position temp 5.0,
  class temp 0.0, audio chunk 30.1 s / threshold 30 s, denoise + prompt
  preprocessing + output postprocessing on, sentence chunking on
- WER: TTS wave 4, ASR concurrency 16
- Language model (tables read aloud, WER and training sentences): automatic, always the model that is loaded at the vLLM base URL
- Text optimization default `off` (`OMNIVOICE_TTS_TEXT_OPTIMIZATION_DEFAULT`), tables and code
  default `off` (`OMNIVOICE_TTS_TABLE_SPEECH_DEFAULT`)

## Performance

Measured on the RTX 5090 (24GB tier, ~7 s German sentences, seed 9305, other G3
services running; details in `docs/perf-experiments-2026-10-16.md`):

| Voice, batch 4 | before 2026-10-16 evening | now |
| --- | --- | --- |
| SonjaV2 (8.2 s reference) | 0.634 s | 0.385 s |
| Ero2 (long reference) | 0.904 s | 0.609 s |

- `packed_cfg`: one row per item `[conditional | unconditional]` instead of 2B rows
  padded to the longest conditional row. `sdpa_prefer_cudnn`: cuDNN attention instead
  of the mem-efficient kernel (no flash kernel on Windows). Both change the audio by
  floating-point rounding only (listening test and Whisper: no difference); turn them
  off in the admin UI to get the stock numerics back.
- Bit-identical: codec decode overlaps the silence trimming of the previous item, the
  silence trimming is an exact numpy port of pydub, the CUDA trim waits for an empty
  queue, nvidia-smi runs off the event loop.

Measured on the RTX 4090 (Ryzen 9 5900X, `num_step` 25, never-repeated sentences;
details in `docs/perf-experiments-2026-12-15.md`), all bit-identical:

| Batch | before 2026-12-15 | now |
| --- | --- | --- |
| 1 sentence | 529 ms | 171 ms |
| 2 sentences | 599 ms | 385 ms |
| 3-4 sentences | unchanged (GPU-bound) | |

- `cuda_graph_max_rows`: batches up to this size replay the forward from one CUDA graph
  instead of launching ~440 kernels per step; small batches were limited by the
  launcher, not by the GPU. The graph pool takes ~90 MB (1 row) to ~230 MB (2 rows)
  until the next cache trim; server check on the RTX 4090: lone request 519-751 -> 286 ms,
  peak VRAM +56 MB.
- One GPU thread for the engine (cuDNN attention plans are per thread), the warm-up also
  compiles the multi-row graph, and the Windows timer runs at 1 ms so the batch window is
  not stretched by the 15.6 ms tick.
- `cuda_memory_trim_idle_delay_s` (off): keeps the VRAM cache for that many seconds of
  empty queue; saves 60-120 ms on the next batch of 3-4, costs about 550 MB peak VRAM.
- `packed_length_bucket` (off): rounds the row length up so cuDNN plans repeat, 12-15 %
  for single sentences; not bit-identical, try 32 after a listening test.

## Operator Features

- **TTS engines** - `omnivoice` (default), `ming` (inclusionAI Ming-3.0-tts 0.5B, MIT), four Audio8
  engines (see below) and `phonon` (Gradium Phonon, CPU). The admin panel shows each engine's install and model state and
  switches it live: running jobs finish on the old engine, queued and new requests
  go to the new one, clients keep the same endpoints (`POST /api/admin/runtime/backend`, see
  `API_DOCUMENTATION.md` "Runtime backends"). The choice is saved in `data/runtime_settings.json`;
  `OMNIVOICE_TTS_RUNTIME_BACKEND` pins an engine at startup. Ming clones the saved voice profiles
  through `inclusionAI/Ming-3.0-tts-0.5B-Base`, streams every chunk as soon as it is generated and
  keeps the 24 kHz output contract. Install its dependencies with `pip install -e backend[ming]`
  (done by `install.bat`) and its weights with `install.bat -DownloadMing` or the admin panel's
  download button (into `models/Ming-3.0-tts-0.5b`). Ming presets: `Ming 32GB VRAM`, `Ming 24GB VRAM` (RTX 4090/3090),
  `Ming 24+8 VRAM`, `Ming best performance`. Phonon needs `pip install -e backend[phonon]` (the
  `ptts` runtime, done by `install.bat`) and its checkpoint in `models/phonon-40m-multilingual`. The
  checkpoint is gated and CC-BY-NC-4.0 (non-commercial), so it is a manual download, see
  `docs/RUNTIME_VERSIONS.md`. Each engine keeps its own batching, parallelism and device values
  (`engine_profiles` in `data/runtime_settings.json`), so a Ming tier no longer leaks into OmniVoice
  after switching back. Without a profile Ming starts from the `Ming 24GB VRAM` tier.
- **Audio8 engines** - each model is its own engine with its own card in the admin panel, and they clone the saved
  voice profiles. **Check the licence of the model you pick:**

  | Engine | Model | Runs on | Licence |
  | --- | --- | --- | --- |
  | `audio8_realistic` | Audio8 Realistic 0.6B | GPU | Apache-2.0 |
  | `audio8_preview` | Audio8 Preview 0.6B | GPU | Apache-2.0 |
  | `audio8_mini` | Audio8 Preview 0.1B | GPU, needs about 0.8 GB less VRAM | **Audio8 Community License v1.0: commercial use only below US$2M annual revenue** |
  | `audio8_onnx` | Audio8 0.1B ONNX INT8 | CPU | Apache-2.0 |

  Weights: `install.bat -DownloadAudio8` (all four, pinned revisions, about 7 GB) or the download button on the model
  card. Dependencies: `pip install -e backend[audio8]` (done by `install.bat`). The output is 44.1 kHz, also on the raw
  PCM stream, so clients read `sample_rate` from `GET /api/v1/capabilities`, or `audio8_output_sample_rate=24000` keeps
  the 24 kHz contract of the other engines. Requests take `seed`; `language` is accepted and has no effect, because the
  model has no language parameter. Presets: `Audio8 32GB VRAM`, `Audio8 24GB VRAM` and `Audio8 24+8 VRAM`, the same three
  as `Audio8 Preview ...` and `Audio8 Mini ...`, and `Audio8 ONNX CPU`. Nothing is measured on an RTX 3090.
- **Ming reference length** - use 7-15 s. The reference counts against the 512 positions of every
  text piece: 15 s leaves about 15 s of audio per piece, 25 s about 2 s, and 30 s no longer fits
  (the request fails with "Ming prompt too long"). Long texts are not limited by this, they are split
  into pieces. `ming_fragment_max_chars` (default 24) sets the piece size.
- **Ming delivery controls** - cloned voices on Ming take `emotion`, `speaking_rate`, `pitch`,
  `volume` and `reference_mode` (English values or German aliases such as `fröhlich`, `langsam`,
  `laut`), or a free-form `instructions` text. Inline tags like `[Laughter]` or `[Cough]` are
  spelled for the active engine and removed where the engine does not know them. See
  `API_DOCUMENTATION.md` "Delivery controls (Ming)".
- **Settings presets** - read-only built-in GPU tiers (`32GB VRAM`, `24GB VRAM`,
  `24+8 VRAM`; the OmniVoice tiers do not change the engine, the `Ming ...` and
  `Audio8 ...` tiers switch to their engine) plus named runtime/VRAM parameter sets you save, load into the
  settings draft, and delete from the admin panel
  (`GET/PUT/DELETE /api/admin/settings/presets`, saved ones in
  `data/settings_presets.json`). Every preset belongs to an engine (`engine` on the list,
  `?engine=` filters). `24+8 VRAM` picks the 24 GB card as
  `preferred_device`. See `docs/API.md` "Settings Presets".
- **First start** - a fresh install (no `data/runtime_settings.json` yet) starts
  with the `24GB VRAM` tier on top of the defaults below (batch / parallel 4,
  VRAM budget 5000 MB, batch wait 30 ms) and saves those tier keys, so the
  dashboard shows what runs. An explicit `OMNIVOICE_TTS_<KEY>` env var beats the
  tier for that key. Existing installs keep their saved settings.
- **Audiobook chunking controls** - `audio_chunk_threshold` and
  `audio_chunk_duration` accept values up to 3600s, so internal chunking can be
  effectively disabled for continuous prosody on long, single-pass narration.
- **VRAM trim / low idle footprint** - `cuda_memory_trim_after_batch` releases
  the reserved CUDA pool after batches; the trim also runs right after the
  startup warmup, so idle GPU usage stays low (~3-4GB) immediately. The
  per-batch trim skips `gc.collect()` (~215 ms per batch, frees no VRAM); unload
  and the admin free-memory action still run it. A
  `vram_budget_mb` / `max_input_chars` capacity budget derives chunk sizes and a
  per-batch audio-second limit. `vram_budget_mb` is an upper bound for the process:
  the planner counts each batch item's generated speech plus its voice-clone
  reference prompt (~2.7 GB + ~15.5 MB per second, see `capacity.py`).
- **Batching** - measured on the RTX 5090 (bf16, compile, `num_step` 18), Base
  cloning with the 14.4 s `Sonja` prompt runs ~30x realtime at batch 1 and ~35x
  from batch 4 on, flat up to batch 32: every item carries the prompt, so bigger
  batches only add VRAM (3.8 GB at batch 4, 5.0 GB at 8, 7.7 GB at 16) and latency.
  Long sentences (~22 s each) amortise the prompt and reach ~53x. AutoVoice has no
  prompt and keeps scaling: 39x at batch 1, 69x at 4, 84x at 16. The built-in GPU
  tiers therefore use batch 8 (32 GB) and 4 (24 GB), with `batch_wait_ms` 30 so
  concurrent requests actually coalesce.
- **Attention backends** - `attention_implementation` takes `sdpa` (default),
  `flex_attention` or `eager` (both get a mask patch: OmniVoice's bool mask would
  otherwise be added as a +1/+0 bias); `enable_flashinfer` switches to upstream's FlashInfer
  packed attention on Linux (fp16, no `torch.compile`, automatic fallback). The Docker
  image ships FlashInfer and turns it on. `GET /api/admin/settings` reports the
  backend that really runs (`attention_backend`). For details and the 0.1.5 / SDPA /
  flex benchmark, see `docs/RUNTIME_VERSIONS.md`.
- **Experimental fp8 dtype** - selectable in the admin Dtype dropdown
  (`FineGrainedFP8Config`), gated on kernel availability with automatic bf16
  fallback. On Windows, the unsupported DeepGEMM Hub lookup is disabled so fp8
  uses the finegrained-fp8 Triton path without repeated Hub retries.
- **MP3 downloads** - Demo and Admin history/quick synthesis expose completed
  audio as MP3 for easy sharing; export uses system FFmpeg or the bundled
  `imageio-ffmpeg` fallback.
- **Quick Synthesis on phones** - Admin Quick Synthesis streams live audio on phones
  too, including iOS, where every browser uses WebKit. Playback is unlocked by the
  tap on "Stream starten", and "Stoppen" always ends the run at once. If the browser
  still blocks live audio, the run completes and the card shows the MP3 player with
  a note. On iOS 17+, live audio also plays with the ringer switch set to silent.
- **Synthesis language hint** - Demo and Admin Quick Synthesis expose a language
  dropdown (default `Auto`). The labels are mapped to OmniVoice language codes
  server-side, so a fixed choice actually reaches the model instead of silently
  falling back to auto-detection.
- **Text optimization (de/en/uk)** - `"text_optimization": "deterministic"` on any
  synthesis request writes dates, times, numbers, currency, units, phone numbers,
  URLs and Markdown out as spoken words before OmniVoice sees them
  (`24.09.2026 um 14:30 Uhr` -> `vierundzwanzigsten September
  zweitausendsechsundzwanzig um vierzehn Uhr dreißig`, `о 14:30` -> `о
  чотирнадцятій тридцять`) for German, English and Ukrainian. It is a Python port of
  the Genesis3 deterministic TTS pipeline
  (`backend/src/omnivoice_tts_server/text_optimizer/`), checked against golden
  outputs of the TS original; the reference is Genesis3 `main` at `49f33c514`
  (2026-12-08), and `tools/text_optimizer_golden/` regenerates the fixtures after
  a Genesis update. The admin default `text_optimization_default` is
  `off`, so existing clients hear no change; benchmarks and WER runs always stay
  off. The admin Quick Synthesis panel has a mode switch and a text preview
  (`POST /api/v1/text/optimize`).
- **Tables and code (`table_speech`)** - Genesis3's "Tabellen & Code vorlesen" on top of
  the deterministic text optimization: `"announce"` speaks a short announcement for each
  Markdown table and code block instead of reading rows as lists (`Es folgt eine Tabelle
  mit zwei Zeilen und den Spalten Name und Punkte. Die Details stehen im Chat.`),
  `"narrate"` has the configured vLLM narrate small tables and falls back to the
  announcement whenever a narration fails its checks. Ported from Genesis3 `main` at
  `cf935b642`; the admin default `table_speech_default` is `off`.

## Notes

- The public API (synthesis, jobs, job audio, model/voice listings, capabilities) stays open until at least one client API key exists. Once keys exist, callers send `Authorization: Bearer <key>` or `X-API-Key: <key>`; the logged-in admin UI needs no key. An unreadable key store makes these routes answer 503 instead of opening them.
- Admin endpoints use the browser login session from `/api/admin/auth/login`.
- On OmniVoice, streaming is simulated PCM chunking after sentence/batch generation because OmniVoice does not expose an official native streaming hook. Ming, Audio8 and Phonon stream natively.
- Non-streaming output can be downloaded as WAV, MP3 or Ogg/Opus (64, 96 or 128 kbit/s, default 64).
