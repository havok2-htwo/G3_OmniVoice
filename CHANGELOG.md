# Changelog

All notable changes to G3_OmniVoice are recorded here.

## [Unreleased]

### Changed - The language model is always the one that is loaded

- `vllm_model` (env `OMNIVOICE_TTS_VLLM_MODEL`) empty or `auto` means the model that is loaded at `vllm_base_url` right
  now; this is the default instead of a fixed model name. It is asked again for every speech request that reads a table
  aloud and every time sentences are written, so a model change there needs no change and no restart here. The first audio
  waits at most 2 s for the model list; after that the last known model is used.
- A model picked by hand counts while that server lists it. Once it is gone, the loaded model is used and the log says so;
  before, tables were only announced (404) and WER runs failed. A WER run names the model that wrote its sentences.
- After an update: a name saved earlier in `data/runtime_settings.json` still counts as picked by hand, also with an empty
  environment variable. Choose "Automatic" on the Settings page once and save.
- Settings: the field "vLLM model" is always a list with "Automatic" on top, and the line below it names the model in use
  right now, also when the picked one is no longer loaded. Before, an empty field showed the model's name and looked like
  a fixed choice.

### Added - Addresses on the dashboard, the HTTPS port can be changed while the server runs (shared G3 module)

- Dashboard: the card "Addresses" shows IP, port and URL of the HTTPS and the HTTP port and the fingerprint of the CA, with copy buttons, to enter the
  server in other programs.
- The panel "HTTPS access" moved from the API keys tab to the Settings tab, right above "Ports", the same place as in the
  other G3 services.
- Settings: the panel "Ports" changes the HTTPS port (`GET`/`PUT /api/admin/ports`) without a restart and without loading
  models. The new port opens first and the choice is saved in `data/tls-port.json`, then the old port closes; requests
  that are running there, streams too, are completed. If a step fails, everything stays as it was. The saved port goes
  before `G3_TLS_PORT`; "Reset to default" removes it. Certificate and CA do not change, `GET /v1/tls` reports the new
  port. The HTTP port is only shown. A page that was opened over the old HTTPS port links to the new address.
- Windows: HTTPS no longer takes a port that another program holds on 127.0.0.1 only (`port_unavailable`, or 409
  `port_in_use` when changing it). Programs on the same machine would have reached the other one.

### Changed - Details of single requests are kept for 5 minutes at most, longer only while debug recording is on

- Finished, failed and cancelled jobs (text, spoken text, audio, reference recording) are forgotten at most 5 minutes
  after they ended. `GET /v1/jobs/{job_id}/audio` and the admin job routes answer `404` from then on; plan with 285 s.
  Waiting and running jobs are never touched. `retention_days` (default 7) only counts while debug recording is on;
  the limits by number and size stay.
- Benchmark and WER runs lose their sentences, transcripts and error texts 5 minutes after the end of the run. The
  numbers, the seed leaderboard and the cases stay. Generated WER sentences are reused for 5 minutes after their last use.
- The voice of a recording that was sent with a single request (`ref_audio`), or of a transcript of its own for a saved
  voice, is dropped from the engine 5 minutes after its last use. Saved voices stay.
- The log no longer has a line per request with the IP address, on both ports. Error lines and tracebacks show the type
  and the place instead of the error text, which can quote the input. IP addresses of failed logins are forgotten after
  the lock time of a minute.
- New: debug recording, on the Settings tab and as `GET`/`PUT /api/admin/debug` (shared G3 module `g3_debug.py`), off by
  default, for 1, 8 or 24 hours or until switched off. Only while it is on are requests written to `data/debug.log`
  (mode 0600, 2 x 20 MB at most) and kept beyond the 5 minutes; every admin page says so. Switching it off or its end
  deletes the recording. It survives a restart.
- `g3_load.py` keeps a sender only as a hash with a random value per process start. `GET /v1/load` is unchanged.
- API keys: only the day of the last use is stored and shown, no longer the time. Times stored by older versions are
  shortened at the start; `usage.last_used_at` of `GET /api/admin/api-keys` is `2026-12-28` instead of a timestamp.
- The worker loops of the queue and of the Ming and Audio8 engines no longer hold the last request while they wait: its
  text, reference recording and audio stayed in memory until the next request.
- A `language` that OmniVoice does not know is no longer written to the log. The speech is the same: without a language.
- Errors that nobody catches, in threads too, show type and place only (new version of `g3_debug.py`, which replaces the
  hook of this server). The full text goes to `debug.log` while debug recording is on.

### Fixed - Two recordings that start alike no longer share a voice (OmniVoice)

- With the same `ref_text`, a `ref_audio` whose first 256 characters matched an earlier one (silence at the start) was
  spoken with the voice of the earlier recording while that was cached. The whole recording counts now.

### Fixed - Deleting a voice also deletes its recording

- `DELETE /api/admin/voices/{voice_id}` left `data/voices/<voice_id>.wav` behind. It now deletes this one file with the
  voice. Files left over from earlier deletions are not touched.

### Fixed - A stop no longer hangs while a dashboard is open

- An open admin dashboard is an endless stream, and the server waited for it until systemd killed the process after 90 s.
  Requests that are still running now get 20 s to finish, on both ports, then they are cancelled.

### Changed - HTTPS comes back by itself, the end of the certificate is checked daily (shared G3 module)

- After `port_unavailable`, `listener_stopped`, `certificate_error` and `internal_error` the server tries HTTPS again
  about every 30 s instead of staying without it until the next restart. It never creates a certificate or CA on the way; only the first
  attempt after a start with an empty directory does. `GET /v1/tls` shows the error until HTTPS is back, the log only
  the changes. HTTP and the time a shutdown takes are unaffected.
- The end of the certificate is checked once a day instead of only at the start: the log warns once a day from 60 days
  before the end, and after the end `GET /v1/tls` answers `enabled: false` with the new code `certificate_expired` (the
  port stays open). The panel "HTTPS access" knows the code and no longer asks for a restart where none is needed.
- Docs: monitor `GET /v1/tls`; `--ssl-no-revoke` for `curl` on Windows.

### Fixed - a client that leaves a request without streaming cancels its job

- `POST /v1/audio/speech` without `stream` and `POST /api/v1/synthesize` rendered the whole text although the client was
  gone. Now the job is cancelled at once, as with streams: a waiting job is never rendered, a running one ends with its
  current batch at the latest. Other requests, also with the same text or in the same batch, and jobs of `POST /v1/jobs` go on.
- Docs: `GET /demo` does not exist; a fixed seed does not guarantee the same audio on OmniVoice when requests with the
  same seed share a batch.

### Added - optional HTTPS port and `GET /v1/tls` (shared G3 module, schema 1)

- `backend/src/omnivoice_tts_server/g3_tls.py`, identical in all four G3 services, off by default: `G3_TLS_ENABLED=1`
  opens `18091` (HTTP port + 10000, `G3_TLS_PORT`) next to the unchanged HTTP port 8091, with the same API, streaming,
  admin UI and API keys, TLS 1.2 or newer, HTTP/1.1, from the same process and model.
- `GET /v1/tls` (no key) tells clients whether HTTPS is on, its port, the SHA-256 of certificate and CA, the names, the
  creation and end date and the CA to trust. Clients that have used HTTPS once must not fall back to HTTP on their own
  (`API_DOCUMENTATION.md`).
- The first start creates a CA of its own and a server certificate for 5 years in `data/tls/` (CA key never written,
  server key readable by the service account only). It survives restarts and is never replaced or renewed on its own,
  also not when files are missing or damaged. An own certificate can be given by path together with the CA that issued
  it. A problem with HTTPS never stops the HTTP port: it is logged and shown as `error` in `GET /v1/tls`.
- Admin UI: panel "HTTPS access" on the API keys tab (shared `frontend/src/TlsPanel.tsx`) with state, port, SHA-256 of
  the CA (copying gives the plain 64 digits), names, dates and one sentence per `error` code.
- New dependency `cryptography` (Apache-2.0 or BSD-3-Clause), only imported when HTTPS is on.

### Added - `default_seed`: the client's fallback seed after the voice's own seed

- Speech requests accept `default_seed` (`0..2147483647`). It applies only when the request sends no `seed` and the
  voice has no seed for the active engine. If all three are absent, OmniVoice samples without a fixed seed,
  Phonon uses its own default, Ming and Audio8 use seed `0`, and Mock generates its deterministic test tone.
  A job held through an engine switch resolves `default_seed` again, like a voice seed.
- WER results and the seed leaderboard now report the seed resolved on the synthesis job, including `default_seed`
  when it supplied the seed.
- Why: Genesis3 sent its global "Standard-Seed" as `seed`, which hid every voice's own seed. Owner 21.12.2026: the
  voice's seed comes first in the Standalone and on the server; only a seed typed into a workflow node beats it.
  Genesis3 now sends the setting as `default_seed`.

### Added - table and code speech (`table_speech`), Genesis3 main cf935b642

- Genesis3's "Tabellen & Code vorlesen" (`ttsTableSpeech`) was left out when the normalizer was ported and is now a
  request parameter: `table_speech` = `off` | `announce` | `narrate` on every synthesis request (also
  `metadata.table_speech` for OpenAI SDK clients), with the precedence of `text_optimization` (field, metadata, admin
  default for public requests only, else `off`); other values get `422`. It only acts with `text_optimization`
  `deterministic`; with `off` the text is still sent raw.
- `off` is byte for byte today's output (rows read as lists, closed code fences skipped), and so is any text without
  a table or code block in the other modes. `announce` and `narrate` find the blocks in the raw text with the rules of
  Genesis3's block layer (separator row under the header, tables without edge pipes per Bug 828, a blank line ends a
  table, fences from ```` ``` ````/`~~~` to the next fence line or the end) and replace each block with its
  announcement (`buildTableAnnouncement` / `buildCodeBlockAnnouncement`, through the deterministic rules) in the
  language bound for the whole text (de, en, uk; English when none is bound). The prose around them is optimized as
  before.
- `narrate` sends tables of 1 to 8 rows and 1 to 4 columns to `{vllm_base_url}/v1/chat/completions` with the Genesis3
  verbalize prompts verbatim (default optimizer prompt, semantic contract, verbalize directive, token budget;
  temperature 0.3, thinking off), at most 20 s each, before the job is queued (a full queue rejects a narrate request
  before the model call). Load bounds: at most four narrated tables per request (further ones are announced with
  reason `narration_limit`), one HTTP client and one `/v1/models` lookup per request, at most four narration calls at
  once per server. The base URL is normalized as on the admin vLLM page (a missing `http://` is added). A
  narration is spoken only when it was not cut at the token limit, every number in it is a cell value, it is not empty
  after the opaque-identifier step and the deterministic rules, and no sentence of 25+ characters repeats; anything
  else, an error or a timeout gives the announcement. `vllm_base_url: "mock"` or the mock engine make no call. A text
  bound to no language (`fr`, `Auto` in another language) keeps its prose; its blocks are announced in English and a
  narration gets no language rules (no English number words in French speech).
- New modules `text_optimizer/markdown_table_parser.py` (port of `markdownTableParser.ts`), `opaque_identifiers.py`
  (port of `opaqueIdentifiers.ts`, used only on narrations as in Genesis3), `sentence_chunker.py` (port of
  `sentenceChunker.ts` without the lead cuts of a stream's first chunk), `table_speech.py` (block layer, verbalize
  checks) and `table_narration.py` (prompts and the model call).
- Reported in `text_optimization.table_speech` and `.blocks` (`kind`, `action`, `reason`, `rows`, `cols`, `lines`; the
  keys a block does not use are `null`, and `blocks` is `null` with `off`),
  rules `table_announcement`, `code_block_announcement`, `table_narration`, and `; table_speech=...` at the end of
  `X-Text-Optimization`. Both dry-run routes take `table_speech` (omitted = the admin default) and narrate too.
- Admin: `table_speech_default` (`off` by default, so existing clients hear no change; saved in
  `runtime_settings.json`, env `OMNIVOICE_TTS_TABLE_SPEECH_DEFAULT`) in the settings and `PUT /api/admin/settings`;
  Quick Synthesis has a "Tables & code" choice and the preview lists the blocks.
- Deviations from Genesis3, which streams: the header of a table without edge pipes is judged by the ported sentence
  chunker on the header line alone (same answer as Genesis3's stream chunker, linear on long texts); the lead clause
  and lead word cuts of a stream's first chunk are not modelled. U+2029 counts as one line break for finding blocks,
  as in Genesis3. One buffered model call instead of a stream with a buffered fallback; the narration limits above are
  OmniVoice's own. Error reasons are `error_<code>` (`timeout`, `connection`, `http_<status>`, `llm_unavailable`)
  instead of the exception message.

### Changed - OmniVoice lists only Base (`task_types`)

- `GET /api/v1/models` (and the admin snapshot's model list) report `task_types: ["Base"]` for the OmniVoice
  checkpoint instead of all three task types. No client reads this list: Genesis3 removes its own mode choice in
  its own change (Genesis3 Bug 1579), so deploying this server alone does not remove the choice there.
  A request that names `CustomVoice` or `VoiceDesign` (or the AutoVoice/VoiceDesign aliases) is still served exactly
  as before; only the listing changed.

### Added - Ogg/Opus speech streams (`stream: true` + `response_format: "opus"`)

- `POST /v1/audio/speech` sends `audio/ogg; codecs=opus` while the audio is produced: OpusHead and OpusTags with the
  first audio, then one 20 ms packet per Ogg page; `opus_bitrate` 64 (default), 96 or 128 kbit/s, as for downloads.
  A clean end carries the end-of-stream page, a failed or cancelled job ends without it. Any other format (`wav`
  included, which Genesis3 sends) still streams PCM; nothing changes for existing clients.
- `POST /api/v1/synthesize/stream` with `response_format: "opus"`: the audio in `ogg` events (whole pages, base64),
  `chunk` events without `pcm16_b64`, `done` after the last page.
- `GET /v1/models` and the capabilities list `stream_formats` (`opus` only when it can be encoded) and
  `opus_bitrates`; an opus stream request without an encoder gets `400`, so the client falls back to PCM.
- Encoder: PyAV (`av`, new dependency) runs libopus in process, about 0.1 ms per frame, nothing held back but the
  unfinished 20 ms frame. Without `av` an ffmpeg child process encodes (killed when the client leaves), which holds
  about 40 ms of audio back. Measured locally with a stand-in engine (250 ms per sentence, 15 runs each): first audio
  byte +9 ms median over PCM with PyAV, +18 ms with ffmpeg.

### Added - `GET /v1/load` (shared G3 load meter, schema 1)

- `backend/src/omnivoice_tts_server/g3_load.py`, identical in all four G3 services: busy share and requests per second
  over 1/5/10/30/60 s, own vs. other callers (`X-G3-Client`, else API-key hash, else IP), synthesis queue depth, NVML
  utilisation of the service's cards (1 Hz sampler thread; empty without NVML) and with `?history=1` 15 minutes in
  10 s buckets. Same gate as `/v1/models`. The speech routes (also streams, until their last byte) are measured by a
  pure ASGI middleware that never fails a request; `POST /v1/jobs` jobs and the admin's benchmark/WER/finetune jobs
  are counted by the queue until they end. `nvidia-ml-py` is now a dependency.

### Changed - only the server decides which models are loaded (`loaded_models`)

- **New setting `loaded_models`**: the ordered list of models the server loads and serves, several at once (e.g.
  OmniVoice-Base and a promoted `local/...` finetune), each with its own settings: device (`cuda:1` puts a model on
  the second card), precision, attention, FlashInfer, compile, packed CFG and graph rows, generation defaults, batch
  size and VRAM budget. An empty field uses the global value. `default_model` is one of them. Admin UI: "Served
  models" on the Models tab (loaded checkbox for downloaded models, default, per-model settings, state, device, VRAM).
- **Saving applies at once**: added models load, removed ones are released, a model whose settings changed reloads;
  the others keep serving. Releasing a model frees only its memory (its clone prompts, the CUDA graph pool of its
  device); the graph pool is now kept per device.
- **Requests never load a model.** A `model` that is not loaded gets `404` with `error.code = "model_not_loaded"` and
  the loaded ids; before, any promoted `local/...` named by a client was loaded on request (and evicted the default),
  and `local/../x` could reach outside the model directory. The synthesizer's load function refuses such ids too.
  Empty model, `tts-1` and the other OpenAI names use the default model. Admin model actions and benchmarks act on
  loaded models only and no longer change the default.
- **Model lists show only the loaded checkpoints, default first** (`/v1/models`, `/api/v1/models`,
  `/v1/audio/models`), with `default` and `loaded` per entry. The AutoVoice and VoiceDesign aliases are no longer
  listed but still served by the loaded OmniVoice checkpoint. Capabilities add `models[]` (`model` stays the default).
- **Migration**: a settings file without `loaded_models` serves `[active_model]` with no overrides, exactly as before;
  unknown or duplicate entries in a hand-edited file are dropped with a log line, never a failed start.
- **No bf16 on a card before Ampere**: a model set to `bfloat16` or `fp8` on such a card (RTX 2070 SUPER, compute
  capability 7.5) loads in `float16` with a log line, and `model_states` says so. The Served models panel does not
  offer bf16 for that card. The devices list reports `compute_capability`.
- A settings PUT that is refused (`400`) changes nothing; on Ming, Audio8 and Phonon a changed per-model setting is
  refused (`409`) instead of being dropped silently.

### Changed - small batches no longer wait for the kernel launcher (OmniVoice, bit-identical)

Measured on the RTX 4090 box (Ryzen 9 5900X, Windows 11), `num_step` 25; details and the method in
`docs/perf-experiments-2026-12-15.md`.

- **CUDA graph replay for batches of 1 and 2 sentences** (`cuda_graph_max_rows`, default 2, 0 = off). A forward
  launches about 440 GPU kernels, and on this box launching them took longer than the GPU needed to run them at
  small batch sizes. The packed loop now captures the forward once per generate and replays it. Single sentence:
  529 -> 171 ms (2.7x), two sentences: 599 -> 385 ms (1.55x), on never-repeated sentences; a stream's first sentence
  that preempts a running batch: 506 -> 257 ms. Batches of 3 and 4 gain 2-3 % and keep the direct path. Same PCM
  hashes as before. The graph pool takes about 90 MB (1 row) to 230 MB (2 rows) and is released with every cache
  trim: single-sentence traffic peaks lower than before, traffic mixing batches of 2 and 4 up to ~170 MB higher
  (3154 -> 3322 MB measured); `cuda_graph_max_rows = 1` keeps that at +14 MB. If a capture fails, the server logs
  it and continues with direct launches. Over HTTP against the running server: lone request 519-751 -> 286 ms
  median, first streamed bytes 581-643 -> 303 ms, four concurrent requests and a 12-sentence text unchanged, peak
  VRAM on the GPU 4242 -> 4298 MB.
- **One GPU thread for the engine.** cuDNN builds an attention plan per (rows, length) and per thread: 37 ms and
  1.15 MB of host RAM each, never freed. On asyncio's shared thread pool every pool thread built each shape again.
- **Optional delay for the idle VRAM trim** (`cuda_memory_trim_idle_delay_s`, default 0 = at once as before). The
  trim right after an isolated request costs the next one +60 ms (batch of 3) to +120 ms (batch of 4). Off by
  default: with 5 s the allocator kept the blocks of every batch shape and the server peaked 550 MB higher
  (4242 -> 4788 MB on the GPU) without a measurable gain in the HTTP check.
- **Warm-up with one and with two rows.** The first batch of two or more sentences after a start recompiled the
  model under load (35-41 s with a warm compile cache, 85 s cold, worker blocked). That compile now happens in the
  warm-up; the start takes that much longer.
- **1 ms timer tick on Windows** while the server runs: the 30 ms batch window lasted 37 ms on average (up to
  46 ms) for a lone request, now 31.4 ms.

### Added - optional row length bucket (`packed_length_bucket`, off)

- Rounds the padded row length up to a multiple (try 32) so cuDNN attention plans repeat: 12-15 % less time for a
  single new sentence once the plans exist, ~5 % for two, and the host RAM taken by plans stays bounded. Not
  bit-identical: a seed then often returns another, equally valid take (single sentences identical in 21 of 30
  cases, batches in about half), so it is off until a listening test.

### Added - Opus bitrate per request

- `opus_bitrate` (kbit/s: `64`, `96`, `128`) picks the Ogg/Opus rate: as a field of `/v1/audio/speech` and as a query
  parameter of the job audio routes. Without it Opus runs at 64 kbit/s, enough for speech; other values are refused with `422`.

### Added - Opus output

- `response_format: "opus"` on `/v1/audio/speech` and `?format=opus` on the job audio routes return Ogg/Opus at
  96 kbit/s (`audio/ogg`, `.opus`), the format OpenAI clients know as `opus` (the MP3 export runs at 192 kbit/s). ffmpeg encodes it with `libopus`; `/api/v1/capabilities` lists `opus` only when that
  encoder is there. Before, `opus` (like any unknown value) silently returned WAV.

### Added - text optimizer speaks Ukrainian (Genesis3 main 49f33c514)

- The deterministic text optimizer follows Genesis3 `main` at `49f33c514` (2026-12-08), which adds Ukrainian as the
  third language (Genesis docs/257). New module `text_optimizer/uk.py`, a 1:1 port of `uk.ts` (rule names, order and
  patterns as in TS): numbers, decimal commas, spaced and dotted thousands, signs, dates (`02.12.2026`, ISO,
  `2 грудня 2026 р.`, ranges), years with `рік`/`року`/`році`/`р.`, clock times (`о 14:30` -> `о чотирнадцятій
  тридцять`), hours with `ранку`/`вечора`/`ночі`, hryvnia, euro and dollar with kopecks and cents, `тис.`/`млн`/
  `млрд`, percent, units, ordinals with a written ending (`5-й`, `21-го`, `1990-х`), phone numbers, versions and list
  markers (`Перше:`). Case and gender come only from what the text settles (the preposition before, the noun
  behind); everything else stays in digits for the voice.
- The shared stages know Ukrainian too: the post-processor writes `т. д.`, `т. п.`, `т. ін.`, `т. ч.`, `н. е.`,
  `напр.` and `ім.` out and speaks dot names with `крапка`; the Markdown words of task items and status marks are
  Ukrainian; the binding takes a Ukrainian UI language (`resolve_tts_language_binding(text, 'uk')`) when the text is
  written in Ukrainian (`text_orthography`: more Cyrillic than Latin letters, one of `і ї є ґ`, Russian `ы э ъ ё`
  in no more than the odd word) and refuses English digit grouping (`12,500`).
- Requests: `uk`, `uk-UA`, `ukr`, `Ukrainian`, `Ukrainisch` and `Українська` (the UI label) bind the Ukrainian rules
  (`binding_origin: request`). `Auto` / no language binds Ukrainian when the text is written in Ukrainian
  (`binding_origin: text_writing`), before the notation vote that would read `02.12.2026` as German; Russian text
  stays unchanged as before. Once Ukrainian was verbalized, `metadata.normalize_text` is skipped as for de/en.
- Bug 1146 (Genesis `ce06e1c4e`): the `×` rule of the notation prepass has a left boundary and no longer runs
  quadratic on long digit runs (20,000 characters before a lone `×`: about 10 s before, 2 ms now).
- Parity, against outputs of the unmodified TS code: 20856/20856 golden records (3476 inputs x de/en/uk x
  floor/final), 55635/55635 component records, 2095 replayed assertions and 5823 call results of the TS unit tests
  (now with `tts-language-optimizer-uk`). Before the port, 4304 golden records, 3121 component records, 167
  assertions and 177 calls differed (all Ukrainian; German and English matched already).
- Golden harness: `gen_golden.mts` runs de/en/uk, the components cover `uk`, the corpus keeps every previous input
  and adds the Ukrainian chat texts of `uk_inputs.json` (dates, money, units, times, lists, tables, code blocks,
  abbreviations, Cyrillic with Latin). The recorder records BigInt arguments, runs from the Genesis3 folder (a guard
  test reads `src/` relative to the cwd) and exits explicitly (the language detector a binding test loads keeps a
  timer alive).

### Changed - text optimizer synced with Genesis3 main 0e1ded39e

- The deterministic text optimizer (`text_optimizer/`) follows Genesis3 again. The port was made against Genesis3
  `ac7863b35` (2026-10-15); it now matches `main` at `0e1ded39e` (2026-11-26), which brings the Genesis fixes since
  then (Bugs 682, 811-846, 857, 868, 870, 964, 966, 969, 1024, 1052, 422/424, 435): Markdown structure is spoken as
  sentence boundaries (headings, paragraphs, list items, task states), HTML, entities and inline math are read,
  invisible characters and link reference definitions are removed, acronyms are spelled with hyphens (`A-P-I`),
  domains and e-mail addresses take the forms the voice reads best (`heise punkt D-E`), "Pst" is skipped, and many
  date, number, unit, money, version, range and operator rules were added or corrected in both languages.
- New modules for the new Genesis passes: `pair_context`, `latex_math`, `markdown_html`, `markdown_inline`,
  `markdown_line_structure`, `spoken_abbreviations`, `text_orthography`. The pipeline order is the one of
  `buildDeterministicTtsFallback`, incl. the second language pass and the day.month pairs held for the model. Not
  ported, as before: the hint injector, the number fidelity gate, the LLM guard, the chunker, the table parser, and
  the language detector and opaque identifier reduction that Genesis runs before the pipeline.
- `jsre`: a class under `/i` that ends with a literal hyphen kept it last; the added case variants turned it into
  a range (`[\p{L}\p{N}_@/.-]` lost the `-`).
- Parity, against outputs of the unmodified TS code: 12928/12928 golden records (3232 inputs: the previous 1530,
  the current sweep corpus and the inputs of the current TS unit tests), 42035/42035 component records, 1912 replayed
  assertions and 5620 call results of the TS unit tests. Before the sync, 1724 of 6120 golden records and 823 of
  15347 component records differed from current Genesis.
- `tools/text_optimizer_golden/` holds the golden harness (corpus, recorder, generator), so a later sync starts from
  the same fixtures.
- First use of the optimizer compiles more patterns now: about two seconds instead of one.
### Added - Standalone docker-compose.yml

- `docker-compose.yml` (project `g3-omnivoice`, port 8091, volumes for models and data, GPU reservation, healthcheck
  with a 30-minute start period, `ENABLE_FLASHINFER` build arg passed through). WER benchmarks reach a Whisper on the
  Docker host by default (`OMNIVOICE_TTS_WHISPER_BASE_URL`, overridable in `.env`). It is the standalone alternative to
  the g3-voice stack in g3_whisper and must not run next to it. README has a Docker section.
- Dockerfile: the entrypoint comment no longer mentions a temporary startup admin key (admin access is the
  username/password login).
- Docker docs: the compose header, README and entrypoint comment say that the first admin Settings save or engine
  switch writes the Whisper URL into `data/runtime_settings.json`, after which `.env` no longer changes it.

### Changed - Admin UI follows the shared G3 admin standard

- New look shared with G3 Rerank, Embed and Whisper (tokens, pill buttons, 24/16/12 px radii, one type scale, light mode
  via `prefers-color-scheme`), compact header with status chips (state, model, GPU, API Open/Protected) and hash-routed
  tabs: Dashboard, Playground, Voices, Models, Settings, Benchmark, Data generation, Training, History, API keys, Account.
  Everything is English (no more German without umlauts); help texts are visible hints instead of hover-only tooltips.
- One Settings save bar with an unsaved-changes count, Discard and Reload replaces the three save buttons; live updates no
  longer overwrite unsaved edits, and model downloads use the saved model directory.
- Performance panel (`GET /api/admin/perf`, shared contract schema 1): GPU utilization 0-100 %, VRAM 0 to the card total in
  GB (card used and this service), realtime factor, queue depth and TTFA on a real 5-minute time axis. Replaces the old
  mini graphs (integer-rounded throughput, "1/1/0" axes, no time scale).
- API keys tab: status badge, copy buttons, key hint (`omnivoice_tts_AbCd…wXyZ`), confirm with a warning before revoking
  the last key. Confirmations before deleting voices, presets, caches, clips and before unload.
- Performance graph axis labels: ticks print the decimals they need (`0.25`, `1.25`, `2.8 GB`, no more `0.3` or `13` for 12.5), integer axes step 1/2/5 (queue peak 5 gives 0/2/4/6 instead of only 0 and 5), and rate charts no longer repeat the unit in the title. Header chips (state badge, clickable API chip) and the Account tab (Account panel first, then Change password; "Set a new password" on first login) look the same in all four G3 services.
- The dashboard stream reconnects (1, 2, 5, 10 s) and shows "Live updates reconnecting…"; a failed first load shows the
  error with Retry; an expired session returns to the login; login and password forms submit with Enter.

### Fixed - Wrong GPU, admin synthesis behind API keys, key store

- GPU stats showed nvidia-smi GPU 0 for `cuda:0`. With `CUDA_VISIBLE_DEVICES=<uuid>` that is another card (on a
  two-GPU box the 2070 SUPER instead of the 3090). Cards are now matched by UUID; the GPU picker reads "GPU 1 · GeForce
  RTX 3090 · 24 GB (cuda:0)", and the VRAM line shows this service's share.
- Quick synthesis failed with 401 once a key existed: the public routes now accept a valid admin session (no usage
  counted). They also accept `Authorization: Bearer <key>` besides `X-API-Key`; an explicitly sent wrong key is refused.
- `/v1/jobs/{id}/audio`, the model and voice listings and the capabilities routes are key-protected once keys exist.
- `server_secrets.json` is written atomically with mode 0600; an unreadable file is no longer treated as "no keys": the
  public API answers 503 and the file is left untouched. Key usage is written at most every 5 s instead of per request.
- Admin login: SameSite=Strict cookie, same-origin check on admin writes, 5 failed logins per minute per IP, new
  passwords need 8 characters (existing ones keep working), the default credentials are shown only during setup.

### Fixed - Server hung after a client cancelled a job between two batches

- A job cancelled (client Stop, closed stream, `DELETE`) while it was active but none of its sentences was rendering
  was never finished. The queue worker then looped without ever yielding to the event loop, and the whole server
  stopped answering: the port stayed open, connections were refused, synthesis hung. The worker now finishes such
  jobs as cancelled and waits for the next change instead of re-checking at once. Affected the sequential batch loop
  (OmniVoice, Phonon); the concurrent loop of Ming and Audio8 was not.
- `DELETE` of a job that is still waiting ends it at once, like cancel; it used to stay queued as "cancelling" until
  a slot freed up.

### Added - Audio8 engines

- Four new engines, each with its own model card, presets, profile, voice seeds and live switch: `audio8_realistic`,
  `audio8_preview` and `audio8_mini` on the GPU, `audio8_onnx` on the CPU. They clone the saved voice profiles and stream
  natively. A shared slot engine with CUDA graphs runs the GPU models, and the decoder runs on its own CUDA stream.
- **Licences differ.** Realistic 0.6B, Preview 0.6B and the ONNX INT8 model are Apache-2.0. **Preview 0.1B (`audio8_mini`) is
  under the Audio8 Community License v1.0: commercial use only below US$2M annual revenue.** The admin highlights this on
  the card. The model code runs from the pinned folder below `models/`, and nothing is fetched at load.
- Measured over HTTP on the RTX 5090, 32 slots, SonjaV2: TTFA 50-53 ms for one stream, 199-228 ms for a burst of 32, 79-82x
  realtime at saturation, 3.8-4.6 GB VRAM. ONNX on the CPU: TTFA 557 ms, 2.3x realtime with 2 workers. German WER over 131
  sentences with `deterministic` text optimization: 0.48-0.59 % on the GPU engines, 0.80 % on ONNX. No Audio8 engine dropped
  a word in the long sentences. Realistic dropped units after raw decimal numbers ("9,99 Euro im Monat") in 4 clips with
  text optimization off. Details: `docs/benchmarks/audio8-2026-11.md`. Nobody has listened to the audio, and nothing is
  measured on an RTX 3090.
- **Client-visible difference:** Audio8 output is 44.1 kHz, also on the raw `audio/pcm` stream, which has no header. Clients
  read `sample_rate` from the capabilities, or the admin sets `audio8_output_sample_rate=24000`. The `language` field is
  accepted with no effect, because the model has no language parameter.
- New API fields: `option_notes` in the capabilities, `output_sample_rate` in `GET /api/admin/settings`, and `license`,
  `license_restricted`, `cpu_only` and `approx_size_gb` on `GET /api/admin/runtime/engines`. New settings: `audio8_*`
  (see `API_DOCUMENTATION.md`). `POST /api/admin/models/download` fetches the pinned revisions; `install.bat -DownloadAudio8`
  fetches all four.
- Voice caches are bounded. The GPU engines keep up to 400 MB of voices on the card, least recently used out first, and
  count that in `estimated_peak_vram_mb`. `audio8_onnx` keeps the reference codes of saved voices in
  `data/audio8_onnx_voices`: deleting a voice removes them whichever engine runs, each load removes files of voices that
  no longer exist, and a reference sent with a single request is never written to disk.
- Quick Synthesis follows the capabilities: it shows only what the engine reads and uses `output_sample_rate`. On OmniVoice
  with Base, Instructions is now hidden, because clone requests ignore it.
- `bench_engine_streaming.py --spawn` takes the Audio8 engines. `bench_wer_roundtrip.py` takes `--sentences-file` and
  `--seed`, with a fixed 131-sentence corpus in `tools/benchmarks/wer_sentences_de.tsv`. Its JSON now has `groups` instead
  of `numeric` and `plain`.
- The suite runs on transformers 5.9.0. On 5.10.2, the version in the lock file and the Docker image, the Audio8 engine GPU tests
  (`test_audio8_engine_gpu.py`, `test_audio8_falcon_gpu.py`) pass too, including the RoPE repair; the ONNX and server tests were not repeated there.

### Fixed - Admin details found by clicking through the panel

- A preset name with a slash saves and deletes; it used to end in "Method Not Allowed".
- A rejected settings value shows `field: reason` instead of the raw JSON error body.
- A failed engine switch no longer leaves "started" next to the error, and no error of the old engine stays in the
  Active Model panel or in Quick Synthesis after a switch. The empty "- -> -: idle" line at the start of a switch is gone.

### Changed - OmniVoice default is 25 steps

- `num_step` is 25 instead of 20 in the server default and in the OmniVoice tiers `32GB VRAM`, `24GB VRAM` and `24+8 VRAM`.
  Saved settings and saved presets keep their own value.
- Measured over 100 fixed German sentences (voice SonjaV3, seed 9301, round trip through G3_Whisper, tolerance 2
  letters per word): 10 steps WER 0.91 %, 15: 0.46 %, 20: 0.18 %, 25: 0.00 %, 30: 0.00 %, 35: 0.09 %, 40: 0.09 %.
  25 and 30 had no errors, and 25 was about 8 % faster; above 30 the run time rises steeply with no gain. One voice
  and one seed only: from 20 steps upward a single sentence decides the difference.

### Added - Ming fragment limit

- `ming_fragment_max_chars` (default 24, upstream's value, unchanged behaviour; settings file or
  `OMNIVOICE_TTS_MING_FRAGMENT_MAX_CHARS`, read when Ming loads) sets the longest text piece Ming renders in one go.
  Higher values stop a sentence being cut at a comma, at the cost of output room per piece (see the next point).
- Measured Ming limit: a reference counts against the 512 positions of every text piece, so 15 s leaves about 15 s of
  audio per piece, 25 s leaves about 2 s and 30 s no longer fits (requests fail with "Ming prompt too long").
  References of 8 s and 14 s rendered at about the same speed as a 3.9 s one (single requests, no load test).

### Changed - The admin picks one model, then that model's presets and settings

- `GET /api/admin/models` lists only what the admin can select: Base and promoted `local/...` checkpoints, plus a saved
  AutoVoice or VoiceDesign alias while it is the active model (nothing migrates it). The snapshot adds
  `selectable_models`. The aliases stay valid for clients: `/v1/models`, `/api/v1/models` and `/v1/audio/models` are
  unchanged, and they are hidden only in the admin.
- `GET /api/admin/runtime/engines` adds `loaded` (read from the engine, not from the batch history), `downloadable`,
  `settings_fields` per engine and `server_settings_fields`. `GET /api/admin/settings/presets` adds a derived `engine`
  and an optional `?engine=` filter; stored presets, names, order and values are unchanged.
- `phonon_lang`, `phonon_quant`, `phonon_workers` and `phonon_threads` are now runtime settings (GET and PUT
  `/api/admin/settings`, preset keys). Once saved, the file beats `OMNIVOICE_TTS_PHONON_*`, like every other field.
- `POST /api/admin/models/download` takes an optional `engine`, so Ming's weights can be fetched before it is selected.
  Phonon stays a manual download (gated, CC-BY-NC-4.0), and the engine list now says so. OmniVoice is `downloadable`
  whenever its weights are missing, also with `allow_model_downloads` off, because the download turns that flag on.

### Added - `GET /api/v1/capabilities` and `GET /v1/capabilities`

- A client can read the engine, the admin's selection, whether it is loaded, the sample rate, streaming type, languages
  and which request fields the engine really honors (`speed` only on OmniVoice, `language` not on Phonon, delivery
  controls only on Ming). No API key, and it does not wait during an engine switch.
  On OmniVoice `options.instructions` means "honored for clone requests": `false` with Base or a `local/...` selected.
  Built-in voices and the AutoVoice and VoiceDesign aliases still read `instructions`.

### Fixed - Clients could change the admin's model selection

- A client naming `k2-fsa/OmniVoice-AutoVoice`, `tts-1` or any other id moved the active model. Later requests without
  a model lost their default voice or failed with 400, the id reached `runtime_settings.json` with the next save, and an
  unknown id then blocked every admin save. Finetune data generation in `auto` mode did the same. Now only admin
  actions, the startup and the engine switch write `active_model`. The id still sets the task type of that request.
- With a promoted `local/x` selected, a client's literal `k2-fsa/OmniVoice-Base` evicted it. Any id that does not start
  with `local/` now runs on the selected checkpoint, as a clone when it asks for one.
- `DELETE /api/admin/finetune/checkpoints/{id}` refuses the selected checkpoint with `409`, also while another engine
  runs. Clients now resolve to the selection, so deleting it would fail all of them once it is evicted.
- `POST /api/admin/models/delete` refuses `local/...` with `400`. It removed the shared base weights instead of the
  checkpoint.

### Fixed - Values tuned for one engine leaked into the next

- A Ming tier's `max_parallel_requests: 16` and `batch_wait_ms: 0` stayed on OmniVoice after switching back. The fields
  that depend on the engine now live per engine in `engine_profiles` in `runtime_settings.json` and move with a switch.
  A settings PUT that also switches the engine stores the tuned values it sends for the target engine. A server that
  starts on Ming without a profile, saved or pinned by env, gets the `Ming 24GB VRAM` tier. That start and a live switch
  to Ming without a profile keep the saved `ming_output_sample_rate`, so clients of a 44100 host get the same rate;
  applying a Ming tier as a preset still sets 24000. Files without `engine_profiles` load as
  before. `bench_engine_streaming.py --spawn` writes `--preset` and `--set` into the engine's profile, so the start
  keeps them.
- A provisioned `preferred_device` that differs from the saved engine's profile now also replaces the device in the
  other engines' profiles, so a switch does not go back to the old machine's GPU.

### Fixed - Installer leaves Phonon without its runtime

- `install.bat` and the Docker image never installed `ptts`, so the admin panel showed the Phonon engine as
  `missing_package` on every fresh install. A new backend extra `[phonon]` (`ptts>=0.5,<0.6`, locked at 0.5.0) is now
  part of both. The installer prints how to get the gated CC-BY-NC-4.0 checkpoint and does not download it itself.

### Fixed - Quick Synthesis on phones: no sound, Stop stuck

- On iOS (every iOS browser, Chrome included), the admin panel's Quick Synthesis generated audio on the GPU but
  played nothing. The button stayed on "Stoppen" and Stop did nothing. The audio context was created and resumed in
  the chunk handler, after the tap had passed. WebKit leaves such a context suspended and its `resume()` never settles,
  so the stream waited forever on the first chunk and the abort never got through.
- The context is now created and unlocked inside the tap, at the active engine's output rate (Ming's
  `ming_output_sample_rate`). A context that is no longer running, such as an iOS context "interrupted" by a call, is
  rebuilt on the next tap. iOS 17+ plays through the ringer switch (`navigator.audioSession`). Chunks are only
  scheduled and never awaited.
- Stop resets the button at once, silences queued audio and keeps the stopped run from overwriting a newer one.
  `streamNdjson` stops reading once aborted.
- If the browser still blocks live playback, the run finishes normally and the Quick Synthesis card shows the MP3
  player with a note. Quick Synthesis errors also appear in the card, because on a phone the page banners are out of
  view.

### Added - Ming delivery controls for cloned voices

- Synthesis requests take `emotion` (`happy`, `sad`, `angry`, `fearful`, `disgusted`, `surprised`, `neutral`),
  `speaking_rate` (`slow`, `medium`, `fast`), `pitch` and `volume` (`low`, `medium`, `high`). German aliases work
  too (`fröhlich`, `traurig`, `langsam`, `tief`, `laut`, ...), case-insensitive; unknown values are `422`. OpenAI
  SDK clients can send them as `metadata.<field>`. On Ming they become one structured caption (upstream's EMOTION /
  BASIC tasks); given speed / pitch / volume fields are filled with `medium`, emotion alone stays emotion-only.
- On Ming, `instructions` is now the free-form instruction (upstream FREEFORM). It cannot be combined with the
  structured controls (`422`). OmniVoice keeps `instructions` for VoiceDesign.
- `reference_mode`: `full` clones with the reference latents, transcript and speaker embedding (as before),
  `speaker` with the speaker embedding only. `auto` (default) uses `speaker` when a structured control is set,
  else `full` (`AUTO_REFERENCE_MODE_WITH_CONTROLS` in `ming_runtime.py`). Rows with different controls share one
  engine batch and render bit-identically to solo renders.
- Inline tags work across engines: `[Laughter]`, `[Cough]`, `[Breathing]`, `[Uhm]`, ... match case-insensitively,
  are protected from text optimization and are spelled for the active engine (`[Laughter]` on Ming, `[laughter]` on
  OmniVoice). A tag the active engine does not know is removed instead of read aloud. This also runs with
  `text_optimization` off. Glued tags (`[Uhm][Cough]`) are tags too. OmniVoice and Phonon ignore the delivery
  controls.
- Engine switch: a queued job moved to Ming keeps its structured controls and drops a free-form `instructions`
  next to them. A queued sentence left with only tags the new engine does not know is skipped, not read aloud.
- Admin quick synthesis on Ming: a "Ming-Ausdruck" box with emotion, tempo, pitch, volume and reference mode,
  the free instruction (disabled while a structured control is set, so the panel never sends a `422` combination)
  and buttons that insert sound tags at the cursor (German labels, rare ones behind "mehr Laute"). Language and
  seed moved next to model and voice. WER and benchmark runs on Ming do not send the quick-synthesis free
  instruction.
- Measured on SonjaV2, JarvisV2 and Genesis3 (6 German sentences per control, pitch/loudness/duration, CAM++ voice
  similarity, Whisper WER). With the full reference, emotion, pitch, volume and free instructions barely change the
  output; only `fast` shortens it (9-14 %). With `speaker`, emotion clearly changes the delivery (Genesis3 `happy`
  +49 % F0, JarvisV2 `surprised` +40 %), at a voice-similarity cost of about 0.03-0.06. Tempo works in both modes;
  pitch and volume do not reliably. A free-form "whisper" instruction had no measurable effect. WER stayed ~0, but
  one of 216 `speaker` renders ran on to 24.7 s instead of 3 s.

### Fixed - WER scorer counts spoken number formats as equal

- Whisper writes `14:35 Uhr` for a spoken `14 Uhr 35` and `24,50 Euro` for `24 Euro und 50 Cent`, so the scorer
  counted 1-3 errors on sentences every engine read correctly, the same for every seed. Times, prices, `€`, unit
  abbreviations (`kg`, `km`, `cm`, `mm`, `ml`, `km/h`, `%`), ordinals 1-31 (`ersten`, `zwoelften`) and thousands
  dots (`12.500`) now get one form before scoring. In the Ming seed sweeps this cleared 223 of 318 deviating samples;
  the rest are real misreadings (`899` read as `809`). Only the score changes, never the text the engine reads.

### Fixed - WER test sentences with real umlauts

- The template pool that fills a WER sentence pool when vLLM delivers too few unique sentences was written in ASCII
  transliteration (`fuer`, `Verkaeufer`, `naechsten`), and so were the vLLM prompts. The engines read those words
  literally (Ming says "vor" for `fuer`), which inflated the WER of every engine and made seed rankings depend on
  how a seed happens to pronounce `fuer`. Pool and prompts now use real umlauts and ß, and the prompt asks the LLM
  for them explicitly. Sentence pools cached before this change are not reused (cache key version 6).
- A vLLM chunk that adds no new sentence is retried up to 3 times in a row instead of falling back to the template
  pool at once. Runs report `fallback_sentence_count` (admin panel: "Vorlagen-Saetze"), also on a cache hit.

### Added - best seed per engine

- A voice profile stores one best seed per engine: `seed` stays the OmniVoice seed (older profiles, presets and PATCH
  clients unchanged), `engine_seeds` holds the Ming and Phonon seeds. A request or WER run without a seed uses the
  seed of the engine that is active at that moment, so Ming no longer gets the OmniVoice-benchmarked seed. A queued
  job held through an engine switch is given the new engine's seed (an explicit `seed` stays in effect).
- `PATCH /api/admin/voices/{id}` takes an optional `engine` (`omnivoice` default, `ming`, `phonon`; unknown is 400);
  voice lists return `engine_seeds` next to `seed`.
- `voice_presets/presets.json` may carry `engine_seeds`; existing installs get each engine's value once in a preset
  voice without a seed for that engine (`data/voice_presets_engine_seeds.json` remembers it, operator values and
  cleared slots win).
- WER runs report the `engine` they render on and the voice profile they render with (`resolved_voice`, fixed at the
  start); an engine switch while a run still renders stops it with an error message instead of mixing two engines
  in one leaderboard.
- Admin panel: one seed field per engine on every voice, the WER voice list shows the active engine's seed, each run
  shows its engine, and every seed leaderboard row has a button that saves that seed for the run's voice and engine.
- Tests: a Ming GPU test renders two voice prompts, German and English and four seeds in one batch and compares
  every row bit-exactly with its solo render; a queue test shows jobs with different voices and seeds share one
  concurrent dispatch.

### Added - Ming-3.0-tts engine, live engine switch

- `runtime_backend=ming` serves inclusionAI Ming-3.0-tts 0.5B next to OmniVoice and Phonon, through the same
  queue and endpoints. It clones the saved voice profiles via the alias `inclusionAI/Ming-3.0-tts-0.5B-Base`,
  streams every chunk the moment it is generated and outputs 24 kHz like the other engines.
- The engine switches without a restart: `POST /api/admin/runtime/backend`, `runtime_backend` in the settings PUT,
  or the new "Engine" box in the admin panel (status of every engine, switch progress). Running jobs finish on the
  old engine (cancelled after `drain_timeout_s`), queued and new requests go to the new one.
- `GET /api/admin/runtime/engines` lists the engines with install/model status.
- `runtime_backend` is saved in `runtime_settings.json`; `OMNIVOICE_TTS_RUNTIME_BACKEND` still wins when set.
  `start_server.bat` and the Dockerfile no longer force `omnivoice`.
- Ming settings `ming_max_slots`, `ming_cuda_graphs`, `ming_output_sample_rate`, `ming_first_chunk_latents`,
  `ming_max_chunk_latents`, `ming_model_dir`, `ming_model_id`, and presets `Ming 32GB VRAM`, `Ming 24GB VRAM`,
  `Ming 24+8 VRAM`, `Ming best performance` (32 / 16 / 16 / 64 slots, measured: docs/benchmarks/ming-3.0-tts-2026-10.md). The OmniVoice tiers are
  unchanged and do not change the engine.
- `install.ps1` installs the backend extra `[ming]` and downloads the Ming weights with `-DownloadMing`.
- Requests naming a model id the active engine does not serve (e.g. an OmniVoice id while Ming runs) are served by
  the active engine's default model instead of failing.

### Fixed - engine side effects

- A Phonon server wrote an empty `voice_profiles.json` at shutdown (the profiles are not loaded in Phonon mode).
- Saving the settings while Phonon ran stored its model id as `active_model`, so the next OmniVoice start ran the
  wrong task type. Engine aliases are never saved now, and an unknown saved `active_model` falls back to
  `k2-fsa/OmniVoice-Base` at startup.
- Finetuning (data generation, training, promotion) returns 409 while another engine than OmniVoice is active, and
  promoted finetune ids no longer leak into another engine's model list.

### Added - WER benchmark per voice, best seed per voice, cancel

- The WER benchmark has a voice selector (default: the voice from the settings). An unknown voice is rejected with 400
  instead of failing every sentence.
- Each custom voice has a "bester Seed" field (,  may be null). A request without
  a seed uses the voice's seed (already the case before); a WER run without a seed now uses it too, and its results
  carry the seed that actually ran.
-  stops a running benchmark: its task ends, its queued and
  running synthesis jobs are cancelled, and the run finishes with status  and the results so far.
- The run card shows the voice and an "abbrechen" button while the run is active.

### Fixed - large WER runs froze the admin dashboard

- The run list carried every per-sample result, so each dashboard poll during a run serialised a 16 x 1000 run
  (16 000 items with transcripts) and the UI rendered a node per deviating sample. The list now omits the per-sample
  results (`results_count` gives the number) and the deviations come from
  `GET /api/admin/wer-benchmarks/runs/{id}/deviations`, worst first, 100 per page, with a "Weitere laden" button.

### Changed - the dashboard's TTFA line is live too

- The TTFA line showed the average over all completed jobs and stayed flat. It now shows the mean time to first audio
  of the jobs that finished in the last 30 s ("TTFA 30 s"), sampled on every dashboard update, and 0 when none
  finished. The status line keeps the overall average.

### Changed - the dashboard's realtime line is a live throughput

- The line under "Realtime" was the average over the last completed jobs, so it stayed flat between jobs. It now
  shows the audio delivered per wall second over the last 30 s ("Durchsatz 30 s"), sampled on every dashboard update
  like the GPU line, and falls to 0 when idle. The status pill keeps the job average.

### Added - WER benchmark per voice, best seed per voice, cancel

- The WER benchmark has a voice selector (default: the voice from the settings). An unknown voice is rejected with 400
  instead of failing every sentence.
- Each custom voice has a "bester Seed" field (`PATCH /api/admin/voices/{id}`, `seed` may be null). A request without
  a seed already uses the voice's seed; a WER run without a seed now uses it too, and its results carry the seed that
  actually ran.
- `POST /api/admin/wer-benchmarks/runs/{run_id}/cancel` stops a running benchmark: its task ends, its queued and
  running synthesis jobs are cancelled, and the run finishes with status `cancelled` and the results so far.
- The run card shows the voice and a cancel button while the run is active.

### Changed - packed CFG and cuDNN attention on by default

- The listening test passed (SonjaV2, Ero2, SonjaV3; all variants clean), so `packed_cfg` and `sdpa_prefer_cudnn`
  are now on in the code defaults and in every VRAM tier. Batch 4 on the RTX 5090: SonjaV2 0.634 -> 0.385 s,
  Ero2 0.904 -> 0.609 s. Existing installs without these keys in `data/runtime_settings.json` get them on the next
  start; both can be switched off in the admin UI.

### Added - SonjaV3 voice preset (3.9 s reference, seed 9301)

- A shorter Sonja clip ("Franz jagt im komplett verwahrlosten Taxi quer durch Bayern.", 3.88 s, 24 kHz mono) ships
  as preset `SonjaV3` with its benchmarked seed 9301. Existing installs get it on the next start (presets are
  seeded once per data dir); the default voice is unchanged.
- Seed search without vLLM (its backend was unreachable): 25 seeds 9300-9324 on the 200 sentences of the SonjaV2
  runs, batch 4, local Whisper, the server's WER with tolerance 2, in both the stock configuration and with
  `packed_cfg` + `sdpa_prefer_cudnn`. 9301 was first in both (199/200 exact each, 0.05 % WER; 9305 had 195/194).
  Confirmed on 100 fresh sentences: 99/100 exact in both configurations.

### Added - a stream's first sentence jumps into the running batch (`stream_first_preempt`, on)

- A streaming request that arrives while a batch renders no longer waits for the batch. Its first sentence is queued
  for the synthesizer, and a forward pre-hook runs it solo at the running batch's next diffusion step boundary (or
  right after the batch if no boundary is left). The running batch's random state and per-item seeds are saved and
  restored around it, so its audio is unchanged; it pauses for the solo generate.
- Measured on the RTX 5090 (32GB tier, batch of 8 running, new sentence after 200 ms): the new sentence was ready
  after 234 ms instead of ~1.1 s (rest of the batch + solo), 189 ms with `packed_cfg` + `sdpa_prefer_cudnn`. The
  running batch took 1142 -> 1314 ms. Both bit-identical to their undisturbed runs.
- Batch results are now matched against the sentences of that batch only, so a job's preempted sentence in flight
  does not fail the job as "Batch result was incomplete".

### Added - optional packed CFG decoding (`packed_cfg`, off by default)

- Stock OmniVoice runs 2B rows per diffusion step, B conditional and B unconditional, all padded to the longest
  conditional row; with an 8 s voice prompt ~31 % of the computed tokens are padding. `packed_cfg` runs one row per
  item, `[conditional | unconditional]`, with a block-diagonal mask and positions restarting at 0 for the
  unconditional part (`omnivoice_tts_server/packed_decode.py`). Same inputs, schedule and sampler calls; a unit test
  checks the layout reproduces the stock loop exactly on a per-row model.
- Measured on the RTX 5090 (24GB tier, other services running), batch 1/4/8: SonjaV2 0.222/0.634/1.223 s ->
  0.146/0.431/0.840 s (-31 to -34 %), Ero2 0.283/0.904/1.800 s -> 0.255/0.731/1.436 s (-10 to -20 %). Together with
  `sdpa_prefer_cudnn`: SonjaV2 0.154/0.385/0.745 s, Ero2 0.215/0.609/1.185 s (-24 to -39 %).
- Not bit-identical, but reproducible across restarts (16/16 identical). Whisper: SonjaV2 0 % WER in every
  variant; Ero2 0.96 % packed vs 4.0 % stock (the difference is the voice's occasional "Oh," onset).

### Changed - the CUDA cache trim runs when the queue runs empty, not after every batch

- `cuda_memory_trim_after_batch` released the CUDA cache after every batch, and the next batch of a busy period had
  to allocate it again: 8 ms per batch at batch 4, 11 ms at batch 8 (eight back-to-back batches, RTX 5090). The trim
  now runs once the queue has no pending sentence left, so VRAM still goes back to the other services after a
  busy period. Audio unchanged.

### Added - optional cuDNN attention (`sdpa_prefer_cudnn`, off by default)

- With OmniVoice's dense bool mask, PyTorch's default SDPA order picks the mem-efficient kernel (this Windows build
  has no flash kernel). The new setting puts cuDNN first at model load. Measured on the RTX 5090 (24GB tier, seed
  9305, other services running): SonjaV2 batch 1/4/8 0.222/0.634/1.223 s -> 0.190/0.528/1.021 s; Ero2
  0.283/0.904/1.800 s -> 0.218/0.708/1.424 s (-15 to -23 %).
- Not bit-identical (bf16 rounding of a different kernel, max 0.004 per attention output). Whisper transcribes all 16
  A/B sentences correctly in both variants.
- torch.compile bakes the kernel into the graph and Inductor's on-disk cache key does not include the SDPA order, so
  the setting also tags the compile cache key (`torch.compiler.config.cache_key_tag`); without that a restart reused
  the cached mem-efficient graph and the setting had no effect. Admin UI: "cuDNN-Attention bevorzugen" (reload needed).

### Changed - silence trimming in numpy, same samples as pydub

- OmniVoice trims every generated item (and every voice-clone reference) with pydub, which measures one RMS window
  per 10 ms step in a Python loop: ~7 ms of CPU per 7 s item, holding the GIL. `omnivoice_tts_server/fast_silence.py`
  is a line-by-line numpy port that keeps pydub's rounding, zero padding and integer RMS, and returns the same samples
  (0 differences over 916 real-voice and edge cases; parity tests in `tests/test_fast_silence.py`). It checks itself
  against pydub when the model loads and stays off if they differ.
- Together with the decode overlap, measured on the RTX 5090 with the other services running, audio bit-identical:
  batch 1 0.228 -> 0.222 s, batch 4 0.653 -> 0.632 s, batch 8 1.259 -> 1.218 s (-3.3 %).

### Changed - codec decode overlaps the post-processing of the previous item

- After the diffusion loop, `generate()` decoded each item, waited for its copy to the host and only then removed
  silences on the CPU, so GPU and CPU took turns. The next item's decode is now launched (with an async copy into
  pinned memory) before the CPU works on the current one (`omnivoice_tts_server/decode_overlap.py`).
- Bit-identical audio (checked for batch 1, 4 and 8, SonjaV2, fixed seed). Measured on the RTX 5090 with the other
  services running: batch 8 1.237 -> 1.207 s (-30 ms, 2.4 %), batch 4 -2.5 ms, batch 1 unchanged.

### Changed - batch_wait_ms is a real coalescing window; GPU stats off the event loop

- `batch_wait_ms` now counts from the arrival of the oldest request that has not had a batch yet, and the worker keeps
  waiting until that deadline or a full plan. Before, the wait restarted when the worker looked and ended at the first
  new arrival, so a burst arriving over a few ms split into two batches (test: three requests 20 ms apart gave batches
  2 + 1, now 3), while a request that had already waited through a running batch waited another 30 ms on top.
- The dashboard snapshot no longer runs nvidia-smi (30-50 ms) on the event loop for every SSE event. The last reading is
  served and refreshed in a background thread when it is older than 1 s.
- Audio is unchanged: both only change when a batch starts, not what it computes.

### Changed - requests with different seeds share a batch

- Seeds no longer split batch groups. A batch whose items ask for one seed (or none) runs the stock sampler exactly as
  before. A batch with mixed seeds draws each item's diffusion noise from that item's own generator
  (`omnivoice_tts_server/row_seeds.py`), so one item's audio depends only on its own seed, not on its batch. Measured
  in process on the 24GB tier, batch of 4: mixed seeds 0.663 s vs same seed 0.665 s, and every item identical to its
  solo run. Through the queue, 16 requests with 16 seeds: 1.27 s (was 1.93 s, every batch of 1); same seed unchanged.
- Note: a seed's audio can differ between a batch with one seed (stock noise stream) and a batch with mixed seeds
  (per-item stream). See the performance notes before using seed benchmarks across batch compositions.

### Changed - clone requests of different voices share a batch

- Base (clone) requests no longer key their batch group on the voice. The batch runner already passes one clone prompt
  per item, so requests for SonjaV2 and Sonja fill the same batch. The seed, language and generation settings still
  separate groups, because one seed is applied per batch. Measured in process on the 24GB VRAM tier (16 concurrent
  requests, batch 4): mixed voices went from 4 batches (1.76 s) to 2 full batches (1.71 s); single-voice load is
  unchanged (1.27 s). Single-request time to first audio, streamed, idle worker: median 0.23 s.

### Changed - fresh installs start with the 24GB VRAM tier

- Without `data/runtime_settings.json` the server now starts with the defaults plus the
  `24GB VRAM` tier (batch / parallel 4, `vram_budget_mb` 5000, `batch_wait_ms` 30) and
  saves those tier keys, so the dashboard shows what runs; the log names the preset.
  Explicit `OMNIVOICE_TTS_<KEY>` env vars beat the tier for their key, and URLs/paths
  are not written, so Docker env values keep applying. Existing installs keep their
  settings. Tests and tools that pass their own `Settings` are not affected.

### Changed - local G3_WHISPER by default

- `whisper_base_url` defaults to `http://127.0.0.1:7861` (was `http://192.168.0.200:7861`), also for
  WER benchmark runs: the G3 suite runs on one box. The Docker stack keeps setting
  `OMNIVOICE_TTS_WHISPER_BASE_URL=http://whisper:7861`; saved settings are unchanged. vLLM stays
  external (`http://192.168.20.126:8000`).

### Fixed - VRAM budget counts the clone prompt

- `vram_budget_mb` is now a real upper bound for the process. The batch planner
  modelled VRAM from generated audio alone and missed that every batch item carries
  the voice's reference prompt. With the 14.4 s `Sonja` prompt the RTX 5090 measured
  5.3 GB under budget 5000, 7.7 GB under 7000 and 11.6 GB under 10000.
  - Each item now costs its estimated speech plus its prompt length. The prompt
    length is the voice profile's audio length, read from the WAV header; silence
    trimming only shortens it by a few ms. AutoVoice and VoiceDesign count 0 s. A
    `ref_audio` that cannot be read counts 15 s.
  - The planner also counts the first item of a batch. Before, it was free.
  - The first-audio batch of streaming requests (their first sentence goes ahead of
    the rest) keeps the same budget. Before, it took up to `max_batch_size` items
    regardless of `vram_budget_mb`; the remaining streams get their first sentence
    in the next batch.
  - New constants, the upper envelope of all measured points (batch 1-32 of 7 s and
    22 s sentences; 0-8 % above the measured peak, never below): 2700 MB resident
    + 15.5 MB per second of generated + prompt audio, 0.07 s of speech per char
    (measured 0.069-0.071). Before: 3000 MB + 42 MB/s, 0.06 s per char.
  - Effect: budget 7000 still fits a batch of 8 normal sentences with `Sonja`
    (~5.4 GB estimated) and with `SonjaV2`. A batch of 32 short sentences is split
    into batches of up to 12 (`Sonja`) or 18 (`SonjaV2`); before, it was 17. 22 s
    sentences go 7 per batch; before, it was 6.
  - `max_chars_per_chunk` (one sequence) keeps the old 42 MB per second, because a
    raised `audio_chunk_threshold` turns off the 30 s internal chunking and long
    unchunked sequences were only measured at that rate. It also reserves 15 s for
    the prompt. At 7000 MB it is now 1248 chars (before: 1587), at 5000 MB 568 (793).
  - The admin VRAM estimate mirrors the new model. It also shows about how many
    ~110-char `SonjaV2` sentences fit in one batch.
- The Base startup warmup clones the configured `default_voice` when that profile
  exists. Before, it used the first stored profile with audio, so it warmed a
  different prompt length than the default voice uses. Without a usable default
  voice it still falls back to the first profile that can clone.

### Added - SonjaV2 default voice and per-voice seeds

- New shipped clone preset `SonjaV2` (`voice_presets/sonjav2.wav`, 8.2 s, transcript =
  the first two sentences of `Sonja`), the default voice of fresh installs
  (`default_voice = "SonjaV2"`). Upstream recommends 3-10 s of reference audio; every
  batch item carries the reference, so the shorter prompt cuts compute and about half of
  the per-item VRAM (~210 MB per item with the 14.4 s `Sonja`, measured on the RTX 5090).
  `Sonja` stays shipped. Existing installs get `SonjaV2` added on their next start; their
  saved `default_voice` is not changed.
- Voice profiles have an optional `seed` (stored in `voice_profiles.json`, listed by the
  voice catalog with details). A request for that voice without its own seed uses it; an
  explicit request seed always wins. Presets in `voice_presets/presets.json` can ship it.
  `SonjaV2` ships `seed: null` until the WER seed benchmark has picked one. Note: the seed
  is applied once per batch, so the best seed depends on `max_batch_size` and `num_step`.
- `num_step` default 18 -> 20.

### Added - built-in GPU tier presets

- `GET /api/admin/settings/presets` lists three read-only built-in tiers first:
  `32GB VRAM` (RTX 5090), `24GB VRAM` (RTX 4090) and `24+8 VRAM` (3090 + 2070S box,
  OmniVoice on the 3090). The names are the same in every G3 service.
  - `24+8 VRAM` sets `preferred_device` to the card whose total memory matches 24 GB
    (within ~2 GiB), wherever that card sits. Without such a card the GPU is left
    alone and the preset carries a `note`.
  - Tier values, measured on the RTX 5090 (`presets.BUILTIN_PRESETS`):
    - `32GB VRAM`: `max_batch_size` / `max_parallel_requests` 8, `vram_budget_mb`
      7000. About 2.6 GB idle and 5 GB peak for the process (batch 8 with `Sonja`).
    - `24GB VRAM` and `24+8 VRAM`: batch / parallel 4, `vram_budget_mb` 5000. About
      2.6 GB idle and 3.8 GB peak (batch 4 with `Sonja`).
    - All tiers: `batch_wait_ms` 30, `cuda_memory_trim_after_batch` on, `num_step`
      20, compile on, `bfloat16`, FlashInfer off. The other keys are the code
      defaults. With `Sonja`, throughput is ~35x realtime from batch 4 on and flat
      above it, so larger batches would only cost VRAM and latency.
  - Saving or deleting under a built-in name returns 400.
- Saved presets now keep only an allowlist of runtime/VRAM keys (`PRESET_KEYS`:
  device, dtype, attention, compile, batching, VRAM budget, `num_step`, audio
  chunking). Each value is validated and normalised like `PUT /api/admin/settings`;
  invalid values return 400. Before, any values were stored unchecked, including
  URLs and paths from the settings draft. Stored presets are filtered the same way on
  load, and the file is written atomically.
- Admin panel: the preset menu groups "GPU-Stufen (eingebaut)" and "Gespeichert".
  "In Entwurf laden" fills the settings draft, and save/delete are disabled for
  built-in tiers. Description and card-match notes are shown below the menu.
- The server sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` when the package is imported (an
  explicit environment value wins), so `cuda:N` matches `nvidia-smi` GPU N.

### Changed - omnivoice 0.1.5 -> upstream master 08be0b4 (0.2.1 core), flex + FlashInfer

- `omnivoice` is pinned to upstream commit `08be0b4` (2026-08-24) through its GitHub
  archive URL. Its inference core is byte-identical to the 0.2.1 release, and it adds
  the opt-in FlashInfer path. With the same seed, 0.1.5 and the new pin rendered
  bit-identical audio for all 30 benchmark utterances (SDPA, bf16, compile, Sonja), so
  default output does not change.
- `attention_implementation: flex_attention` (alias `flex`) now renders correctly.
  - Transformers' flex integration treated OmniVoice's dense bool mask as a +1/+0
    score bias, so padded keys were never masked; this is true in 0.1.5 too. The server
    now converts the mask to a `BlockMask`.
  - On RTX 30/40/50 cards, Inductor's default flex template does not fit in shared
    memory, the compile fails and dynamo silently runs flex eager (~10x slower). The
    server now passes smaller tile sizes there.
  - On the 4090, patched flex matched SDPA on WER and speaker similarity. It was
    roughly as fast (batch 6: 1.59-1.67 s vs 1.76-1.80 s), so SDPA stays the default.
- New setting `enable_flashinfer` (default off; env `OMNIVOICE_TTS_ENABLE_FLASHINFER`).
  - On Linux + CUDA with `flashinfer` installed, the model loads in fp16, gets
    upstream's `apply_flashinfer`, skips `torch.compile`, and must pass a 2-step test
    generation.
  - Anywhere else, or on any failure, the server logs the reason and keeps
    `attention_implementation`.
  - The Dockerfile installs `flashinfer-python[cu13]==0.6.15.post1` +
    `flashinfer-jit-cache==0.6.15.post1+cu130` and enables the setting
    (`--build-arg ENABLE_FLASHINFER=false` to opt out). This is untested on real Linux
    hardware so far.
- `GET /api/admin/settings` reports `attention_backend` / `attention_backend_note`
  (shown in the admin runtime card). `PUT` rejects unknown attention implementations.
- Request `metadata` accepts `pad_duration`, `fade_duration` and `normalize_text`. These
  are new generate() options in omnivoice >= 0.2 and are only forwarded when set.
  `normalize_text` is dropped unless the request has an explicit language and the
  normaliser it needs is installed.
- `requirements-lock.txt` re-synced with the live env: transformers 5.10.2,
  huggingface_hub 1.18.0, gradio 6.17.3 and 13 more drifted pins.
- Dockerfile: fixed a stray `\r` that ended the runtime `ENV` block early, so
  `OPENBLAS_NUM_THREADS` was parsed as an instruction.

### Fixed — review findings on the 0.2.1 upgrade and the text optimizer

- `metadata.normalize_text` is gated on the language omnivoice itself resolves, so
  `de-DE`, `en-US` or unknown tags no longer fail the batch with an ImportError
  (WeTextProcessing missing); the flag is ignored instead. `num2words` is now a
  dependency, so the flag works for de/fr/... (bare integers).
- `attention_implementation: eager` converts OmniVoice's bool mask into an additive
  mask; before, padded keys were attended to (+1/+0 bias) in every CFG batch.
- `metadata.pad_duration` (0-2 s) and `fade_duration` (0-1 s) are validated: `Infinity`,
  huge or non-numeric values return `422` instead of failing or allocating hours of
  audio. An invalid `metadata.text_optimization` (including `"llm"`) is `422` too, like
  the top-level field (was `400`).
- Text optimizer:
  - `Auto` / no language no longer binds Dutch, Polish, Italian, French, Spanish,
    Portuguese, Turkish or Russian text to German because of a `24.09.2026` date or a
    `1.234,56` amount; German/English function words now bind `Auto` text without
    notation (`binding_origin` `text_words` / `other_language`).
  - Only OmniVoice control spans (non-verbal tags, ARPAbet pronunciations) are held
    out; citations, checkboxes and editorial brackets are optimized as in the TS code.
    Placeholders avoid private-use characters already in the text, so one U+F8FF no
    longer disables tag protection.
  - CRLF / CR / U+2028 / U+2029 line breaks are normalised, so a heading followed by a
    Windows blank line stays its own sentence.
  - JS `/i` semantics: Turkish `İ`/`ı`, `ſ`, `K` and `ẞ` no longer fold like Python's
    IGNORECASE; parity with the TS golden still holds for all 6120 records.
  - A 5 s budget bounds the rule passes (number-dense input was quadratic, 12 s for
    6000 characters); on timeout the raw text is spoken (`binding_origin: timeout`).
    Matching releases the GIL.
  - The dry run shares the submit path: empty input and input that optimizes to
    nothing return `400`, rule errors fall back to the raw text. The admin preview
    shows the raw text when the effective mode is `off`.
  - `normalize_text` is dropped only when the optimizer actually rewrote the text.
- `GET /v1/jobs/{job_id}/audio` sends `X-Text-Optimization`, and CORS exposes it.

### Added — spoken-text optimization for German and English

New request field `text_optimization` on `/v1/audio/speech`, `/api/v1/synthesize`,
`/api/v1/synthesize/stream` and `/v1/jobs`. With `"deterministic"` (or `true`) the
server rewrites the input into its spoken form before sentence splitting. Dates,
times, durations, ranges, numbers, currency, units, phone numbers, IPs, versions
and list markers become words; full URLs become their domain; Markdown, emoji and
stack-trace frames are removed; abbreviations are expanded and known acronyms are
spelled.

- The rules are a Python port of the Genesis3 deterministic TTS pipeline
  (`buildDeterministicTtsFallback`, about 140 passes) in
  `backend/src/omnivoice_tts_server/text_optimizer/`. Rule names
  (`applied_rules`) are the same as in Genesis. A small JS-regex layer on the
  `regex` package keeps JavaScript semantics, for example ASCII-only `\d`, `\w`
  and `\b`.
- Parity: the port reproduces the TS outputs for all 6120 golden records (1530
  inputs from the Genesis sweep corpus, the TS unit tests and OmniVoice extras, in
  de/en and floor/final) and all 15347 per-stage records. It also passes the 517
  replayed assertions of the ported TS unit tests.
- Language: an explicit de/en language uses that rule set. `Auto` binds the
  language from language-specific notation in the text. Other languages, and text
  with no such notation, stay unchanged.
- OmniVoice inline tags (`[laughter]`, `[B EY1 S]`) are protected and come back
  verbatim. Blank lines become single newlines, so a heading stays its own
  sentence. `input`, `ref_text` and `instructions` are never rewritten.
- The result is in the synthesize response, the admin job detail and the NDJSON
  `start` event (`text_optimization` with `spoken_text`). `/v1/audio/speech`
  sends an `X-Text-Optimization` header.
- New admin setting `text_optimization_default` (`off` | `deterministic`,
  default `off`). It applies only to public requests without the field.
  Benchmark, WER and finetune jobs stay off, so WER still compares against the
  digit reference.
- Dry run: `POST /api/v1/text/optimize` (API-key gate) and
  `POST /api/admin/text/optimize`. Admin Quick Synthesis has a mode switch and a
  "Text-Vorschau" button.
- Clients that do not send the field get the same sentences as before.
- When the optimizer bound German or English, a `metadata.normalize_text` flag is
  dropped before batching, so omnivoice does not normalise the already spoken text a
  second time.
- `regex` is now a declared dependency (it was already installed via
  `transformers`).

### Fixed — retained job audio and idle RAM

A finished job kept its audio two or three times in RAM for the whole retention
(up to 500 jobs / 7 days). The store was bounded by job count, not by size, so
many long jobs could grow it without limit.

- The PCM parts are freed once `final_audio` is built. Failed and cancelled jobs
  free them too.
- Only the stream queue an endpoint reads is filled: NDJSON events for
  `/api/v1/synthesize/stream`, raw PCM for streaming `/v1/audio/speech`. Before,
  every streaming job also filled the other queue, and nobody drained it. Jobs
  with no stream reader (`/v1/jobs` with `stream: true`, benchmarks) buffer
  nothing. When a stream ends or the client disconnects, the queue is emptied.
- New setting `max_retained_audio_mb` (default 256,
  `OMNIVOICE_TTS_MAX_RETAINED_AUDIO_MB`, `0` = unlimited) caps the audio kept for
  finished jobs. Above the cap, the least recently used jobs (completion or last
  download) lose their audio. The job stays in the job list, and its download
  returns `410 Gone`. The newest job and jobs finished in the last 60 s always
  keep their audio, so waiting callers and poll-then-download clients still get
  theirs.
- The startup warmup runs under `torch.inference_mode()`, like real requests.
  Before, it built autograd state.
- `start_server.bat` and the Dockerfile set `OPENBLAS_NUM_THREADS=4`. numpy/scipy
  OpenBLAS started ~24 threads at import, and each committed 32 MiB it never
  used (~1.5 GB commit, no RAM). Runtime does not change.

### Changed — VRAM budget 7000 MB

The RTX 4090 is shared with Whisper, EMBED and DIA, so the default
`vram_budget_mb` drops from 10000 to 7000. Values saved in
`data/runtime_settings.json` still take precedence.

- At 7000 MB the scheduler caps one batch at ~95 s of estimated audio and one
  sequence at 1587 chars. Before, the caps were ~167 s and 2777 chars.
- Measured on the 4090 (Base + `Sonja`, bf16, compile on, batch 6):
  - Six ~400-char sentences now run as batches of 4 + 2 instead of one batch
    of 6. Peak VRAM on the OmniVoice process fell from 5.9 GB to 4.7 GB, and
    wall time stayed the same (4.0 s for 168 s of audio).
  - The highest peak left is a batch of six ~265-char sentences (111 s of
    audio) at ~5.1 GB.
  - Short texts and mixed concurrent loads did not change.
- The capacity constants (3000 MB + 42 MB per audio second, 0.06 s per char)
  stay conservative. On the 4090 the model is resident at ~2.4 GB and a batch
  adds ~21-24 MB per second of audio, so real peaks stay well below the budget.

### Fixed — per-batch latency and recompile stalls

Measured on the RTX 4090 with Base + `Sonja`, bf16, compile on, trim on:

- The per-batch VRAM trim (`cuda_memory_trim_after_batch`) no longer runs a full
  `gc.collect()`. It walked ~700k tracked objects (~215 ms) on every batch and
  freed no VRAM, because batch tensors are released by refcount. `empty_cache()`
  still runs and returns the reserved pool to the same 2.1 GB as before.
  One short sentence went from ~600 ms to ~290 ms, a batch of 4 from ~1310 ms to
  ~840 ms. Audio output is unchanged. Unload and the admin "free memory" action
  still collect garbage.
- A failed request (unknown voice, missing `ref_text`, ...) no longer resets the
  torch.compile/dynamo caches. The reset made the next request re-trace and
  recompile the LLM (~35 s). Only a CUDA out-of-memory error still resets them.

### Changed — runtime defaults

Fresh installs now start with the tuned production settings. Values already saved
from the admin panel (`data/runtime_settings.json`) still win. Installs that never
saved settings (no such file, e.g. env-only Docker volumes) switch to these
defaults on the next start and need a `Sonja` voice profile or another default voice.

- Default model `k2-fsa/OmniVoice-Base` with default voice `Sonja`.
- `bfloat16`, `compile_model` on, `cuda_memory_trim_after_batch` on,
  `allow_model_downloads` on (also in `start_server.bat`).
- `max_parallel_requests` 8, `max_batch_size` 8, `batch_wait_ms` 0,
  `vram_budget_mb` 10000, `max_input_chars` 25000.
- Generation: `num_step` 18, `guidance_scale` 2.0, `t_shift` 0.1,
  `position_temperature` 5.0, `class_temperature` 0.0, `audio_chunk_duration` 30.1,
  `audio_chunk_threshold` 30.0, `denoise`/`preprocess_prompt`/`postprocess_output` on.
- WER `vllm_model` defaults to `Qwen/Qwen3.6-35B-A3B-FP8`.

### Added — shipped voice preset "Sonja"

- The `Sonja` clone profile (24 kHz reference WAV + ref_text) ships in
  `omnivoice_tts_server/voice_presets/` and is seeded into the voice store on
  startup, once per data dir. A profile already named `Sonja` is left alone, and a
  deleted preset stays deleted (`data/voice_presets_seeded.json`).

### Fixed — default voice for Base

- Base requests without a voice (e.g. OpenAI stock voices like `alloy`) now clone
  the configured default voice profile instead of failing with HTTP 400.
- The built-in `Auto Voice` sent without an explicit model is rendered as AutoVoice
  on the shared checkpoint while Base is active, instead of failing with HTTP 400.
- The admin VRAM estimate used the stale 11.5 GB model base; it now mirrors
  `capacity.py` (3 GB), so the shown peak/limits match what the server enforces.

### Finetune panel — self-generated training data + trainer (admin-only)

Two new admin-gated tabs ("Data Generation" and "Training") for nudging the
OmniVoice model on cases it stumbles on (e.g. German abbreviations like "GmbH").

- **Data Generation:** a persisted domain list (topics), manual or LLM-generated
  ("N more, exclude existing"); per-domain batched sentence generation with dedup;
  a self-generation run that, per (voice, sentence), synthesizes with a seed,
  transcribes via the configured Whisper/ASR server, scores WER, and retries with a
  new seed until it passes or hits `max_attempts` (default 10). Accepted clips land
  under `data/finetune/train/<voice>/` as `clip_NNNN.wav` + matching `.txt`
  (+ `voice_sample_<name>.wav`). Voices per run are selectable: cloned saved voices
  (Base), AutoVoice, or both. A human-eval browser plays clips and deletes wrong
  ones (removing audio + transcript). Reuses the existing vLLM/Whisper clients and
  WER scorer from the WER benchmark.
- **Training:** a CPU/GPU preprocess step (audio → Higgs codec-token cache via the
  bundled `omnivoice` `extract_audio_tokens`), then a full finetune via the bundled
  `omnivoice` trainer launched as a subprocess (`init_from_checkpoint` from the base,
  `sdpa` attention by default, bf16, low LR), with live loss/step/ETA progress.
  Resulting checkpoints can be promoted to `models/Custom-<name>/` and become
  selectable models (`local/Custom-<name>`) loadable via the existing model-ops.
- New admin endpoints under `POST/GET/DELETE /api/admin/finetune/*` (domains,
  sentence/domain generation, generate run + SSE/status, clip browser, preprocess +
  train + status/stream/cancel, checkpoints + promote). New setting
  `OMNIVOICE_TTS_FINETUNE_AUDIO_TOKENIZER` (default `eustlb/higgs-audio-v2-tokenizer`).
- Conservative path adds no new dependencies (`omnivoice`, `accelerate`,
  `webdataset`, `transformers` already present).

### Fixed

- `apiFetch` (frontend) now types its `body` as `unknown`, clearing the
  pre-existing TypeScript errors at JSON-body call sites; `tsc --noEmit` is clean.

## [0.2.0] - 2026-06-10

### Open WebUI / OpenAI compatibility

- `POST /v1/audio/speech` now tolerates stock OpenAI client configs: alias
  models (`tts-1`, `tts-1-hd`, `gpt-4o-mini-tts`, ...) and unknown ids fall
  back to the active model instead of failing at load time; supported model
  ids match case-insensitively.
- Voices resolve case-insensitively against built-in voices and saved voice
  profiles (by id or name). Standard OpenAI voice names (`alloy`, `echo`,
  `fable`, ...) map to the default voice; unknown voices return 404.
- A resolved custom voice profile automatically routes the request to the
  `k2-fsa/OmniVoice-Base` voice-clone alias, so Open WebUI can use saved
  voices without knowing OmniVoice model aliases.
- `GET /v1/audio/models` (new) returns `{ "models": [...] }` and
  `GET /v1/audio/voices` returns `{ "voices": [...] }` — the exact shapes
  Open WebUI reads from custom OpenAI-compatible TTS endpoints.
- `GET /v1/models` now returns the OpenAI list shape
  `{ "object": "list", "data": [...] }`; the previous plain
  `ModelInfo[]` list moved to `GET /api/v1/models` (demo UI updated).
- `GET /v1/voices` returns an OpenAI-style list object with both `data` and
  `voices` keys.

### API

- Added `GET /v1/audio/languages` (+ alias `GET /api/v1/languages`) returning the
  supported synthesis languages (`Auto` + the curated language set), parallel to
  `GET /v1/audio/voices`. Stops clients that probe this endpoint from getting 404s.

### Synthesis language

- Demo and Admin Quick Synthesis now expose a language dropdown (default `Auto`)
  instead of always sending `language: "Auto"`. Options come from the shared
  `SYNTH_LANGUAGE_OPTIONS` set that mirrors `GET /api/v1/languages`.
- Backend now maps the curated UI labels (`Deutsch`, `Français`, …) to the ISO
  codes OmniVoice's `generate(language=...)` resolves (`de`, `fr`, …). Previously
  only `Auto` and `English` took effect; the other localized labels were unknown
  to the model and silently fell back to language-agnostic mode.

### Hardening / Stability

- Alias-reload fix: loaded models are cached on the resolved checkpoint instead
  of the alias, so switching between AutoVoice / VoiceDesign / Base no longer
  reloads identical weights.
- `torch.compile` now uses `dynamic=True` so varying batch sizes no longer
  trigger recompiles.
- Job-retention reaper with bounded eviction (`retention_days` +
  `max_retained_jobs`).
- Streaming endpoints detect client disconnect and cancel the job.
- `wait_for_completion` uses `job_condition` instead of busy-polling.
- CORS `allow_credentials` disabled when the origin is a wildcard.
- `submit()` validation errors map to HTTP 400; only a full queue returns 429.
- Constant-time admin-key comparison.
- `benchmark_runs` capped; background tasks tracked and cancelled on shutdown.
- Favicon requests return 204; uvicorn "Invalid HTTP request received" log
  noise filtered.
- Admin benchmark polling only runs while a run is active and honors
  `poll_interval_ms` (previously a 1s flood).

### Audiobook chunking

- `audio_chunk_threshold` / `audio_chunk_duration` validation caps raised to
  3600s so internal chunking can be effectively disabled for continuous
  prosody.
- `capacity.py` `MODEL_RESIDENT_MB` corrected from 11500 to 3000 (the old value
  was reserved-cache and over-chunked long texts).

### Settings presets

- Save / load / delete named parameter sets via
  `GET/PUT/DELETE /api/admin/settings/presets`, stored in
  `data/settings_presets.json`, with matching admin UI controls.

### VRAM

- `cuda_memory_trim_after_batch` releases the reserved CUDA pool after batches;
  the trim also runs right after the startup warmup so idle VRAM is low
  immediately.
- Startup warmup uses a representative ~20-word sentence.
- `start_server.bat` sets
  `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.8,max_split_size_mb:256`.
- New capacity module: `vram_budget_mb` + `max_input_chars` derive
  `max_chars_per_chunk` and a per-batch audio-second budget (`capacity.py`).
- Net effect: idle GPU footprint dropped from ~13GB to ~3-4GB.

### fp8

- Experimental fp8 dtype option (`FineGrainedFP8Config`) with a
  kernels-availability gate and automatic bf16 fallback, selectable in the
  admin Dtype dropdown.

### Tooling

- `start_all.bat` launcher starts the backend (:8091) and the frontend dev
  server (:5181) in named windows, with clean window titles.
- Diagnostic benchmark scripts under `tools/benchmarks/`.

### Audio export

- Demo and Admin generated-audio downloads now request MP3 output for easier
  sharing. Backend export supports `response_format="mp3"` and
  `?format=mp3`, using system FFmpeg or `imageio-ffmpeg`.
