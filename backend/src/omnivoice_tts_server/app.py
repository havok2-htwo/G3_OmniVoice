from __future__ import annotations

import asyncio
import logging
import math
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from . import g3_debug
from .api.router_v2 import router as api_router
from .capacity import capacity_summary
from .config import Settings, get_settings, snapshot_engine_fields
from .engines import (
    EngineSwitcher,
    apply_startup_engine_values,
    engine_spec,
    fix_active_model,
    fix_loaded_models,
    uses_voice_profiles,
)
from .domain.state import InMemoryStore, VoiceRevisionMismatch
from .finetune import FinetuneService, FinetuneTrainer
from .finetune.registry import seed_supported_models
from .g3_load import LoadMiddleware, add_load_route, configure_load_meter
from .g3_tls import add_ports_routes, add_tls_route
from .model_routing import ModelNotLoadedError
from .presets import FIRST_START_PRESET, apply_first_start_preset
from .runtime_v2 import build_synthesizer
from .security import authorize_api_key, prune_login_failures, require_admin
from .services_v2 import (
    BenchmarkService,
    EventHub,
    QueueService,
    StatsService,
    TranscriptionService,
    WerBenchmarkService,
    spawn_tracked_task,
)
from .text_optimizer.de import forget_last_text
from .voice_presets import seed_voice_presets

logger = logging.getLogger('omnivoice_tts_server')


class _DropInvalidHTTPRequestWarning(logging.Filter):
    """uvicorn/h11 logs 'Invalid HTTP request received' for non-HTTP bytes hitting the
    port (e.g. a TLS handshake to the plaintext port, or LAN scanners). Verified benign:
    our response framing and HTTP/1.1 keep-alive are correct (a standard client reusing a
    connection succeeds), so this is external noise, not an app bug. Drop just this record
    so it stops flooding the log while keeping every other uvicorn warning."""

    def filter(self, record: logging.LogRecord) -> bool:
        return 'Invalid HTTP request received' not in record.getMessage()


_LOG_FILTER_INSTALLED = False


def _install_uvicorn_log_filter() -> None:
    global _LOG_FILTER_INSTALLED
    if _LOG_FILTER_INSTALLED:
        return
    logging.getLogger('uvicorn.error').addFilter(_DropInvalidHTTPRequestWarning())
    _LOG_FILTER_INSTALLED = True


def configure_frontend(app: FastAPI, settings: Settings) -> None:
    frontend_root = settings.frontend_dist_dir.resolve()
    index_file = frontend_root / 'index.html'
    admin_file = frontend_root / 'admin.html'
    assets_dir = frontend_root / 'assets'

    if not index_file.exists():
        logger.info('frontend dist not found path=%s', frontend_root)
        return

    if assets_dir.is_dir():
        app.mount('/assets', StaticFiles(directory=assets_dir), name='frontend-assets')

    logger.info('frontend dist enabled path=%s', frontend_root)

    @app.get('/favicon.ico', include_in_schema=False)
    async def frontend_favicon() -> Response:
        icon = frontend_root / 'favicon.ico'
        if icon.is_file():
            return FileResponse(icon)
        # No icon shipped: 204 so browsers stop logging a 404 on every page load.
        return Response(status_code=204)

    @app.get('/', include_in_schema=False)
    async def frontend_index() -> FileResponse:
        return FileResponse(index_file)

    @app.get('/admin', include_in_schema=False)
    async def frontend_admin() -> FileResponse:
        return FileResponse(admin_file if admin_file.exists() else index_file)

    @app.get('/{full_path:path}', include_in_schema=False)
    async def frontend_spa(full_path: str) -> FileResponse:
        if (
            full_path == 'v1'
            or full_path.startswith('v1/')
            or full_path == 'api'
            or full_path.startswith('api/')
        ):
            raise HTTPException(status_code=404, detail='Not found')

        requested_path = (frontend_root / full_path).resolve()
        if requested_path.is_file() and requested_path.is_relative_to(frontend_root):
            return FileResponse(requested_path)

        raise HTTPException(status_code=404, detail='Not found')


# Work routes measured by the load meter (exact paths). /v1/jobs is counted per job by the queue instead.
LOAD_METERED_PATHS = (
    '/v1/audio/speech',
    '/api/v1/synthesize',
    '/api/v1/synthesize/stream',
    '/api/v1/text/optimize',
)


# What the admin page says about debug recording: what debug.log and the memory hold while it is on.
DEBUG_RECORDS = (
    'the texts to speak and reference transcripts, sender (IP address), voices, times and error messages; '
    'finished jobs keep their audio in memory until the retention limits'
)


async def _forget_old_requests(app: FastAPI, max_age_s: float) -> None:
    """Debug off: forget what single requests left in memory longer than max_age_s ago. Runs in the event loop, which
    owns the jobs and runs. Saved voices, settings, keys and finetune data are not touched."""
    state = app.state
    async with state.store.job_condition:
        state.store.drop_ended_jobs(max_age_s)
        state.store.drop_old_measurements(max_age_s)
    state.benchmark_service.forget_texts(max_age_s)
    state.wer_benchmark_service.forget_texts(max_age_s)
    forget_last_text()
    # Phonon and the mock keep no voice prompts.
    prune_prompts = getattr(state.synthesizer, 'prune_request_prompts', None)
    if callable(prune_prompts):
        prune_prompts(max_age_s)


def _json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items() if key != 'ref_audio'}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def create_app(settings: Settings | None = None) -> FastAPI:
    first_start = None
    if settings is None:
        settings = get_settings()
        # Only the real server settings get the first-start tier; an explicit Settings
        # (tests, tools) is used as given.
        first_start = apply_first_start_preset(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        _install_uvicorn_log_filter()
        if first_start is not None:
            logger.info(
                "startup first start: no saved settings, applied the '%s' preset (env kept: %s)",
                FIRST_START_PRESET,
                ', '.join(first_start['env_kept']) or 'none',
            )
        settings.models_root_dir.mkdir(parents=True, exist_ok=True)
        store = InMemoryStore(max_queue_size=settings.max_queue_size)
        store.load_secrets(settings.data_dir)
        backend = settings.runtime_backend.lower()
        spec = engine_spec(backend)
        # Voice profiles are clone prompts for OmniVoice and Ming; a Phonon server resolves voices from its own
        # catalog instead.
        profiles_active = uses_voice_profiles(backend)
        if profiles_active:
            store.load_voices(settings.data_dir)
            try:
                seed_voice_presets(store, settings.data_dir)
            except (OSError, ValueError) as exc:
                logger.warning('voice presets not seeded: %s', g3_debug.describe(exc))
        # Re-seed the model list with any promoted custom finetune checkpoints so they are
        # selectable and the existing model-ops endpoints can load them (OmniVoice ids only).
        seed_supported_models(settings)
        # A saved active_model the list does not contain (e.g. another engine's alias) falls back to OmniVoice-Base.
        fix_active_model(settings)
        # The models to load and serve: an old settings file without loaded_models serves [active_model] as before.
        fix_loaded_models(settings)
        apply_startup_engine_values(settings)
        # The OmniVoice values of the fields another engine's build_synthesizer rewrites; restored on a switch.
        engine_baseline = snapshot_engine_fields(settings)
        store.active_model = settings.active_model
        events = EventHub(store)
        synthesizer = build_synthesizer(settings, store)
        queue_service = QueueService(store, synthesizer, events, settings)
        # Jobs nobody waits for over HTTP (POST /v1/jobs, benchmarks, finetune data) count on GET /v1/load here.
        queue_service.load_tracker = load_tracker
        stats_service = StatsService(settings)
        transcription_service = TranscriptionService(settings)
        benchmark_service = BenchmarkService(store, queue_service, events, settings)
        wer_benchmark_service = WerBenchmarkService(store, queue_service, transcription_service, events, settings)
        finetune_service = FinetuneService(store, queue_service, transcription_service, wer_benchmark_service, events, settings)
        finetune_trainer = FinetuneTrainer(store, settings, events, synthesizer)
        app.state.settings = settings
        app.state.store = store
        app.state.events = events
        app.state.synthesizer = synthesizer
        app.state.queue_service = queue_service
        app.state.stats_service = stats_service
        app.state.transcription_service = transcription_service
        app.state.benchmark_service = benchmark_service
        app.state.wer_benchmark_service = wer_benchmark_service
        app.state.finetune_service = finetune_service
        app.state.finetune_trainer = finetune_trainer
        engine_switcher = EngineSwitcher(app.state, engine_baseline)
        engine_switcher.voice_profiles_active = profiles_active
        # Never persist this engine's own alias as active_model (and Phonon's default voice).
        engine_switcher.apply_persist_overrides()
        app.state.engine_switcher = engine_switcher
        # Users/sessions/api_keys are seeded + pruned by store.load_secrets() above
        # (default admin/admin on a fresh deploy, forced password change on first login).
        logger.info(
            'startup runtime_backend=%s host=%s port=%s models_root=%s active_model=%s loaded_models=%s allow_downloads=%s default_voice=%s supported_models=%s',
            settings.runtime_backend,
            settings.host,
            settings.port,
            settings.models_root_dir,
            settings.active_model,
            ', '.join(entry['id'] for entry in settings.loaded_models),
            settings.allow_model_downloads,
            settings.default_voice,
            ', '.join(settings.supported_models),
        )
        logger.info('startup frontend_dist=%s', settings.frontend_dist_dir)
        await queue_service.start_worker()
        logger.info('startup worker_state=%s queue_limit=%s', store.worker_state, settings.max_queue_size)
        cap = capacity_summary(getattr(settings, 'vram_budget_mb', 0))
        if cap['vram_budget_mb'] > 0:
            logger.info(
                'startup vram_budget_mb=%s -> max_batch_audio_s=%.0f max_chars_per_chunk=%s est_peak_vram_mb=%s max_input_chars=%s',
                cap['vram_budget_mb'], cap['max_batch_audio_seconds'], cap['max_chars_per_chunk'],
                cap['estimated_peak_vram_mb'], getattr(settings, 'max_input_chars', 0),
            )
        else:
            logger.info('startup vram budgeting disabled (vram_budget_mb=0)')

        async def _job_reaper() -> None:
            # Backstop for the per-batch prune: evicts terminal jobs even while idle so
            # store.jobs / final_audio never grow unbounded. retention_days only matters while debug is on: with
            # debug off finished jobs are gone after 5 minutes (_forget_old_requests).
            while True:
                await asyncio.sleep(120)
                async with store.job_condition:
                    removed = store.prune_terminal_jobs(
                        retention_days=settings.retention_days,
                        max_retained_jobs=settings.max_retained_jobs,
                        max_retained_audio_bytes=settings.max_retained_audio_mb * 1024 * 1024,
                    )
                if removed:
                    logger.info('job reaper evicted %s terminal jobs', removed)

        spawn_tracked_task(store, _job_reaper(), label='job-reaper')

        # Debug off (the default): nothing about single requests outlives 5 minutes. The module's thread calls every
        # 10 s; the work itself runs in this loop, so start() and stop() must not block it.
        loop = asyncio.get_running_loop()
        g3_debug.configure(
            settings.data_dir,
            records=DEBUG_RECORDS,
            prune=[lambda age: asyncio.run_coroutine_threadsafe(_forget_old_requests(app, age), loop).result(10)],
            always=[lambda: prune_login_failures(app.state)],
        )
        await asyncio.to_thread(g3_debug.start)

        # Pre-load the configured models at startup (default first) so the first real request is never cold.
        # Also primes torch.compile / Triton kernel cache via a warmup inference pass per model.
        if spec is not None and spec.preload and backend != 'mock' and settings.active_model:
            apply_loaded = getattr(synthesizer, 'apply_loaded_models', None)
            if callable(apply_loaded):
                logger.info('startup pre-loading models=%s', ', '.join(entry['id'] for entry in settings.loaded_models))
                # A model that fails is logged and reported as not loaded; it never blocks the others.
                await apply_loaded()
            else:
                try:
                    logger.info('startup pre-loading model=%s', settings.active_model)
                    await synthesizer.ensure_model(settings.active_model)
                    logger.info('startup model ready model=%s', settings.active_model)
                except Exception as exc:
                    logger.warning('startup model pre-load failed (non-critical): %s', exc)

        try:
            yield
        finally:
            logger.info('shutdown requested')
            await queue_service.stop_worker()
            pending = list(store.background_tasks)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            store.save_secrets(settings.data_dir)
            # Only when the profiles are loaded: saving an empty set (Phonon mode) would wipe voice_profiles.json.
            if engine_switcher.voice_profiles_active:
                store.save_voices(settings.data_dir)
            await asyncio.to_thread(g3_debug.stop)
            logger.info('shutdown complete')

    app = FastAPI(title=settings.app_name, lifespan=lifespan)

    def _tts_queue_depth() -> int:
        store = getattr(app.state, 'store', None)
        return store.queue_depth() if store is not None else 0

    # GET /v1/load (shared G3 load meter, schema 1): busy/requests per window, own vs. other senders, card load.
    # Synchronous and streaming speech routes count until their last byte; POST /v1/jobs returns at once, so its job
    # is counted by the queue until it ends (QueueService.load_tracker) and the route itself is not measured.
    load_tracker = configure_load_meter('tts', queue_probe=_tts_queue_depth)
    app.state.load_tracker = load_tracker
    # Admin auth uses same-origin browser session cookies. Public API clients may be
    # cross-origin, but they must not receive credentialed wildcard CORS responses.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=['*'],
        allow_credentials=False,
        allow_methods=['*'],
        allow_headers=['*'],
        # Browser clients on other origins may read what was actually spoken.
        expose_headers=['X-Text-Optimization'],
    )

    @app.middleware('http')
    async def log_requests(request: Request, call_next):
        started = time.perf_counter()
        client = request.client.host if request.client else '-'
        origin = request.headers.get('origin', '-')
        auth = 'yes' if (
            request.headers.get('authorization')
            or request.headers.get('x-admin-key')
            or request.cookies.get('g3_omnivoice_session')
        ) else 'no'
        try:
            response = await call_next(request)
        except Exception:
            # The route pattern, not the path: a path can hold the id of a job or a voice. The address is in debug.log.
            route = getattr(request.scope.get('route'), 'path', '-')
            duration_ms = int((time.perf_counter() - started) * 1000)
            logger.exception('request error method=%s route=%s duration_ms=%s', request.method, route, duration_ms)
            g3_debug.write(
                'request_error', client=client, origin=origin, auth=auth, method=request.method,
                path=request.url.path, duration_ms=duration_ms,
            )
            raise
        g3_debug.write(
            'request', client=client, origin=origin, auth=auth, method=request.method, path=request.url.path,
            status=response.status_code, duration_ms=int((time.perf_counter() - started) * 1000),
        )
        return response

    app.add_middleware(LoadMiddleware, tracker=load_tracker, paths=LOAD_METERED_PATHS)
    app.include_router(api_router)
    # Same gate as GET /v1/models; registered before the frontend catch-all route.
    add_load_route(app, authorize=authorize_api_key, tracker=load_tracker)
    # GET /v1/tls (shared G3 module, schema 1): HTTPS access of this service, public data only, no key.
    add_tls_route(app)
    # GET/PUT /api/admin/ports (same module): the HTTP and HTTPS port, and changing the latter while the server runs.
    add_ports_routes(app, authorize=require_admin)
    # GET/PUT /api/admin/debug (shared G3 module): the debug switch of the admin page.
    g3_debug.add_debug_routes(app, authorize=require_admin)
    configure_frontend(app, settings)

    @app.exception_handler(ModelNotLoadedError)
    async def model_not_loaded_handler(_: Request, exc: ModelNotLoadedError):
        # A model the admin did not load: refused, never loaded on request.
        return JSONResponse(status_code=404, content=exc.payload())

    @app.exception_handler(VoiceRevisionMismatch)
    async def voice_revision_mismatch_handler(_: Request, exc: VoiceRevisionMismatch):
        return JSONResponse(status_code=409, content={'error': 'voice_revision_mismatch'})

    @app.exception_handler(KeyError)
    async def key_error_handler(_: Request, exc: KeyError):
        return JSONResponse(status_code=404, content={'detail': str(exc) or 'Not found'})

    @app.exception_handler(RequestValidationError)
    async def request_validation_error_handler(_: Request, exc: RequestValidationError):
        # A field error may hold the recording itself. Object errors may hold it by key.
        # Keep _json_safe here as Starlette's JSON parser also accepts non-finite floats.
        errors = [
            {key: value for key, value in error.items() if key != 'input'} if 'ref_audio' in error.get('loc', ()) else error
            for error in exc.errors()
        ]
        return JSONResponse(status_code=422, content={'detail': _json_safe(jsonable_encoder(errors))})

    return app
