from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from .. import g3_debug
from ..audio8.variants import AUDIO8_VARIANTS
from ..passwords import build_pbkdf2_hash, verify_pbkdf2_hash
from .models import JobStatus, SpeechRequest

# --- auth configuration ---
SESSION_TTL_SECONDS = 7 * 24 * 3600  # 7 days
DEFAULT_ADMIN_USERNAME = "admin"
DEFAULT_ADMIN_PASSWORD = "admin"
API_KEY_PREFIX = "omnivoice_tts"
SECRETS_VERSION = 2

# --- job stream consumers (JobRecord.stream_consumer) ---
STREAM_EVENTS = 'events'
STREAM_CHUNKS = 'chunks'

# Finished jobs younger than this keep their audio even above the byte cap, so a caller
# that is just being woken (wait_for_completion) or polls-then-downloads still finds it.
AUDIO_EVICTION_GRACE_SECONDS = 60


def _json_load(path: Path) -> dict[str, Any] | list[Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))

def _json_dump(path: Path, payload: Any, *, private: bool = False) -> None:
    """Write atomically: a crash mid-write leaves the old file, never a truncated one. private -> mode 0600."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    data = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, 'O_BINARY', 0)
    fd = os.open(tmp, flags, 0o600 if private else 0o644)
    try:
        with os.fdopen(fd, 'wb') as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if private:
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise

logger = logging.getLogger(__name__)

def utcnow() -> datetime:
    return datetime.now(timezone.utc)

def new_id(prefix: str) -> str:
    return f'{prefix}_{uuid4().hex[:12]}'

def hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()

def generate_api_key() -> str:
    return f'{API_KEY_PREFIX}_{secrets.token_urlsafe(24)}'


_dummy_password_hash: str | None = None


def _dummy_hash() -> str:
    global _dummy_password_hash
    if _dummy_password_hash is None:
        _dummy_password_hash = build_pbkdf2_hash(secrets.token_urlsafe(16))
    return _dummy_password_hash


def api_key_hint(raw_key: str) -> str:
    """Masked preview stored at creation: prefix, first 4 and last 4 characters of the random part."""
    prefix = f'{API_KEY_PREFIX}_'
    body = raw_key[len(prefix):] if raw_key.startswith(prefix) else raw_key
    return f'{prefix}{body[:4]}…{body[-4:]}'


# Usage counters are written at most this often (seconds), never once per request.
API_KEY_USAGE_FLUSH_SECONDS = 5.0

# --- per-engine voice seeds (VoiceProfileRecord) ---
# Engines a voice profile can store a best seed for. The OmniVoice seed lives in VoiceProfileRecord.seed (the field
# every older profile, preset and PATCH client uses); the others in engine_seeds.
SEED_ENGINES = ('omnivoice', 'ming', 'phonon', *AUDIO8_VARIANTS)
MAX_SEED = 2_147_483_647


def seed_engine_key(engine: str | None) -> str | None:
    """The seed slot an engine reads ('mock' renders like OmniVoice); None for an unknown engine."""
    key = str(engine or '').strip().lower()
    if key == 'mock':
        return 'omnivoice'
    return key if key in SEED_ENGINES else None


def clean_engine_seeds(value: Any) -> dict[str, int]:
    """engine_seeds as read from a file: known non-OmniVoice engines with a valid seed, anything else dropped."""
    if not isinstance(value, dict):
        return {}
    cleaned: dict[str, int] = {}
    for engine, seed in value.items():
        key = seed_engine_key(engine)
        if key is None or key == 'omnivoice' or isinstance(seed, bool) or not isinstance(seed, int):
            continue
        if 0 <= seed <= MAX_SEED:
            cleaned[key] = seed
    return cleaned


def _parse_day(value: Any) -> date | None:
    """Only the day of an ISO timestamp, in the server's time zone; a plain day (2026-12-28) stays as it is."""
    parsed = _parse_iso(value)
    if parsed is None:
        return None
    return parsed.date() if len(str(value)) == 10 else parsed.astimezone().date()


def _parse_iso(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except (ValueError, TypeError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


@dataclass
class ApiKeyRecord:
    key_id: str
    name: str
    key_hash: str
    created_at: datetime
    last_used_at: date | None = None  # only the day: the time would tell about a single request
    disabled: bool = False
    alias: str = ""
    total_seconds_processed: float = 0.0
    request_count: int = 0
    hint: str | None = None


@dataclass
class VoiceProfileRecord:
    voice_id: str
    name: str
    source: str
    created_at: datetime
    audio_bytes: bytes | None = None
    content_type: str | None = None
    filename: str | None = None
    ref_text: str | None = None
    consent: bool = False
    # Seed used when a request for this voice sends none (the WER-benchmarked seed of a shipped preset). This is
    # the OmniVoice seed; a seed only fits the engine it was benchmarked on.
    seed: int | None = None
    # The best seeds for the other engines (ming, phonon, audio8_*), same meaning as seed.
    engine_seeds: dict[str, int] = field(default_factory=dict)

    revision: str = field(default_factory=lambda: uuid4().hex, init=False)
    _revision_material: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._revision_material = self._material_fingerprint()

    def _material_fingerprint(self) -> str:
        # Bind the persisted token to both metadata and the separate WAV file.
        material = json.dumps([
            self.voice_id, self.name, self.source, self.ref_text,
            hashlib.sha256(self.audio_bytes).hexdigest() if self.audio_bytes is not None else None,
        ])
        return hashlib.sha256(material.encode('utf-8')).hexdigest()

    def refresh_revision(self) -> None:
        material = self._material_fingerprint()
        if material != self._revision_material:
            self.revision = uuid4().hex
            self._revision_material = material

    def seed_for_engine(self, engine: str | None) -> int | None:
        key = seed_engine_key(engine)
        if key == 'omnivoice':
            return self.seed
        return self.engine_seeds.get(key) if key is not None else None

    def set_seed_for_engine(self, engine: str, seed: int | None) -> None:
        key = seed_engine_key(engine)
        if key is None:
            raise ValueError(f'Unknown engine: {engine}')
        if key == 'omnivoice':
            self.seed = seed
        elif seed is None:
            self.engine_seeds.pop(key, None)
        else:
            self.engine_seeds[key] = int(seed)

    def all_engine_seeds(self) -> dict[str, int]:
        """Every engine's seed in one map (OmniVoice included), in SEED_ENGINES order."""
        seeds = {'omnivoice': self.seed, **self.engine_seeds}
        return {engine: seeds[engine] for engine in SEED_ENGINES if seeds.get(engine) is not None}


@dataclass(frozen=True)
class VoiceBinding:
    backend: str
    profile: VoiceProfileRecord | None


class VoiceRevisionMismatch(Exception):
    def __init__(self, message: str = 'voice_revision_mismatch') -> None:
        super().__init__(message)


@dataclass
class RequestState:
    job_id: str
    group_key: str
    sentences: list[str]
    pending_sentence_indices: deque[int] = field(init=False)
    inflight_sentence_indices: set[int] = field(default_factory=set)
    ready_sentence_pcm: dict[int, bytes] = field(default_factory=dict)
    sentence_duration_ms: dict[int, int] = field(default_factory=dict)
    pending_preview_pcm: dict[int, list[bytes]] = field(default_factory=dict)
    pending_preview_duration_ms: dict[int, list[int]] = field(default_factory=dict)
    completed_streaming_sentence_indices: set[int] = field(default_factory=set)
    emitted_samples_by_sentence: dict[int, int] = field(default_factory=dict)
    chunk_index_by_sentence: dict[int, int] = field(default_factory=dict)
    next_emit_sentence_index: int = 0
    emitted_audio_ms: int = 0
    batch_count: int = 0
    sample_rate: int = 24_000
    # Voice-clone reference length every batch item of this request carries (0 = no prompt).
    prompt_seconds: float = 0.0

    def __post_init__(self) -> None:
        self.pending_sentence_indices = deque(range(len(self.sentences)))

    def has_pending_sentences(self) -> bool:
        return bool(self.pending_sentence_indices)

    def is_complete(self) -> bool:
        return (
            self.next_emit_sentence_index >= len(self.sentences)
            and not self.pending_sentence_indices
            and not self.inflight_sentence_indices
        )


@dataclass
class JobRecord:
    job_id: str
    request: SpeechRequest
    created_at: datetime
    updated_at: datetime
    status: JobStatus = JobStatus.queued
    queue_position: int = 0
    eta_ms: int = 0
    started_at: datetime | None = None
    first_audio_at: datetime | None = None
    completed_at: datetime | None = None
    # time.monotonic() of the end (completed, failed or cancelled); None while the job waits or runs. The 5-minute
    # limit counts from here (InMemoryStore.drop_ended_jobs).
    ended: float | None = None
    error_message: str | None = None
    model_used: str | None = None
    final_audio: bytes | None = None
    content_type: str | None = None
    cancel_requested: bool = False
    stream_chunks: asyncio.Queue[bytes | None] = field(default_factory=asyncio.Queue)
    stream_events: asyncio.Queue[dict[str, Any] | None] = field(default_factory=asyncio.Queue)
    # Which stream queue an HTTP handler actually reads: STREAM_EVENTS (NDJSON endpoint),
    # STREAM_CHUNKS (raw PCM endpoint) or None (nobody streams this job). Only that queue
    # is filled, so unread PCM / base64 copies never pile up on the retained job.
    stream_consumer: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    # PCM pieces collected while rendering; joined into final_audio and cleared on completion.
    pcm_parts: list[bytes] = field(default_factory=list)
    audio_accessed_at: datetime | None = None
    audio_evicted: bool = False
    sample_rate: int = 24_000
    sentences_total: int = 0
    owner_scope: str = 'public'
    api_key_id: str | None = None
    # Set when text optimization ran: {mode, language, binding_origin, applied_rules} and the
    # text that was actually split and spoken. request.input always stays the raw input.
    text_optimization: dict[str, Any] | None = None
    spoken_text: str | None = None
    # True when the client sent no seed, so request.seed is the voice profile's seed for the engine of the submit,
    # else the client's default_seed (or None): an engine switch that holds the job resolves it again for the new
    # engine (EngineSwitcher._requeue).
    seed_from_profile: bool = False

    def preview(self, length: int = 80) -> str:
        text = (self.request.input or '').strip()
        return text if len(text) <= length else f'{text[: length - 1]}...'

    @property
    def wants_stream_events(self) -> bool:
        return self.stream_consumer == STREAM_EVENTS

    @property
    def wants_stream_chunks(self) -> bool:
        return self.stream_consumer == STREAM_CHUNKS

    def push_stream_event(self, event: dict[str, Any]) -> None:
        if self.stream_consumer == STREAM_EVENTS:
            self.stream_events.put_nowait(event)

    def push_stream_chunk(self, chunk: bytes) -> None:
        if self.stream_consumer == STREAM_CHUNKS:
            self.stream_chunks.put_nowait(chunk)

    def end_stream(self) -> None:
        """Wake the consumer with the end-of-stream sentinel (no-op without one)."""
        if self.stream_consumer == STREAM_EVENTS:
            self.stream_events.put_nowait(None)
        elif self.stream_consumer == STREAM_CHUNKS:
            self.stream_chunks.put_nowait(None)

    def detach_stream(self) -> None:
        """The consumer is gone: stop filling the queues and drop what is still buffered."""
        self.stream_consumer = None
        for queue in (self.stream_events, self.stream_chunks):
            while True:
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    break

    def retained_audio_bytes(self) -> int:
        return len(self.final_audio or b'') + sum(len(part) for part in self.pcm_parts)


LIVE_THROUGHPUT_WINDOW_S = 30.0


def live_mean(events: deque[tuple[float, float]], now: float, window_s: float = LIVE_THROUGHPUT_WINDOW_S) -> float:
    """Mean of the values recorded in the last window_s; 0 when nothing finished in that window."""
    cutoff = now - window_s
    values = [value for when, value in events if when >= cutoff]
    return round(sum(values) / len(values), 1) if values else 0.0


def live_throughput_x(events: deque[tuple[float, float]], now: float, window_s: float = LIVE_THROUGHPUT_WINDOW_S) -> float:
    """Audio seconds delivered per wall second over the last window_s: 0 when idle, like the GPU utilisation line."""
    cutoff = now - window_s
    audio = sum(seconds for when, seconds in events if when >= cutoff)
    return round(audio / window_s, 2) if audio > 0 else 0.0


class InMemoryStore:
    def __init__(self, max_queue_size: int) -> None:
        self.max_queue_size = max_queue_size
        self.jobs: dict[str, JobRecord] = {}
        self.waiting_requests: deque[str] = deque()
        self.active_request_ids: list[str] = []
        self.request_states: dict[str, RequestState] = {}
        self.job_condition = asyncio.Condition()
        self.worker_stop = asyncio.Event()
        self.worker_task: asyncio.Task[None] | None = None
        # Long-running side tasks (benchmark/WER runs, reaper) kept referenced so the
        # event loop does not GC them mid-run, and so they can be cancelled at shutdown.
        self.background_tasks: set[asyncio.Task[Any]] = set()
        self.worker_state = 'idle'
        self.models_loaded: set[str] = set()
        self.active_model: str | None = None
        self.api_keys: dict[str, ApiKeyRecord] = {}
        self.users: dict[str, dict[str, Any]] = {}
        self.sessions: dict[str, dict[str, Any]] = {}
        self.data_dir: Path | None = None
        self.voice_profiles: dict[str, VoiceProfileRecord] = {}
        self.event_subscribers: set[asyncio.Queue[dict[str, Any] | None]] = set()
        self.completed_job_metrics: deque[dict[str, float]] = deque(maxlen=128)
        # (monotonic time, audio seconds) per completed job: the live output rate on the dashboard.
        self.audio_output_events: deque[tuple[float, float]] = deque(maxlen=4096)
        # (monotonic time, ttfa ms) per completed job that produced audio: the live time-to-first-audio line.
        self.ttfa_events: deque[tuple[float, float]] = deque(maxlen=4096)
        self.total_jobs_completed = 0
        self.total_jobs_failed = 0
        self.total_audio_seconds = 0.0
        self.exclusive_lock = asyncio.Lock()
        self.current_batch: dict[str, Any] | None = None
        self.recent_batches: deque[dict[str, Any]] = deque(maxlen=64)
        self.prompt_cache: dict[str, Any] = {}
        self.benchmark_runs: dict[str, Any] = {}
        self.wer_benchmark_runs: dict[str, Any] = {}
        self.wer_sentence_cache: dict[str, dict[str, Any]] = {}
        # Finetune data-generation + training runs (kept in-memory like benchmark_runs;
        # the heavy artifacts live on disk under data/finetune/, not here).
        self.finetune_runs: dict[str, Any] = {}
        self.finetune_train_runs: dict[str, Any] = {}
        self.model_download_jobs: dict[tuple[str, str], dict[str, Any]] = {}
        self.model_download_lock = threading.RLock()
        self.file_lock = threading.RLock()
        # Set when server_secrets.json exists but cannot be read: the public API answers 503 (fail closed) and the
        # file is never overwritten, so the administrator can repair it.
        self.secrets_load_error: str | None = None
        self._usage_flush_timer: threading.Timer | None = None

    def _load_api_key(self, item: dict[str, Any]) -> None:
        usage = item.get("usage") if isinstance(item.get("usage"), dict) else {}
        self.api_keys[item["key_id"]] = ApiKeyRecord(
            key_id=item["key_id"],
            name=item.get("name", "client"),
            key_hash=item["key_hash"],
            created_at=_parse_iso(item.get("created_at")) or utcnow(),
            last_used_at=_parse_day(usage.get("last_used_at")) or _parse_day(item.get("last_used_at")),
            disabled=item.get("disabled", False),
            alias=item.get("alias") or item.get("name") or "",
            total_seconds_processed=float(usage.get("total_seconds_processed") or 0.0),
            request_count=int(usage.get("request_count") or 0),
            hint=item.get("hint") if isinstance(item.get("hint"), str) else None,
        )

    @staticmethod
    def _load_user(username: str, item: dict[str, Any]) -> dict[str, Any]:
        return {
            "username": item.get("username") or username,
            "password_hash": item.get("password_hash", ""),
            "must_change_password": bool(item.get("must_change_password", False)),
            "created_at": item.get("created_at"),
            "updated_at": item.get("updated_at"),
            "last_login_at": item.get("last_login_at"),
        }

    def load_secrets(self, data_dir: Path) -> None:
        data_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir = data_dir
        secrets_path = data_dir / "server_secrets.json"
        with self.file_lock:
            self.secrets_load_error = None
            try:
                payload = _json_load(secrets_path)
                if not isinstance(payload, dict):
                    raise ValueError(f'expected a JSON object, got {type(payload).__name__}')
            except (OSError, ValueError) as exc:
                # Fail closed: never treat an unreadable key store as "no keys" (that would open the API).
                self.secrets_load_error = f'{secrets_path.name}: {exc}'
                logger.error('cannot read %s (%s); public API answers 503 until it is repaired', secrets_path, exc)
                self.users = {}
                self.sessions = {}
                self.api_keys = {}
                return
            self.users = {}
            self.sessions = {}
            self.api_keys = {}

            if "version" not in payload:
                # Legacy flat {key_id: ApiKeyRecord}: drop the implicit admin record (its
                # token is obsolete; admin is now a user) and keep the rest as client keys.
                for item in payload.values():
                    if isinstance(item, dict) and "key_id" in item and item.get("name") != "admin":
                        self._load_api_key(item)
            else:
                for username, item in (payload.get("users") or {}).items():
                    if isinstance(item, dict):
                        self.users[username] = self._load_user(username, item)
                for token_hash, item in (payload.get("sessions") or {}).items():
                    if isinstance(item, dict):
                        self.sessions[token_hash] = {
                            "username": item.get("username"),
                            "created_at": item.get("created_at"),
                            "expires_at": item.get("expires_at"),
                            "last_seen_at": item.get("last_seen_at"),
                        }
                for item in (payload.get("api_keys") or {}).values():
                    if isinstance(item, dict) and "key_id" in item:
                        self._load_api_key(item)

            if not self.users:
                self._seed_default_admin()
            self._prune_sessions()
            self.save_secrets(data_dir)

    def save_secrets(self, data_dir: Path) -> None:
        if self.secrets_load_error is not None:
            return  # keep the unreadable file as it is for repair
        data_dir.mkdir(parents=True, exist_ok=True)
        secrets_path = data_dir / "server_secrets.json"
        with self.file_lock:
            if self._usage_flush_timer is not None:
                self._usage_flush_timer.cancel()
                self._usage_flush_timer = None
            payload = {
                "version": SECRETS_VERSION,
                "users": dict(self.users),
                "sessions": dict(self.sessions),
                "api_keys": {
                    rec.key_id: {
                        "key_id": rec.key_id,
                        "name": rec.name,
                        "key_hash": rec.key_hash,
                        "alias": rec.alias,
                        "hint": rec.hint,
                        "created_at": rec.created_at.isoformat(),
                        "usage": {
                            "total_seconds_processed": round(float(rec.total_seconds_processed), 3),
                            "request_count": int(rec.request_count),
                            "last_used_at": rec.last_used_at.isoformat() if rec.last_used_at else None,
                        },
                    }
                    for rec in self.api_keys.values()
                },
            }
            _json_dump(secrets_path, payload, private=True)

    # ---- auth: users, sessions, client api keys ----
    def _persist(self) -> None:
        if self.data_dir is not None:
            self.save_secrets(self.data_dir)

    @staticmethod
    def _make_user(username: str, password: str, *, must_change: bool) -> dict[str, Any]:
        stamp = utcnow().isoformat()
        return {
            "username": username,
            "password_hash": build_pbkdf2_hash(password),
            "must_change_password": must_change,
            "created_at": stamp,
            "updated_at": stamp,
            "last_login_at": None,
        }

    def _seed_default_admin(self) -> None:
        self.users[DEFAULT_ADMIN_USERNAME] = self._make_user(
            DEFAULT_ADMIN_USERNAME, DEFAULT_ADMIN_PASSWORD, must_change=True
        )

    def _prune_sessions(self) -> None:
        now = utcnow()
        expired = [
            th for th, s in self.sessions.items()
            if (_parse_iso(s.get("expires_at")) is not None and now > _parse_iso(s.get("expires_at")))
        ]
        for th in expired:
            self.sessions.pop(th, None)

    def verify_user(self, username: str, password: str) -> dict[str, Any] | None:
        username = (username or "").strip().lower()
        if not username or not password:
            return None
        with self.file_lock:
            user = self.users.get(username)
            encoded = user.get("password_hash", "") if user else _dummy_hash()
        # Unknown users cost one hash too, so the timing does not tell which usernames exist.
        if not verify_pbkdf2_hash(password, encoded) or not user:
            return None
        return dict(user)

    def setup_pending(self) -> bool:
        """True while an account still has to replace its initial password (the default admin/admin)."""
        with self.file_lock:
            return any(user.get("must_change_password") for user in self.users.values())

    def touch_login(self, username: str) -> None:
        with self.file_lock:
            user = self.users.get(username)
            if user:
                user["last_login_at"] = utcnow().isoformat()
                self._persist()

    def set_password(self, username: str, new_password: str) -> bool:
        username = (username or "").strip().lower()
        with self.file_lock:
            user = self.users.get(username)
            if not user:
                return False
            user["password_hash"] = build_pbkdf2_hash(new_password)
            user["must_change_password"] = False
            user["updated_at"] = utcnow().isoformat()
            for th in [t for t, s in self.sessions.items() if s.get("username") == username]:
                self.sessions.pop(th, None)
            self._persist()
            return True

    def create_session(self, username: str) -> str:
        raw = secrets.token_urlsafe(32)
        with self.file_lock:
            self.sessions[hash_token(raw)] = {
                "username": username,
                "created_at": utcnow().isoformat(),
                "expires_at": (utcnow() + timedelta(seconds=SESSION_TTL_SECONDS)).isoformat(),
                "last_seen_at": utcnow().isoformat(),
            }
            self._persist()
        return raw

    def get_session(self, raw_token: str | None) -> dict[str, Any] | None:
        if not raw_token:
            return None
        token_hash = hash_token(raw_token)
        with self.file_lock:
            session = self.sessions.get(token_hash)
            if not session:
                return None
            expires = _parse_iso(session.get("expires_at"))
            if expires is not None and utcnow() > expires:
                self.sessions.pop(token_hash, None)
                self._persist()
                return None
            user = self.users.get(session.get("username"))
            if not user:
                return None
            return {"username": user["username"], "must_change_password": bool(user.get("must_change_password"))}

    def delete_session(self, raw_token: str | None) -> None:
        if not raw_token:
            return
        with self.file_lock:
            if self.sessions.pop(hash_token(raw_token), None) is not None:
                self._persist()

    def list_api_keys(self) -> list[dict[str, Any]]:
        with self.file_lock:
            out = [
                {
                    "id": rec.key_id,
                    "alias": rec.alias or rec.name,
                    "hint": rec.hint,
                    "created_at": rec.created_at.isoformat(),
                    "usage": {
                        "total_seconds_processed": round(float(rec.total_seconds_processed), 3),
                        "request_count": int(rec.request_count),
                        "last_used_at": rec.last_used_at.isoformat() if rec.last_used_at else None,
                    },
                }
                for rec in self.api_keys.values()
            ]
        out.sort(key=lambda r: r["created_at"])
        return out

    def has_api_keys(self) -> bool:
        return len(self.api_keys) > 0

    def api_keys_unavailable(self) -> bool:
        return self.secrets_load_error is not None

    def create_api_key(self, alias: str) -> dict[str, Any]:
        alias = (alias or "").strip()[:64] or "Unnamed key"
        raw = generate_api_key()
        key_id = new_id("key")
        created = utcnow()
        with self.file_lock:
            self.api_keys[key_id] = ApiKeyRecord(
                key_id=key_id,
                name="client",
                key_hash=hash_token(raw),
                created_at=created,
                alias=alias,
                hint=api_key_hint(raw),
            )
            self._persist()
        return {
            "id": key_id,
            "alias": alias,
            "hint": api_key_hint(raw),
            "created_at": created.isoformat(),
            "usage": {"total_seconds_processed": 0.0, "request_count": 0, "last_used_at": None},
            "token": raw,
        }

    def delete_api_key(self, key_id: str) -> bool:
        with self.file_lock:
            removed = self.api_keys.pop(key_id, None) is not None
            if removed:
                self._persist()
            return removed

    def match_api_key(self, raw_key: str | None) -> str | None:
        if not raw_key:
            return None
        provided = hash_token(raw_key.strip())
        matched: str | None = None
        with self.file_lock:
            # Compare against every hash (no early exit), so the timing does not depend on the position.
            for rec in self.api_keys.values():
                if secrets.compare_digest(rec.key_hash or "", provided) and not rec.disabled:
                    matched = rec.key_id
        return matched

    def record_api_key_usage(self, key_id: str | None, audio_seconds: float) -> None:
        if not key_id:
            return
        with self.file_lock:
            rec = self.api_keys.get(key_id)
            if not rec:
                return
            rec.total_seconds_processed = round(float(rec.total_seconds_processed) + float(audio_seconds or 0.0), 3)
            rec.request_count = int(rec.request_count) + 1
            rec.last_used_at = date.today()
            self._schedule_usage_flush()

    def _schedule_usage_flush(self) -> None:
        """Write usage counters after API_KEY_USAGE_FLUSH_SECONDS (debounced); shutdown saves whatever is left."""
        with self.file_lock:
            if self._usage_flush_timer is not None or self.data_dir is None:
                return
            timer = threading.Timer(API_KEY_USAGE_FLUSH_SECONDS, self._flush_usage)
            timer.daemon = True
            self._usage_flush_timer = timer
            timer.start()

    def _flush_usage(self) -> None:
        with self.file_lock:
            self._usage_flush_timer = None
            try:
                self._persist()
            except Exception as exc:  # a failed flush must not kill the timer thread silently
                logger.warning('api key usage flush failed: %s', exc)

    def load_voices(self, data_dir: Path) -> None:
        data_dir.mkdir(parents=True, exist_ok=True)
        voices_path = data_dir / "voice_profiles.json"
        voices_audio_dir = data_dir / "voices"
        with self.file_lock:
            payload = _json_load(voices_path)
            if isinstance(payload, dict):
                profiles = {}
                revisions_changed = False
                for item in payload.values():
                    if isinstance(item, dict) and "voice_id" in item:
                        audio_path = voices_audio_dir / f"{item['voice_id']}.wav"
                        audio_bytes = audio_path.read_bytes() if audio_path.exists() else None
                        record = VoiceProfileRecord(
                            voice_id=item["voice_id"],
                            name=item["name"],
                            source=item["source"],
                            created_at=datetime.fromisoformat(item["created_at"]),
                            audio_bytes=audio_bytes,
                            content_type=item.get("content_type", "audio/wav"),
                            filename=item.get("filename"),
                            ref_text=item.get("ref_text"),
                            consent=item.get("consent", False),
                            seed=item.get("seed"),
                            # Profiles saved before per-engine seeds have none.
                            engine_seeds=clean_engine_seeds(item.get("engine_seeds")),
                        )
                        saved_revision = item.get("revision")
                        if (
                            isinstance(saved_revision, str)
                            and saved_revision
                            and item.get("revision_material") == record._revision_material
                        ):
                            record.revision = saved_revision
                        else:
                            item["revision"] = record.revision
                            item["revision_material"] = record._revision_material
                            revisions_changed = True
                        profiles[record.voice_id] = record
                if revisions_changed:
                    _json_dump(voices_path, payload)
                self.voice_profiles = profiles

    def save_voices(self, data_dir: Path) -> None:
        data_dir.mkdir(parents=True, exist_ok=True)
        voices_path = data_dir / "voice_profiles.json"
        voices_audio_dir = data_dir / "voices"
        voices_audio_dir.mkdir(exist_ok=True)
        with self.file_lock:
            payload = {}
            for record in self.voice_profiles.values():
                record.refresh_revision()
                audio_path = voices_audio_dir / f"{record.voice_id}.wav"
                if record.audio_bytes is not None:
                    audio_path.write_bytes(record.audio_bytes)
                else:
                    audio_path.unlink(missing_ok=True)
                payload[record.voice_id] = {
                    "voice_id": record.voice_id,
                    "name": record.name,
                    "revision": record.revision,
                    "revision_material": record._revision_material,
                    "source": record.source,
                    "created_at": record.created_at.isoformat(),
                    "content_type": record.content_type,
                    "filename": record.filename,
                    "ref_text": record.ref_text,
                    "consent": record.consent,
                    "seed": record.seed,
                    "engine_seeds": dict(record.engine_seeds),
                }
            _json_dump(voices_path, payload)

    def delete_voice(self, voice_id: str, data_dir: Path) -> None:
        """Remove a saved voice together with its recording, and nothing else in the folder. When a file cannot be
        changed (OSError) the voice stays listed, so the call can be repeated."""
        with self.file_lock:
            (data_dir / "voices" / f"{voice_id}.wav").unlink(missing_ok=True)
            profile = self.voice_profiles.pop(voice_id)
            try:
                self.save_voices(data_dir)
            except OSError:
                self.voice_profiles[voice_id] = profile
                raise

    def queue_depth(self) -> int:
        return len(self.waiting_requests)

    def active_requests(self) -> int:
        return len(self.active_request_ids)

    def queue_position(self, job_id: str) -> int:
        try:
            return list(self.waiting_requests).index(job_id) + 1
        except ValueError:
            return 0

    def estimate_eta_ms(self, position: int, text_length: int) -> int:
        if position <= 0:
            return 0
        return position * (900 + min(text_length * 10, 2800))

    def drop_ended_jobs(self, max_age_s: float) -> int:
        """Forget the jobs that ended more than max_age_s ago (text, audio, reference recording). Waiting and
        running jobs have no end and stay. Same calling rules as prune_terminal_jobs()."""
        return g3_debug.drop_ended(self.jobs, lambda job: job.ended, max_age_s)

    def drop_old_measurements(self, max_age_s: float) -> None:
        """Forget batches (job ids, voices) and live output samples older than max_age_s."""
        g3_debug.drop_ended(self.recent_batches, lambda batch: batch.get('ended'), max_age_s)
        for events in (self.audio_output_events, self.ttfa_events):
            g3_debug.drop_ended(events, lambda event: event[0], max_age_s)

    def prune_terminal_jobs(
        self,
        *,
        retention_days: int = 0,
        max_retained_jobs: int = 500,
        max_retained_audio_bytes: int = 0,
    ) -> int:
        """Evict finished jobs so the in-memory store stays bounded.

        Removes terminal jobs (completed/failed/cancelled) older than retention_days
        and, beyond max_retained_jobs, the oldest terminal jobs regardless of age.
        Frees the heavy fields (final_audio WAV bytes, pcm_parts) and drops the
        request_states entry. Never touches queued/active jobs. Returns count removed.

        Then, if max_retained_audio_bytes > 0, drops the audio (not the job record) of
        the least recently used finished jobs until the retained audio fits the cap;
        see evict_retained_audio().

        Callers must hold job_condition (or run before the worker starts); this only
        mutates plain dicts and does no awaiting.
        """
        removed = self._prune_terminal_job_records(retention_days=retention_days, max_retained_jobs=max_retained_jobs)
        if max_retained_audio_bytes and max_retained_audio_bytes > 0:
            self.evict_retained_audio(max_retained_audio_bytes)
        return removed

    def retained_audio_bytes(self) -> int:
        terminal = {JobStatus.completed, JobStatus.failed, JobStatus.cancelled}
        return sum(job.retained_audio_bytes() for job in self.jobs.values() if job.status in terminal)

    def evict_retained_audio(self, max_bytes: int, *, now: datetime | None = None) -> int:
        """Drop audio of finished jobs, least recently used first, until <= max_bytes.

        "Used" is completion or the last download (audio_accessed_at). The job record
        stays in the list (metrics, status), only its audio is freed and marked evicted.
        Kept regardless of the cap: the most recently used job (so one oversized result
        is still downloadable) and jobs finished less than AUDIO_EVICTION_GRACE_SECONDS
        ago. Returns the number of jobs whose audio was dropped.
        """
        terminal = {JobStatus.completed, JobStatus.failed, JobStatus.cancelled}
        holding = [job for job in self.jobs.values() if job.status in terminal and job.retained_audio_bytes() > 0]
        total = sum(job.retained_audio_bytes() for job in holding)
        if total <= max_bytes or len(holding) <= 1:
            return 0

        def last_used(job: JobRecord) -> datetime:
            stamps = [s for s in (job.completed_at, job.audio_accessed_at) if s is not None]
            return max(stamps) if stamps else (job.updated_at or job.created_at)

        holding.sort(key=last_used)
        grace_cutoff = (now or utcnow()) - timedelta(seconds=AUDIO_EVICTION_GRACE_SECONDS)
        evicted = 0
        for job in holding[:-1]:  # never the most recently used one
            if total <= max_bytes:
                break
            if (job.completed_at or job.updated_at or job.created_at) > grace_cutoff:
                continue
            total -= job.retained_audio_bytes()
            job.final_audio = None
            job.pcm_parts = []
            job.audio_evicted = True
            evicted += 1
        return evicted

    def _prune_terminal_job_records(self, *, retention_days: int, max_retained_jobs: int) -> int:
        terminal = {JobStatus.completed, JobStatus.failed, JobStatus.cancelled}
        removable = [(job_id, job) for job_id, job in self.jobs.items() if job.status in terminal]
        to_remove: set[str] = set()

        if retention_days and retention_days > 0:
            cutoff = utcnow() - timedelta(days=retention_days)
            for job_id, job in removable:
                stamp = job.completed_at or job.updated_at or job.created_at
                if stamp and stamp < cutoff:
                    to_remove.add(job_id)

        remaining = [(job_id, job) for job_id, job in removable if job_id not in to_remove]
        if max_retained_jobs >= 0 and len(remaining) > max_retained_jobs:
            remaining.sort(key=lambda kv: kv[1].completed_at or kv[1].updated_at or kv[1].created_at)
            overflow = len(remaining) - max_retained_jobs
            for job_id, _ in remaining[:overflow]:
                to_remove.add(job_id)

        for job_id in to_remove:
            job = self.jobs.pop(job_id, None)
            if job is not None:
                job.final_audio = None
                job.pcm_parts = []
            self.request_states.pop(job_id, None)
        return len(to_remove)
