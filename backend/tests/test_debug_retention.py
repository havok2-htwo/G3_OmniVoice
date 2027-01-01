"""Debug off (the default): what single requests leave in memory is gone after 5 minutes and nothing goes to disk.
Debug on: it stays and debug.log records it. The switch itself is tested in test_g3_debug.py."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import threading
import time
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from omnivoice_tts_server import main as server_main
from omnivoice_tts_server.app import create_app
from omnivoice_tts_server.config import Settings
from omnivoice_tts_server.domain.models import JobStatus, SpeechRequest, TaskType
from omnivoice_tts_server.domain.state import InMemoryStore, JobRecord, VoiceProfileRecord, new_id, utcnow
from omnivoice_tts_server.runtime_v2 import OMNIVOICE_BASE_ALIAS, BatchSynthesisItem, OmniVoiceSynthesizer
from test_app import make_client, make_wav_bytes, wait_for_admin_job_status, wav_data_url
from test_audio8_runtime import FakeEngine as FakeAudio8Engine
from test_audio8_runtime import _collect as collect_audio8
from test_audio8_runtime import _item as audio8_item
from test_audio8_runtime import env as audio8_env  # noqa: F401 - fixture
from test_ming_runtime import FakeEngine as FakeMingEngine
from test_ming_runtime import _collect as collect_ming
from test_ming_runtime import _item as ming_item
from test_ming_runtime import _wav_bytes, synth_env  # noqa: F401 - fixture
from test_runtime_v2 import FakeOmniVoiceModel, install_fake_omnivoice, make_settings, run_render

SECRET = 'Geheimer Satz für Frau Beispiel.'
DEBUG = '/api/admin/debug'
OLD = 300.0  # seconds: past the limit


@pytest.fixture
def client():
    client = make_client()
    try:
        yield client
    finally:
        client.__exit__(None, None, None)
        client._temp_data_dir.cleanup()


def _switch(client, **body) -> dict:
    """Switching off runs the cleanup within the call."""
    response = client.put(DEBUG, json=body)
    assert response.status_code == 200, response.text
    return response.json()


def _finished_job(client, text: str = SECRET) -> str:
    created = client.post('/v1/jobs', json={'input': text, 'response_format': 'wav'})
    assert created.status_code == 200, created.text
    job_id = created.json()['job_id']
    wait_for_admin_job_status(client, job_id, {'completed'})
    return job_id


def _add_job(store: InMemoryStore, status: JobStatus, ended: float | None) -> str:
    """A job record that no worker looks at; `created_at` is long ago whatever its status."""
    job = JobRecord(job_id=new_id('job'), request=SpeechRequest(input=SECRET), created_at=utcnow() - timedelta(hours=1),
                    updated_at=utcnow(), status=status)
    job.ended = ended
    store.jobs[job.job_id] = job
    return job.job_id


def _records(client, kind: str) -> list[dict]:
    path = client.app.state.settings.data_dir / 'debug.log'
    lines = path.read_text(encoding='utf-8').splitlines() if path.exists() else []
    return [entry for entry in map(json.loads, lines) if entry.get('kind') == kind]


# -- jobs ----------------------------------------------------------------------------------------------------------


def test_a_finished_job_is_kept_for_five_minutes_and_then_gone_with_its_audio(client) -> None:
    job_id = _finished_job(client)
    _switch(client, on=False)
    assert client.get(f'/v1/jobs/{job_id}/audio').status_code == 200, 'inside the 5 minutes'

    client.app.state.store.jobs[job_id].ended -= OLD
    _switch(client, on=False)

    assert job_id not in client.app.state.store.jobs
    assert client.get(f'/v1/jobs/{job_id}/audio').status_code == 404
    assert client.get(f'/api/admin/jobs/{job_id}').status_code == 404
    assert client.get('/api/admin/jobs').json() == []
    assert client.get('/api/admin/snapshot').status_code == 200


def test_reference_recording_is_excluded_from_debug_and_request_serialization(client, caplog) -> None:
    _switch(client, on=True)
    sample = wav_data_url(make_wav_bytes())
    with caplog.at_level(logging.DEBUG):
        response = client.post('/api/v1/synthesize', json={
            'input': 'Hallo.', 'task_type': 'Base', 'ref_audio': sample, 'ref_text': SECRET,
        })
    assert response.status_code == 200, response.text
    job = client.app.state.store.jobs[response.json()['job_id']]
    assert 'ref_audio' not in job.request.model_dump()
    assert 'ref_audio=' not in repr(job.request)
    assert sample not in caplog.text
    debug_log = (client.app.state.settings.data_dir / 'debug.log').read_text(encoding='utf-8')
    assert SECRET in debug_log
    assert sample not in debug_log and 'ref_audio' not in debug_log


def test_waiting_and_running_jobs_are_never_dropped_and_every_ended_kind_is(client) -> None:
    store = client.app.state.store
    long_ago = time.monotonic() - OLD
    open_jobs = {_add_job(store, status, None) for status in
                 (JobStatus.queued, JobStatus.warming, JobStatus.running, JobStatus.streaming, JobStatus.cancelling)}
    ended = {_add_job(store, status, long_ago) for status in (JobStatus.completed, JobStatus.failed, JobStatus.cancelled)}
    _switch(client, on=False)
    assert set(store.jobs) == open_jobs
    assert not ended & set(store.jobs)


def test_failed_and_cancelled_jobs_get_an_end_time(client) -> None:
    queue, store = client.app.state.queue_service, client.app.state.store
    failed, cancelled = (store.jobs[_add_job(store, JobStatus.running, None)] for _ in range(2))
    before = time.monotonic()
    queue._fail_job_locked(failed, 'x')
    queue._mark_cancelled_locked(cancelled, 'x')
    assert before <= failed.ended <= cancelled.ended <= time.monotonic()


def test_debug_on_keeps_finished_jobs_and_records_them_until_it_is_switched_off(client) -> None:
    data_dir = client.app.state.settings.data_dir
    assert client.get(DEBUG).json()['on'] is False
    state = _switch(client, on=True, hours=8)
    assert state['on'] is True and 'sender (IP address)' in state['records']
    job_id = _finished_job(client)
    client.app.state.store.jobs[job_id].ended -= OLD
    from omnivoice_tts_server import g3_debug

    g3_debug._configured()._next_cleanup = 0.0
    g3_debug._configured()._check()
    assert client.get(f'/v1/jobs/{job_id}/audio').status_code == 200
    job, = _records(client, 'job')
    assert (job['job_id'], job['text'], job['status']) == (job_id, SECRET, 'completed')
    assert any(entry['path'] == '/v1/jobs' and entry['client'] for entry in _records(client, 'request'))

    _switch(client, on=False)
    assert job_id not in client.app.state.store.jobs
    assert not (data_dir / 'debug.log').exists() and not (data_dir / 'debug.json').exists()


def test_debug_off_writes_no_file_and_the_switch_survives_a_restart(tmp_path) -> None:
    def start() -> TestClient:
        return TestClient(create_app(Settings(runtime_backend='mock', data_dir=tmp_path, default_voice='Auto Voice',
                                              active_model='k2-fsa/OmniVoice-AutoVoice')))

    def log_in(client: TestClient, password: str) -> None:
        assert client.post('/api/admin/auth/login', json={'username': 'admin', 'password': password}).status_code == 200

    with start() as client:
        log_in(client, 'admin')
        assert client.get(DEBUG).status_code == 403, 'first the password change'
        client.post('/api/admin/auth/change-password', json={'current_password': 'admin', 'new_password': 'neues-kennwort'})
        assert client.post('/v1/audio/speech', json={'input': SECRET}).status_code == 200
        assert not [p for p in tmp_path.rglob('*') if p.is_file() and SECRET.encode() in p.read_bytes()]
        assert not (tmp_path / 'debug.log').exists()
        assert _switch(client, on=True, hours=None) == {**client.get(DEBUG).json(), 'on': True, 'until': None}
    with start() as client:
        assert client.get(DEBUG).status_code == 401
        log_in(client, 'neues-kennwort')
        assert client.get(DEBUG).json()['on'] is True


def test_batches_and_live_samples_are_dropped(client) -> None:
    store = client.app.state.store
    _finished_job(client)
    assert store.recent_batches and store.audio_output_events
    totals = store.total_jobs_completed, store.total_audio_seconds
    old = time.monotonic() - OLD
    store.recent_batches[0]['ended'] = old
    store.audio_output_events.appendleft((old, 1.0))
    store.ttfa_events.appendleft((old, 1.0))
    running_batch = {'batch_id': 'x'}
    store.recent_batches.append(running_batch)
    _switch(client, on=False)
    assert list(store.recent_batches) == [running_batch]
    assert all(when > old for when, _ in [*store.audio_output_events, *store.ttfa_events])
    assert store.audio_output_events, 'recent samples stay'
    assert (store.total_jobs_completed, store.total_audio_seconds) == totals


def test_the_last_optimized_text_is_dropped(client) -> None:
    from omnivoice_tts_server.text_optimizer import de

    de.is_german_name_number_at('Die RTX 4090 von Frau Beispiel.', 8, '4090')
    assert 'Beispiel' in de._name_number_cache[0]
    _switch(client, on=False)
    assert de._name_number_cache[0] is None
    assert de.is_german_name_number_at('Die RTX 4090 von Frau Beispiel.', 8, '4090') is True


# -- benchmarks ----------------------------------------------------------------------------------------------------


def _wait_for_run(client, path: str) -> dict:
    deadline = time.time() + 10
    while time.time() < deadline:
        run = client.get(path).json()[0]
        if run['status'] != 'running':
            return run
        time.sleep(0.05)
    raise AssertionError('the run did not end')


def test_wer_texts_go_and_the_numbers_stay(client) -> None:
    store = client.app.state.store
    path = '/api/admin/wer-benchmarks/runs'
    created = client.post(path, json={
        'name': 'wer', 'count': 3, 'concurrency': 2, 'vllm_base_url': 'mock', 'whisper_base_url': 'mock',
        'completion_timeout_seconds': 10, 'request': {'response_format': 'wav'},
    })
    assert created.status_code == 200, created.text
    _wait_for_run(client, path)
    run = store.wer_benchmark_runs[created.json()['run_id']]
    sample = run['results'][0]
    sample.wer, sample.error_message = 0.25, f'cannot read {SECRET}'
    before = client.get(path).json()
    deviations = client.get(f"{path}/{run['run_id']}/deviations").json()
    _switch(client, on=False)
    assert all(item.source_text and item.transcript for item in run['results']), 'inside the 5 minutes'
    assert store.wer_sentence_cache

    run['ended'] -= OLD
    for entry in store.wer_sentence_cache.values():
        entry['used'] -= OLD
    _switch(client, on=False)
    for item in run['results']:
        assert item.source_text == ''
        assert item.transcript is item.normalized_source is item.normalized_transcript is None
    assert SECRET not in str(run) and sample.error_message
    assert store.wer_sentence_cache == {}
    assert client.get(path).json() == before, 'leaderboard and numbers'
    after = client.get(f"{path}/{run['run_id']}/deviations").json()
    assert after['total'] == deviations['total'] == 1 and after['items'][0]['wer'] == 0.25


def test_benchmark_texts_go_and_a_running_run_keeps_them(client) -> None:
    store = client.app.state.store
    path = '/api/admin/benchmarks/runs'
    created = client.post(path, json={
        'name': 'bench', 'text': SECRET, 'mode': 'iterations', 'iterations': 1, 'warmup_iterations': 0,
        'parallel_requests': 2, 'cases': [{'label': 'default', 'request': {'response_format': 'wav'}}],
    })
    assert created.status_code == 200, created.text
    _wait_for_run(client, path)
    run = store.benchmark_runs[created.json()['run_id']]
    run['results'][0].error_message = f'cannot speak {SECRET}'
    cases = client.get(path).json()[0]['cases']
    ended = run.pop('ended')
    _switch(client, on=False)
    assert SECRET in str(run['results']), 'a run without an end is still running'
    run['ended'] = ended - OLD
    _switch(client, on=False)
    assert SECRET not in str(run) and len(run['results']) == 2
    assert client.get(path).json()[0]['cases'] == cases


# -- voices --------------------------------------------------------------------------------------------------------


def test_deleting_a_voice_removes_its_recording_and_nothing_else(client) -> None:
    data_dir = client.app.state.settings.data_dir
    ids = [client.post('/api/admin/voices', files={'audio_sample': ('v.wav', make_wav_bytes(), 'audio/wav')},
                       data={'name': name, 'consent': 'true', 'ref_text': 'Referenz.'}).json()['voice_id']
           for name in ('Eins', 'Zwei')]
    orphan = data_dir / 'voices' / 'voice_ohne_profil.wav'
    orphan.write_bytes(b'RIFF')
    tls = data_dir / 'tls'
    tls.mkdir()
    (tls / 'server.key').write_text('x')

    def files() -> set[str]:
        return {path.relative_to(data_dir).as_posix() for path in data_dir.rglob('*') if path.is_file()}

    before = files()
    assert f'voices/{ids[0]}.wav' in before
    assert client.delete(f'/api/admin/voices/{ids[0]}').status_code == 200
    assert before - files() == {f'voices/{ids[0]}.wav'}
    assert ids[0] not in (data_dir / 'voice_profiles.json').read_text(encoding='utf-8')
    assert client.delete(f'/api/admin/voices/{ids[0]}').status_code == 404

    _switch(client, on=False)
    assert before - files() == {f'voices/{ids[0]}.wav'}, 'the cleanup never touches voices'
    assert client.get(f'/api/admin/voices/{ids[1]}/audio').status_code == 200


def test_a_recording_that_cannot_be_deleted_keeps_the_voice(client, monkeypatch) -> None:
    store, data_dir = client.app.state.store, client.app.state.settings.data_dir
    store.voice_profiles['voice_x'] = VoiceProfileRecord(voice_id='voice_x', name='X', source='custom',
                                                         created_at=utcnow(), audio_bytes=make_wav_bytes(), ref_text='R.')
    store.save_voices(data_dir)

    def refuse(*args, **kwargs):
        raise PermissionError(13, 'in use')

    with monkeypatch.context() as patch:
        patch.setattr('pathlib.Path.unlink', refuse)
        refused = client.delete('/api/admin/voices/voice_x')
    assert refused.status_code == 500 and 'try again' in refused.json()['detail']
    assert 'voice_x' in store.voice_profiles
    with monkeypatch.context() as patch:
        patch.setattr('omnivoice_tts_server.domain.state._json_dump', refuse)
        assert client.delete('/api/admin/voices/voice_x').status_code == 500
    assert 'voice_x' in store.voice_profiles
    assert client.delete('/api/admin/voices/voice_x').status_code == 200
    assert not (data_dir / 'voices' / 'voice_x.wav').exists()


def _age(synthesizer) -> None:
    used = synthesizer._request_prompts._last_used
    for key in used:
        used[key] -= OLD


def test_omnivoice_forgets_the_voice_of_a_single_request(tmp_path, monkeypatch) -> None:
    install_fake_omnivoice(monkeypatch)
    store = InMemoryStore(max_queue_size=8)
    store.voice_profiles['voice_test'] = VoiceProfileRecord(
        voice_id='voice_test', name='Test', source='custom', created_at=utcnow(), audio_bytes=make_wav_bytes(),
        content_type='audio/wav', filename='s.wav', ref_text='Das ist die Referenz.', consent=True,
    )
    synth = OmniVoiceSynthesizer(settings=make_settings(tmp_path), store=store)
    asyncio.run(synth.ensure_model(OMNIVOICE_BASE_ALIAS))

    def render(**fields) -> None:
        request = SpeechRequest(input='Hallo.', model=OMNIVOICE_BASE_ALIAS, task_type=TaskType.base, **fields)
        run_render(synth, [BatchSynthesisItem(job_id='j', sentence_index=0, text='Hallo.', request=request)])

    render(voice='voice_test')
    saved = set(store.prompt_cache)
    render(ref_audio=wav_data_url(make_wav_bytes()), ref_text=SECRET)
    render(voice='voice_test', ref_text='Eigener Text.')
    assert len(store.prompt_cache) == len(saved) + 2
    synth.prune_request_prompts(285)
    assert len(store.prompt_cache) == len(saved) + 2, 'inside the 5 minutes'

    _age(synth)
    render(voice='voice_test', ref_text='Eigener Text.')  # used again: counts from here
    synth.prune_request_prompts(285)
    assert len(store.prompt_cache) == len(saved) + 1
    _age(synth)
    synth.prune_request_prompts(285)
    assert set(store.prompt_cache) == saved, 'the saved voice stays'


def test_two_recordings_that_start_alike_are_two_voices(tmp_path, monkeypatch) -> None:
    """The same transcript and the same first samples (silence): the second request got the voice of the first one."""
    install_fake_omnivoice(monkeypatch)
    synth = OmniVoiceSynthesizer(settings=make_settings(tmp_path), store=InMemoryStore(max_queue_size=8))
    asyncio.run(synth.ensure_model(OMNIVOICE_BASE_ALIAS))
    first = make_wav_bytes()
    second = first[:-2] + b'\x00\x40'
    for raw in (first, second, first):
        request = SpeechRequest(input='Hallo.', model=OMNIVOICE_BASE_ALIAS, task_type=TaskType.base, ref_audio=wav_data_url(raw),
                                ref_text='Gleicher Text.')
        run_render(synth, [BatchSynthesisItem(job_id='j', sentence_index=0, text='Hallo.', request=request)])
    prompts = [call['voice_clone_prompt'][0] for call in FakeOmniVoiceModel.instances[-1].calls]
    assert prompts[0] is prompts[2] and prompts[0] is not prompts[1]
    samples, sample_rate = prompts[1]['ref_audio']
    assert sample_rate == 24_000 and float(samples[-1]) == 0.5
    cache_hashes = {key.split('|inline|', 1)[1].split('|', 1)[0] for key in synth.store.prompt_cache if '|inline|' in key}
    assert cache_hashes == {hashlib.sha256(raw).hexdigest() for raw in (first, second)}


@pytest.mark.parametrize('engine', ['ming', 'audio8_realistic', 'audio8_onnx'])
def test_ming_and_audio8_forget_the_voice_of_a_single_request(request, engine) -> None:
    if engine == 'ming':
        synth, item, collect, engines = request.getfixturevalue('synth_env').make(), ming_item, collect_ming, FakeMingEngine
    else:
        synth, item, collect, engines = (request.getfixturevalue('audio8_env').make(engine), audio8_item, collect_audio8,
                                         FakeAudio8Engine)
    ref = _wav_bytes(0.25)
    asyncio.run(synth.ensure_model(None))
    asyncio.run(collect(synth, [item(0, 'Eins.')]))
    voices = engines.instances[-1].voices
    saved = set(voices)
    assert saved
    asyncio.run(collect(synth, [item(0, 'Zwei.', voice=None, ref_audio=ref, ref_text=SECRET),
                                item(1, 'Drei.', ref_text='Eigener Text.')]))
    assert len(voices) == len(saved) + 2
    synth.prune_request_prompts(285)
    assert len(voices) == len(saved) + 2, 'inside the 5 minutes'
    _age(synth)
    synth.prune_request_prompts(285)
    assert set(voices) == saved, 'the saved voice stays'
    assert synth._voice_keys == saved


def test_the_cleanup_reaches_the_engine_that_runs_now(client) -> None:
    calls: list[float] = []
    client.app.state.synthesizer.prune_request_prompts = calls.append
    _switch(client, on=False)
    assert calls and 0 < calls[-1] < 300


# -- addresses and log lines ---------------------------------------------------------------------------------------


def test_addresses_of_failed_logins_go_after_the_lock_time() -> None:
    from collections import deque

    from omnivoice_tts_server.security import LOGIN_WINDOW_SECONDS, prune_login_failures

    now = time.monotonic()
    state = SimpleNamespace(login_failures={
        '192.0.2.1': deque([now - LOGIN_WINDOW_SECONDS - 5]), '192.0.2.2': deque([now - LOGIN_WINDOW_SECONDS - 5, now]),
    })
    prune_login_failures(state)
    assert list(state.login_failures) == ['192.0.2.2']
    prune_login_failures(SimpleNamespace())  # nobody failed yet


def test_a_failed_request_is_logged_without_address_path_and_error_text(client) -> None:
    job_id = _finished_job(client)

    def broken(*args, **kwargs):
        raise RuntimeError(f'cannot speak {SECRET}')

    client.app.state.store.jobs[job_id].preview = broken
    quiet = TestClient(client.app, raise_server_exceptions=False, cookies=client.cookies)
    stream = _Stream()
    handler = logging.StreamHandler(stream)
    logging.getLogger().addHandler(handler)
    try:
        time.sleep(1.2)  # the module's thread takes over new handlers within a second
        assert quiet.get(f'/api/admin/jobs/{job_id}').status_code == 500
    finally:
        logging.getLogger().removeHandler(handler)
    text = stream.text
    assert 'request error method=GET route=/api/admin/jobs/{job_id} ' in text and 'RuntimeError' in text
    for private in (SECRET, job_id, 'testclient'):
        assert private not in text


class _Stream:
    text = ''

    def write(self, text: str) -> None:
        self.text += text

    def flush(self) -> None:
        pass


def test_the_server_starts_without_access_lines(monkeypatch) -> None:
    pytest.importorskip('torch')  # main() sets torch flags
    seen: dict = {}
    monkeypatch.setattr(server_main, 'run_server', lambda app, **kwargs: seen.update(kwargs))
    before = threading.excepthook
    monkeypatch.setattr(threading, 'excepthook', before)
    server_main.main()
    assert seen['access_log'] is False
    assert threading.excepthook is before, 'g3_debug reports crashed threads, a hook of our own would do it twice'


def test_a_crashed_thread_is_reported_once_without_its_text(client, monkeypatch) -> None:
    stream = _Stream()
    monkeypatch.setattr('sys.stderr', stream)

    def crash() -> None:
        raise ValueError(SECRET)

    thread = threading.Thread(target=crash)
    thread.start()
    thread.join()
    assert stream.text.count('ValueError') == 1 and 'in crash' in stream.text
    assert SECRET not in stream.text


def test_an_unknown_language_is_neither_logged_nor_passed_on(tmp_path, monkeypatch, caplog) -> None:
    """OmniVoice writes a language it does not know to the log as it came in the request."""
    install_fake_omnivoice(monkeypatch)
    synth = OmniVoiceSynthesizer(settings=make_settings(tmp_path), store=InMemoryStore(max_queue_size=8))
    asyncio.run(synth.ensure_model('k2-fsa/OmniVoice-AutoVoice'))

    def render(language: str) -> list:
        request = SpeechRequest(input='Hallo.', model='k2-fsa/OmniVoice-AutoVoice', task_type=TaskType.custom_voice,
                                language=language, metadata={'normalize_text': True})
        run_render(synth, [BatchSynthesisItem(job_id='j', sentence_index=0, text='Hallo.', request=request)])
        return FakeOmniVoiceModel.instances[-1].calls[-1]['language']

    with caplog.at_level(logging.DEBUG):
        assert render(SECRET) == [None]
    assert 'normalize_text ignored' in caplog.text and SECRET not in caplog.text
    assert render('Deutsch') == ['de'] and render('en') == ['en']


# -- API keys ------------------------------------------------------------------------------------------------------


def test_a_key_remembers_only_the_day_of_its_last_use(tmp_path) -> None:
    store = InMemoryStore(max_queue_size=8)
    store.load_secrets(tmp_path)
    key_id = store.create_api_key('Genesis3')['id']
    path = tmp_path / 'server_secrets.json'

    def saved() -> dict:
        return json.loads(path.read_text(encoding='utf-8'))['api_keys'][key_id]['usage']

    days = {date.today().isoformat()}
    store.record_api_key_usage(key_id, 1.0)
    store.save_secrets(tmp_path)
    days.add(date.today().isoformat())  # midnight
    assert saved()['last_used_at'] in days
    assert store.list_api_keys()[0]['usage'] == saved()

    # A file of the version before: the time goes with the first start, the totals stay.
    payload = json.loads(path.read_text(encoding='utf-8'))
    noon = datetime(2026, 12, 24, 12, 31, 7, 123456).astimezone()
    payload['api_keys'][key_id]['usage']['last_used_at'] = noon.astimezone(timezone.utc).isoformat()
    path.write_text(json.dumps(payload), encoding='utf-8')
    for _ in range(2):  # the second start finds the plain day
        InMemoryStore(max_queue_size=8).load_secrets(tmp_path)
        assert saved() == {'total_seconds_processed': 1.0, 'request_count': 1, 'last_used_at': '2026-12-24'}
    # What the version before does with it when the server goes back.
    assert datetime.fromisoformat(saved()['last_used_at'])
