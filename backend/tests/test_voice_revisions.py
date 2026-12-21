from __future__ import annotations

import asyncio
import json
import time
from dataclasses import replace

import pytest

from omnivoice_tts_server.api import router_v2
from omnivoice_tts_server.audio8_runtime import Audio8Synthesizer
from omnivoice_tts_server.domain.models import TaskType
from omnivoice_tts_server.domain.state import InMemoryStore, VoiceBinding, VoiceProfileRecord, VoiceRevisionMismatch, utcnow
from omnivoice_tts_server.engines import switcher_for
from omnivoice_tts_server.finetune.schemas import DatagenStartRequest
from omnivoice_tts_server.finetune.service import _Target
from omnivoice_tts_server.ming_runtime import MingSynthesizer
from omnivoice_tts_server.runtime_v2 import OmniVoiceSynthesizer
from test_app import make_client, make_wav_bytes, wait_for_admin_job_status
from test_engine_switch import GatedSynthesizer, _client, _close, fake_ming
from test_finetune import _create_domain_with_sentences, _wait_run


@pytest.fixture
def client():
    client = make_client()
    try:
        yield client
    finally:
        client.__exit__(None, None, None)
        client._temp_data_dir.cleanup()


def _upload(client, name):
    response = client.post(
        '/api/admin/voices',
        files={'audio_sample': ('voice.wav', make_wav_bytes(), 'audio/wav')},
        data={'name': name, 'consent': 'true', 'ref_text': 'Das ist die Referenz.'},
    )
    assert response.status_code == 200, response.text
    return response.json()['voice_id']


def _catalog(client):
    response = client.get('/v1/voices')
    assert response.status_code == 200
    catalog = response.json()
    assert catalog['capabilities'] == ['voice_revision']
    assert catalog['data'] == catalog['voices']
    return {entry['id']: entry for entry in catalog['data']}


PUBLIC_SYNTHESIS_REQUESTS = [
    ('/v1/audio/speech', False, 'wav'),
    ('/v1/audio/speech', True, 'pcm'),
    ('/v1/audio/speech', True, 'opus'),
    ('/api/v1/synthesize', False, 'wav'),
    ('/api/v1/synthesize/stream', True, 'pcm'),
    ('/api/v1/synthesize/stream', True, 'opus'),
    ('/v1/jobs', False, 'wav'),
]


@pytest.mark.parametrize(('route', 'stream', 'response_format'), PUBLIC_SYNTHESIS_REQUESTS)
def test_stale_revision_stops_speech_before_work(client, monkeypatch, route, stream, response_format):
    voice_id = _upload(client, 'Erste Stimme')
    original = _catalog(client)
    assert original[voice_id]['source'] == 'custom'
    old_revision = original[voice_id]['revision']
    assert isinstance(old_revision, str) and old_revision
    assert original['auto voice']['source'] == 'built-in'

    # Force the normal upload path to allocate the same ID again, even with identical prompt bytes.
    monkeypatch.setattr(router_v2, 'new_id', lambda prefix: voice_id)
    assert _upload(client, 'Erste Stimme') == voice_id
    current = _catalog(client)
    assert current[voice_id]['revision'] != old_revision
    assert current['auto voice']['revision'] == original['auto voice']['revision']

    def unexpected_work(*args, **kwargs):
        pytest.fail('A stale request reached the stream setup or queue')

    monkeypatch.setattr(router_v2, '_open_opus_session', unexpected_work)
    monkeypatch.setattr(client.app.state.queue_service, 'submit', unexpected_work)
    body = {
        'input': 'Hallo.',
        'stream': stream,
        'response_format': response_format,
        'expected_revision': old_revision,
    }
    for requested in (voice_id, 'deleted-voice'):
        response = client.post(route, json={**body, 'voice': requested})
        assert response.status_code == 409
        assert response.json() == {'error': 'voice_revision_mismatch'}


@pytest.mark.parametrize(('route', 'stream', 'response_format'), PUBLIC_SYNTHESIS_REQUESTS)
def test_approved_request_keeps_its_prompt_during_reassignment(client, monkeypatch, route, stream, response_format):
    if response_format == 'opus' and not router_v2.opus_stream_available():
        pytest.skip('libopus is unavailable')
    voice_id = _upload(client, 'Erste Stimme')
    revision = _catalog(client)[voice_id]['revision']
    state = client.app.state
    original = state.store.voice_profiles[voice_id]
    assert original.audio_bytes is not None
    replacement = replace(original, audio_bytes=original.audio_bytes[:-2] + b'\x01\x00', ref_text='Eine andere Referenz.')
    assert replacement.revision != revision

    queue = state.queue_service
    original_optimize = queue._optimize_spoken_text
    mock_render = state.synthesizer.render_batch
    omni = OmniVoiceSynthesizer(state.settings, state.store)
    ming = MingSynthesizer(state.settings, state.store)
    seen = []

    async def reassign(request, text, owner_scope):
        # Runs after the revision was accepted and before the worker gets the request.
        state.store.voice_profiles[voice_id] = replacement
        return await original_optimize(request, text, owner_scope)

    monkeypatch.setattr(queue, '_optimize_spoken_text', reassign)
    monkeypatch.setattr(omni, '_clone_prompt_from_profile', lambda profile, *, ref_text: (profile.audio_bytes, ref_text))
    monkeypatch.setattr(ming, '_prompt_from_profile', lambda engine, profile, ref_text: (profile.audio_bytes, ref_text))

    async def observe_render(items):
        for item in items:
            assert state.store.voice_profiles[voice_id] is replacement
            omni_prompt = omni._clone_prompt(item.request)
            assert ming._prompt_for(None, item.request) == omni_prompt
            seen.append(omni_prompt)
        return await mock_render(items)

    monkeypatch.setattr(state.synthesizer, 'render_batch', observe_render)
    body = {
        'input': 'Hallo.',
        'voice': voice_id,
        'model': 'k2-fsa/OmniVoice-Base',
        'stream': stream,
        'response_format': response_format,
    }
    for fields, profile in (
        ({'expected_revision': revision}, original),
        ({'expected_revision': replacement.revision}, replacement),
        ({}, replacement),
    ):
        response = client.post(route, json={**body, **fields})
        assert response.status_code == 200, response.content
        if route == '/v1/jobs':
            job_id = response.json()['job_id']
            wait_for_admin_job_status(client, job_id, {'completed'})
            response = client.get(f'/v1/jobs/{job_id}/audio')
            assert response.status_code == 200, response.content
        elif route == '/api/v1/synthesize':
            assert response.json()['status'] == 'completed'
        elif route == '/api/v1/synthesize/stream':
            events = [json.loads(line) for line in response.iter_lines()]
            assert events[0]['type'] == 'start'
            assert events[-1]['type'] == 'done'
            audio_field = 'ogg_opus_b64' if response_format == 'opus' else 'pcm16_b64'
            assert any(event.get(audio_field) for event in events)
        elif response_format == 'opus':
            assert response.content.startswith(b'OggS')
        assert response.content
        assert seen.pop() == (profile.audio_bytes, profile.ref_text)
        assert not seen


def test_builtin_accepts_revision_from_catalog(client):
    voice = _catalog(client)['auto voice']
    response = client.post(
        '/v1/audio/speech',
        json={'input': 'Hallo.', 'voice': voice['id'], 'expected_revision': voice['revision']},
    )
    assert response.status_code == 200


@pytest.mark.parametrize('wer', [False, True])
def test_admin_benchmarks_check_revision_before_creating_run(client, monkeypatch, wer):
    voice_id = _upload(client, 'Benchmarkstimme')
    revision = _catalog(client)[voice_id]['revision']
    state = client.app.state
    original = state.store.voice_profiles[voice_id]
    original.seed = 123
    observations = []
    render_batch = state.synthesizer.render_batch

    async def observe_render(items):
        for item in items:
            binding = item.request._voice_binding
            observations.append((binding.profile.revision if binding else None, item.request.seed))
        return await render_batch(items)

    monkeypatch.setattr(state.synthesizer, 'render_batch', observe_render)
    if wer:
        create_run = state.wer_benchmark_service.create_run

        async def change_seed_before_run(payload):
            original.seed = 456
            return await create_run(payload)

        monkeypatch.setattr(state.wer_benchmark_service, 'create_run', change_seed_before_run)

    route = '/api/admin/wer-benchmarks/runs' if wer else '/api/admin/benchmarks/runs'
    request = {'voice': voice_id, 'model': 'k2-fsa/OmniVoice-Base'}
    for fields, expected in (({'expected_revision': 'stale'}, 409), ({'expected_revision': revision}, 200), ({}, 200)):
        speech = {**request, **fields}
        if wer:
            body = {'request': speech, 'count': 1, 'vllm_base_url': 'mock', 'whisper_base_url': 'mock'}
        else:
            body = {
                'mode': 'iterations', 'iterations': 1, 'warmup_iterations': 0, 'text': 'Hallo.',
                'cases': [{'label': 'valid', 'request': {**request, 'expected_revision': revision}},
                          {'label': 'check', 'request': speech}],
            }
        response = client.post(route, json=body)
        assert response.status_code == expected, response.content
        if expected == 409:
            assert response.json() == {'error': 'voice_revision_mismatch'}
            assert client.get(route).json() == []
            assert not state.store.jobs and not observations
            continue
        run_id = response.json()['run_id']
        for _ in range(100):
            run = next(run for run in client.get(route).json() if run['run_id'] == run_id)
            if run['status'] != 'running':
                break
            time.sleep(0.02)
        assert run['status'] == 'completed', run
        if wer:
            assert run['summary']['success_count'] == 1
            assert observations == ([(revision, 123)] if fields else [(None, 456)])
        else:
            assert all(case['success_count'] == 1 for case in run['cases'])
            assert observations.count((revision, 123)) == (2 if fields else 1)
            assert observations.count((None, 123)) == (0 if fields else 1)
        observations.clear()


def test_finetune_checks_all_clone_revisions_before_creating_run(client, monkeypatch):
    state = client.app.state
    voices = [_upload(client, name) for name in ('Erste Stimme', 'Zweite Stimme')]
    domain_id = _create_domain_with_sentences(client, 'Revisionen', 1)
    assert domain_id
    catalog = _catalog(client)
    revisions = {voice: catalog[voice]['revision'] for voice in voices}
    body = {'domain_ids': [domain_id], 'voice_ids': voices, 'voice_mode': 'clone', 'max_attempts': 1}
    route = '/api/admin/finetune/generate'
    for invalid in ({**revisions, voices[1]: 'stale'}, {voices[0]: revisions[voices[0]]}):
        response = client.post(route, json={**body, 'expected_revision': invalid})
        assert response.status_code == 409
        assert response.json() == {'error': 'voice_revision_mismatch'}
        assert not state.store.jobs
        assert client.get(route + '/status').status_code == 404

    observations = []
    optimize = state.queue_service._optimize_spoken_text
    originals = {voice: state.store.voice_profiles[voice] for voice in voices}

    async def reassign(request, text, owner_scope):
        if request._voice_binding:
            original = originals[request.voice]
            state.store.voice_profiles[request.voice] = replace(original, ref_text='Neue Referenz.')
            assert request._voice_binding.profile.ref_text == original.ref_text
            observations.append(request._voice_binding.profile.revision)
        return await optimize(request, text, owner_scope)

    monkeypatch.setattr(state.queue_service, '_optimize_spoken_text', reassign)
    for fields in ({'expected_revision': revisions}, {}):
        response = client.post(route, json={**body, **fields})
        assert response.status_code == 200, response.content
        run = _wait_run(client, response.json()['run_id'])
        assert run['status'] == 'completed' and run['accepted'] == 2, run
        assert sorted(observations) == (sorted(revisions.values()) if fields else [])
        observations.clear()


def test_revision_migration_restart_and_material_change(tmp_path):
    store = InMemoryStore(max_queue_size=8)
    profile = VoiceProfileRecord('shared', 'Stimme', 'custom', utcnow(), audio_bytes=b'old', ref_text='Hallo.')
    store.voice_profiles[profile.voice_id] = profile
    store.save_voices(tmp_path)

    path = tmp_path / 'voice_profiles.json'
    legacy = json.loads(path.read_text(encoding='utf-8'))
    del legacy['shared']['revision']
    del legacy['shared']['revision_material']
    path.write_text(json.dumps(legacy), encoding='utf-8')

    def reload_store():
        loaded = InMemoryStore(max_queue_size=8)
        loaded.load_voices(tmp_path)
        return loaded

    migrated = reload_store().voice_profiles['shared'].revision
    assert reload_store().voice_profiles['shared'].revision == migrated

    (tmp_path / 'voices' / 'shared.wav').write_bytes(b'reassigned')
    loaded = reload_store()
    changed = loaded.voice_profiles['shared']
    assert changed.audio_bytes == b'reassigned'
    assert changed.revision != migrated
    assert reload_store().voice_profiles['shared'].revision == changed.revision

    prior_revision = changed.revision
    changed.voice_id = 'renamed'
    loaded.voice_profiles['renamed'] = loaded.voice_profiles.pop('shared')
    loaded.save_voices(tmp_path)
    renamed = reload_store().voice_profiles
    assert set(renamed) == {'renamed'}
    assert renamed['renamed'].revision == changed.revision != prior_revision


def test_admin_runs_are_refused_while_an_engine_switch_runs(fake_ming):
    """A revision-bound admin run is refused up front during a live switch, not created and cancelled later."""
    client = _client(fake_ming)
    try:
        voice_id = _upload(client, 'Benchmarkstimme')
        revision = _catalog(client)[voice_id]['revision']
        state = client.app.state
        old = GatedSynthesizer()
        state.synthesizer = old
        state.queue_service.synthesizer = old
        client.post('/v1/jobs', json={'input': 'Halte den Job an.', 'voice': 'Auto Voice'})
        assert old.started.wait(5)
        response = client.post('/api/admin/runtime/backend', json={'backend': 'ming'})
        assert response.status_code == 200 and response.json()['switch']['state'] == 'draining'
        assert switcher_for(state.store).switching

        benchmark = {
            'mode': 'iterations', 'iterations': 1, 'warmup_iterations': 0, 'text': 'Hallo.',
            'cases': [{'label': 'valid', 'request': {'voice': voice_id, 'model': 'k2-fsa/OmniVoice-Base',
                                                     'expected_revision': revision}}],
        }
        response = client.post('/api/admin/benchmarks/runs', json=benchmark)
        assert response.status_code == 409, response.text
        assert response.json() == {'error': 'voice_revision_mismatch'}
        assert client.get('/api/admin/benchmarks/runs').json() == []

        wer = {'request': {'voice': voice_id, 'model': 'k2-fsa/OmniVoice-Base', 'expected_revision': revision},
               'count': 1, 'vllm_base_url': 'mock', 'whisper_base_url': 'mock'}
        response = client.post('/api/admin/wer-benchmarks/runs', json=wer)
        assert response.status_code == 409, response.text
        assert response.json() == {'error': 'voice_revision_mismatch'}
        assert client.get('/api/admin/wer-benchmarks/runs').json() == []

        domain_id = _create_domain_with_sentences(client, 'Während des Wechsels', 1)
        response = client.post('/api/admin/finetune/generate', json={
            'domain_ids': [domain_id], 'voice_ids': [voice_id], 'voice_mode': 'clone',
            'expected_revision': {voice_id: revision}, 'max_attempts': 1,
        })
        assert response.status_code == 409, response.text
        assert response.json() == {'error': 'voice_revision_mismatch'}
        assert len(state.store.jobs) == 1, 'nothing new was accepted during the switch'

        old.gate.set()
        deadline = time.time() + 10
        while time.time() < deadline:
            body = client.get('/api/admin/runtime/engines').json()
            if body['switch']['state'] in {'ready', 'failed'}:
                break
            time.sleep(0.05)
        assert body['switch']['state'] == 'ready', body['switch']
    finally:
        _close(client)


# --- Befund 2 Tests: Prompt-/Codec-Cache der toten Revision ------------------------------------------------------

def test_stale_revision_prompt_stays_out_of_the_cache(client, monkeypatch):
    """A queued snapshot rendered after a replacement does not write its prompt back into store.prompt_cache."""
    state = client.app.state
    voice_id = _upload(client, 'Erste Stimme')
    original = state.store.voice_profiles[voice_id]
    assert original.audio_bytes is not None
    ref_text = original.ref_text or ''
    omni = OmniVoiceSynthesizer(state.settings, state.store)
    monkeypatch.setattr(omni, '_audio_bytes_to_prompt_audio', lambda profile: (b'prompt-audio', 24_000))
    prefix = omni._prompt_cache_prefix()
    stale_key = omni._voice_prompt_cache_key(profile=original, model_id=prefix, ref_text=ref_text)

    # The voice is replaced while the queue holds the approved snapshot; the router cleared the cache.
    state.store.voice_profiles[voice_id] = replace(original, audio_bytes=original.audio_bytes[:-2] + b'\x01\x00')
    state.store.prompt_cache.clear()

    # The job approved under the old revision renders its snapshot after the replacement.
    omni._clone_prompt_from_profile(original, ref_text=ref_text)
    assert stale_key not in state.store.prompt_cache

    # The current revision still caches its prompt as before.
    current = state.store.voice_profiles[voice_id]
    current_key = omni._voice_prompt_cache_key(profile=current, model_id=prefix, ref_text=ref_text)
    omni._clone_prompt_from_profile(current, ref_text=ref_text)
    assert current_key in state.store.prompt_cache


def test_replaced_voice_prompt_is_dropped_from_engine_and_off_disk(client):
    """Ming and Audio8: a snapshot of a replaced or deleted voice renders, but its prompt does not stay in the
    engine cache, and the ONNX engine does not write the codes to disk under a dead voice id."""
    state = client.app.state
    voice_id = _upload(client, 'Erste Stimme')
    original = state.store.voice_profiles[voice_id]
    assert original.audio_bytes is not None
    ref_text = original.ref_text or ''
    replacement = replace(original, audio_bytes=original.audio_bytes[:-2] + b'\x01\x00')
    assert replacement.revision != original.revision

    class RecordingEngine:
        """Stands in for the Ming/Audio8 engine: prompts, voice ids handed to the disk cache, drops."""

        def __init__(self):
            self.prompts = {}
            self.voice_ids = []
            self.dropped = []

        def voice_prompt(self, key, audio, sample_rate, ref_text, seed=0, voice_id=None):
            self.voice_ids.append(voice_id)
            self.prompts[key] = object()
            return self.prompts[key]

        def drop_voice(self, key):
            self.dropped.append(key)
            self.prompts.pop(key, None)

    for synth in (MingSynthesizer(state.settings, state.store),
                  Audio8Synthesizer(state.settings, state.store, variant='audio8_onnx')):
        state.store.voice_profiles[voice_id] = original  # each engine starts from the approved revision
        state.store.prompt_cache.clear()
        on_disk = getattr(synth, 'on_cpu', False)
        engine = RecordingEngine()
        # The approved request renders first: the engine caches the prompt of the current revision.
        synth._prompt_from_profile(engine, original, ref_text)
        key = next(iter(engine.prompts))
        assert key in synth._voice_keys
        if on_disk:
            assert engine.voice_ids[-1] == voice_id, 'the current revision still writes its codes to disk'
        # The voice is replaced and the cache cleared; the queued job still renders its approved snapshot.
        state.store.voice_profiles[voice_id] = replacement
        state.store.prompt_cache.clear()
        synth._prompt_from_profile(engine, original, ref_text)
        assert key not in synth._voice_keys
        assert key in engine.dropped
        if on_disk:
            assert engine.voice_ids[-1] is None, 'a dead revision must not reach the disk cache'


# --- Befund 3 Test: Meldung der Abweichung und Abbruch des Finetune-Laufs ----------------------------------------

def test_revision_mismatch_has_a_message_and_stops_the_finetune_attempt(client):
    assert str(VoiceRevisionMismatch()) == 'voice_revision_mismatch'

    state = client.app.state
    target = _Target(
        voice_label='Erste Stimme', mode='clone', voice_id='stale-voice', ref_text='Hallo.',
        model='k2-fsa/OmniVoice-Base', task_type=TaskType.base, sample_bytes=None,
        domain_id='domain-1', sentence='Hallo.', language_id='de',
        voice_binding=VoiceBinding('ming', None),
    )
    # The engine switched after the run was accepted: the binding names a backend that no longer runs.
    with pytest.raises(VoiceRevisionMismatch):
        asyncio.run(state.finetune_service._attempt_target(
            target, 0, 123, DatagenStartRequest(), 'mock', asyncio.Semaphore(1), asyncio.Semaphore(1)))
