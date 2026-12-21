from __future__ import annotations

import json
from dataclasses import replace

import pytest

from omnivoice_tts_server.api import router_v2
from omnivoice_tts_server.domain.state import InMemoryStore, VoiceProfileRecord, utcnow
from omnivoice_tts_server.ming_runtime import MingSynthesizer
from omnivoice_tts_server.runtime_v2 import OmniVoiceSynthesizer
from test_app import make_client, make_wav_bytes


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


@pytest.mark.parametrize(('stream', 'response_format'), [(False, 'wav'), (True, 'pcm'), (True, 'opus')])
def test_stale_revision_stops_speech_before_work(client, monkeypatch, stream, response_format):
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
        response = client.post('/v1/audio/speech', json={**body, 'voice': requested})
        assert response.status_code == 409
        assert response.json() == {'error': 'voice_revision_mismatch'}


@pytest.mark.parametrize('stream', [False, True])
def test_approved_request_keeps_its_prompt_during_reassignment(client, monkeypatch, stream):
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
    body = {'input': 'Hallo.', 'voice': voice_id, 'stream': stream, 'response_format': 'pcm' if stream else 'wav'}
    for fields, profile in (
        ({'expected_revision': revision}, original),
        ({'expected_revision': replacement.revision}, replacement),
        ({}, replacement),
    ):
        response = client.post('/v1/audio/speech', json={**body, **fields})
        assert response.status_code == 200, response.content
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
