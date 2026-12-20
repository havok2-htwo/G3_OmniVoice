"""table_speech over the API: request field, metadata, admin default, header, dry run, settings."""

from __future__ import annotations

import asyncio
import json

import pytest

from omnivoice_tts_server.config import Settings, load_runtime_settings
from omnivoice_tts_server.domain.models import SpeechRequest, TextOptimizationInfo, TextOptimizeRequest
from omnivoice_tts_server.text_optimizer import table_narration
from omnivoice_tts_server.text_optimizer.table_narration import NarrationResult

from test_text_optimization_api import make_client, make_queue, recorded_texts, submit

TABLE_TEXT = 'Punkte:\n\n| Name | Punkte |\n|---|---|\n| Anna | 7 |\n| Ben | 9 |\n\nFertig.'
ANNOUNCED = (
    'Punkte:\nEs folgt eine Tabelle mit zwei Zeilen und den Spalten Name und Punkte. Die Details stehen im Chat.\nFertig.'
)
NARRATED = 'Punkte:\nAnna hat sieben Punkte, Ben hat neun Punkte.\nFertig.'
# What table_speech 'off' speaks: the rows as the Markdown rules read them.
PLAIN = 'Punkte:\nName, Punkte.\nAnna, sieben.\nBen, neun.\nFertig.'


@pytest.fixture
def fake_llm(monkeypatch):
    """Replaces the vLLM call; ``answers`` maps a substring of the table input to a result (or an exception)."""
    calls: list[str] = []
    answers: dict[str, object] = {'Anna': NarrationResult('Anna hat 7 Punkte, Ben hat 9 Punkte.')}

    async def request_narration(verbalize_input: str, settings, **_session) -> NarrationResult:
        calls.append(verbalize_input)
        for key, answer in answers.items():
            if key in verbalize_input:
                if isinstance(answer, BaseException):
                    raise answer
                if callable(answer):
                    return await answer()
                return answer
        return NarrationResult('', error='llm_unavailable')

    monkeypatch.setattr(table_narration, 'request_narration', request_narration)
    return calls, answers


# --- QueueService ------------------------------------------------------------------------------------


def test_table_speech_needs_deterministic_optimization(tmp_path, fake_llm) -> None:
    queue, _ = make_queue(tmp_path)
    raw = submit(queue, SpeechRequest(input=TABLE_TEXT, language='de', table_speech='announce'))
    assert raw.text_optimization is None and raw.spoken_text is None
    announced = submit(queue, SpeechRequest(input=TABLE_TEXT, language='de', text_optimization=True, table_speech='announce'))
    assert announced.spoken_text == ANNOUNCED
    assert announced.text_optimization['table_speech'] == 'announce'
    assert announced.text_optimization['blocks'] == [
        {'kind': 'table', 'action': 'announce', 'reason': 'announce_mode', 'rows': 2, 'cols': 2, 'lines': None}
    ]
    plain = submit(queue, SpeechRequest(input=TABLE_TEXT, language='de', text_optimization=True))
    assert plain.spoken_text == PLAIN and plain.text_optimization['table_speech'] == 'off'
    assert plain.text_optimization['blocks'] is None
    assert fake_llm[0] == []


def test_metadata_and_the_admin_default_for_public_requests_only(tmp_path, fake_llm) -> None:
    queue, _ = make_queue(tmp_path, text_optimization_default='deterministic', table_speech_default='announce')
    assert submit(queue, SpeechRequest(input=TABLE_TEXT, language='de')).spoken_text == ANNOUNCED
    # Benchmark / WER / finetune jobs never follow the defaults.
    internal = submit(queue, SpeechRequest(input=TABLE_TEXT, language='de', text_optimization=True), owner_scope='benchmark')
    assert internal.spoken_text == PLAIN
    meta = submit(queue, SpeechRequest(input=TABLE_TEXT, language='de', metadata={'table_speech': 'narrate'}))
    assert meta.spoken_text == NARRATED
    field_wins = submit(
        queue, SpeechRequest(input=TABLE_TEXT, language='de', table_speech='off', metadata={'table_speech': 'narrate'})
    )
    assert field_wins.spoken_text == PLAIN
    assert len(fake_llm[0]) == 1


def test_narrate_with_a_fake_model(tmp_path, fake_llm, monkeypatch) -> None:
    calls, answers = fake_llm
    queue, _ = make_queue(tmp_path)

    def narrate(text: str = TABLE_TEXT):
        return submit(queue, SpeechRequest(input=text, language='de', text_optimization=True, table_speech='narrate'))

    job = narrate()
    assert job.spoken_text == NARRATED
    assert job.text_optimization['applied_rules'] == ['table_narration']
    assert calls == ['Table columns: Name, Punkte\nRow 1: Name = Anna; Punkte = 7\nRow 2: Name = Ben; Punkte = 9']

    answers['Anna'] = NarrationResult('Anna hat 7 Punkte, Ben hat 9 Punkte, zusammen 16.')
    invented = narrate()
    assert invented.spoken_text == ANNOUNCED
    assert invented.text_optimization['blocks'][0]['reason'] == 'numeric_anchor_violation'

    answers['Anna'] = NarrationResult('Table columns: Name, Punkte\nRow 1: Name = Anna', cut_at_limit=True)
    assert narrate().text_optimization['blocks'][0]['reason'] == 'cut_at_token_limit'

    answers['Anna'] = ConnectionError('refused')
    assert narrate().text_optimization['blocks'][0]['reason'] == 'error_connectionerror'

    async def late() -> NarrationResult:
        await asyncio.sleep(5)
        return NarrationResult('Anna hat 7 Punkte, Ben hat 9 Punkte.')

    answers['Anna'] = late
    monkeypatch.setattr(table_narration, 'NARRATION_TIMEOUT_SECONDS', 0.2)
    timed_out = narrate()
    assert timed_out.spoken_text == ANNOUNCED
    assert timed_out.text_optimization['blocks'][0]['reason'] == 'error_timeout'

    # An empty table is announced without a model call (Bug 830), and so is code.
    calls.clear()
    empty = narrate('Leer:\n| Datum | Kunde |\n|---|---|\n\n```\nx\n```')
    assert calls == []
    assert empty.spoken_text == (
        'Leer:\nEs folgt eine leere Tabelle mit den Spalten Datum und Kunde. Die Details stehen im Chat.\n'
        'Es folgt ein Codeblock mit einer Zeile. Die Details stehen im Chat.'
    )


def test_narrate_without_a_reachable_model_announces(tmp_path) -> None:
    # The test engine is the mock backend: request_narration makes no HTTP call there.
    queue, _ = make_queue(tmp_path, vllm_base_url='mock')
    job = submit(queue, SpeechRequest(input=TABLE_TEXT, language='de', text_optimization=True, table_speech='narrate'))
    assert job.spoken_text == ANNOUNCED
    assert job.text_optimization['blocks'][0]['reason'] == 'error_llm_unavailable'


def test_flag_validation_on_the_models() -> None:
    assert SpeechRequest(input='x', table_speech='Announce').table_speech == 'announce'
    assert SpeechRequest(input='x', table_speech='').table_speech is None
    assert SpeechRequest(input='x', table_speech='default').table_speech is None
    assert SpeechRequest(input='x').table_speech is None
    for bad in ('llm', True, 'on'):
        with pytest.raises(ValueError):
            SpeechRequest(input='x', table_speech=bad)
    with pytest.raises(ValueError):
        SpeechRequest(input='x', metadata={'table_speech': 'read'})
    with pytest.raises(ValueError):
        TextOptimizeRequest(input='x', table_speech='read')
    # A job recorded before table_speech existed still validates.
    old = TextOptimizationInfo(mode='deterministic', language='de', binding_origin='request', applied_rules=[])
    assert old.table_speech is None and old.blocks is None


def test_runtime_settings_persist_the_table_speech_default(tmp_path) -> None:
    (tmp_path / 'runtime_settings.json').write_text(json.dumps({'table_speech_default': 'narrate'}), encoding='utf-8')
    settings = Settings(data_dir=tmp_path)
    assert Settings(data_dir=tmp_path / 'fresh').table_speech_default == 'off'
    load_runtime_settings(settings)
    assert settings.table_speech_default == 'narrate'


def test_env_sets_the_table_speech_default(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv('OMNIVOICE_TTS_TABLE_SPEECH_DEFAULT', 'announce')
    assert Settings(data_dir=tmp_path).table_speech_default == 'announce'


# --- HTTP ------------------------------------------------------------------------------------------------


def test_speech_endpoint_field_metadata_header_and_422(fake_llm) -> None:
    client = make_client(sentence_chunking=False)
    seen = recorded_texts(client)
    response = client.post(
        '/v1/audio/speech',
        json={'input': TABLE_TEXT, 'language': 'de', 'text_optimization': 'deterministic', 'table_speech': 'announce'},
    )
    assert response.status_code == 200
    assert response.headers['x-text-optimization'] == (
        'deterministic; language=de; rules=table_announcement; table_speech=announce'
    )
    # OpenAI SDK clients send it in extra_body.metadata.
    meta = client.post(
        '/v1/audio/speech',
        json={'input': TABLE_TEXT, 'language': 'de', 'metadata': {'text_optimization': 'deterministic', 'table_speech': 'narrate'}},
    )
    assert meta.status_code == 200
    assert meta.headers['x-text-optimization'].endswith('rules=table_narration; table_speech=narrate')
    plain = client.post('/v1/audio/speech', json={'input': 'Um 9 Uhr.', 'language': 'de', 'text_optimization': 'deterministic'})
    assert plain.headers['x-text-optimization'] == 'deterministic; language=de; rules=time_de_hour_only'
    assert seen == [ANNOUNCED, NARRATED, 'Um neun Uhr.']
    for bad in ({'table_speech': 'read'}, {'metadata': {'table_speech': 'read'}}):
        assert client.post('/v1/audio/speech', json={'input': 'x', **bad}).status_code == 422


def test_synthesize_reports_the_blocks() -> None:
    client = make_client()
    payload = client.post(
        '/api/v1/synthesize',
        json={'input': TABLE_TEXT, 'language': 'de', 'text_optimization': True, 'table_speech': 'announce'},
    ).json()
    info = payload['text_optimization']
    assert info['spoken_text'] == ANNOUNCED and info['table_speech'] == 'announce'
    assert info['blocks'] == [
        {'kind': 'table', 'action': 'announce', 'reason': 'announce_mode', 'rows': 2, 'cols': 2, 'lines': None}
    ]
    detail = client.get(f"/api/admin/jobs/{payload['job_id']}").json()
    assert detail['text_optimization']['blocks'][0]['reason'] == 'announce_mode'
    plain = client.post('/api/v1/synthesize', json={'input': 'Um 9 Uhr.', 'language': 'de', 'text_optimization': True}).json()
    assert plain['text_optimization']['table_speech'] == 'off' and plain['text_optimization']['blocks'] is None


def test_dry_run_endpoints_accept_table_speech(fake_llm) -> None:
    client = make_client()
    announced = client.post('/api/v1/text/optimize', json={'input': TABLE_TEXT, 'language': 'de', 'table_speech': 'announce'})
    assert announced.status_code == 200
    body = announced.json()
    assert body['text'] == ANNOUNCED and body['table_speech'] == 'announce'
    assert body['blocks'][0]['action'] == 'announce'
    assert body['sentences'][0] == 'Punkte:'
    narrated = client.post('/api/admin/text/optimize', json={'input': TABLE_TEXT, 'language': 'de', 'table_speech': 'narrate'})
    assert narrated.json()['text'] == NARRATED and narrated.json()['blocks'][0]['action'] == 'narrate'
    assert len(fake_llm[0]) == 1
    default = client.post('/api/v1/text/optimize', json={'input': TABLE_TEXT, 'language': 'de'}).json()
    assert default['text'] == PLAIN and default['table_speech'] == 'off' and default['blocks'] == []
    code_only = client.post('/api/v1/text/optimize', json={'input': '```\ncode\n```', 'language': 'de', 'table_speech': 'announce'})
    assert code_only.status_code == 200
    assert code_only.json()['text'] == 'Es folgt ein Codeblock mit einer Zeile. Die Details stehen im Chat.'
    assert client.post('/api/v1/text/optimize', json={'input': 'x', 'table_speech': 'read'}).status_code == 422


def test_admin_settings_roundtrip_for_the_table_speech_default() -> None:
    client = make_client(sentence_chunking=False)
    assert client.get('/api/admin/settings').json()['table_speech_default'] == 'off'
    updated = client.put('/api/admin/settings', json={'text_optimization_default': 'deterministic', 'table_speech_default': 'announce'})
    assert updated.status_code == 200 and updated.json()['table_speech_default'] == 'announce'
    saved = json.loads((client.app.state.settings.data_dir / 'runtime_settings.json').read_text(encoding='utf-8'))
    assert saved['table_speech_default'] == 'announce'
    seen = recorded_texts(client)
    assert client.post('/v1/audio/speech', json={'input': TABLE_TEXT, 'language': 'de'}).status_code == 200
    explicit_off = client.post('/v1/audio/speech', json={'input': TABLE_TEXT, 'language': 'de', 'table_speech': 'off'})
    assert explicit_off.status_code == 200 and 'table_speech' not in explicit_off.headers['x-text-optimization']
    assert seen == [ANNOUNCED, PLAIN]
    # The dry run follows the admin default as well.
    assert client.post('/api/v1/text/optimize', json={'input': TABLE_TEXT, 'language': 'de'}).json()['table_speech'] == 'announce'
    assert client.put('/api/admin/settings', json={'table_speech_default': 'read'}).status_code == 422
