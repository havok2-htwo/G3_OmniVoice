"""GET /v1/load on the real G3_OmniVoice app (mock engine): wired before the frontend catch-all, same gate as
/v1/models, speech routes and /v1/jobs jobs count for their sender."""
from __future__ import annotations

import time
import uuid

from test_admin_contract import Anonymous
from test_app import make_client, wait_for_admin_job_status


def _sender() -> str:
    return f'genesis3:test-{uuid.uuid4().hex[:8]}'


def test_load_route_answers_json_not_the_catch_all() -> None:
    client = make_client()
    response = client.get('/v1/load?history=1')
    assert response.status_code == 200
    body = response.json()
    assert body['object'] == 'load' and body['service'] == 'tts'
    assert body['windows_s'] == [1, 5, 10, 30, 60]
    assert body['queued'] == 0 and body['inflight'] == 0
    assert len(body['history']['points']) == 90
    assert response.headers['cache-control'] == 'no-store'
    assert 'history' not in client.get('/v1/load').json()


def test_load_route_uses_the_models_gate() -> None:
    client = make_client()
    created = client.post('/api/admin/api-keys', json={'alias': 'load'}).json()
    anon = Anonymous(client)
    assert anon.get('/v1/models').status_code == 401
    assert anon.get('/v1/load').status_code == 401
    assert anon.get('/v1/load', headers={'Authorization': f"Bearer {created['token']}"}).status_code == 200


def test_speech_requests_count_for_their_sender() -> None:
    client = make_client()
    sender = _sender()
    headers = {'X-G3-Client': sender}
    response = client.post('/v1/audio/speech', json={'input': 'Hallo Welt', 'response_format': 'wav'}, headers=headers)
    assert response.status_code == 200
    time.sleep(1.05)  # the windows cover completed seconds
    body = client.get('/v1/load', headers=headers).json()
    assert body['clients']['self']['requests_per_s']['5'] > 0
    assert body['clients']['self']['inflight'] == 0
    other = client.get('/v1/load', headers={'X-G3-Client': 'someone-else'}).json()
    assert other['clients']['self']['requests_per_s']['5'] == 0
    assert other['clients']['others']['requests_per_s']['5'] > 0


def test_a_v1_jobs_job_counts_until_it_ends() -> None:
    client = make_client()
    sender = _sender()
    headers = {'X-G3-Client': sender}
    create = client.post('/v1/jobs', json={'input': 'Zähl mich mit'}, headers=headers)
    assert create.status_code == 200
    wait_for_admin_job_status(client, create.json()['job_id'], {'completed'})
    # The counting task ends right after the job; give it a moment, then one completed second.
    deadline = time.time() + 3.0
    while time.time() < deadline and client.get('/v1/load', headers=headers).json()['inflight']:
        time.sleep(0.05)
    time.sleep(1.05)
    body = client.get('/v1/load', headers=headers).json()
    assert body['inflight'] == 0
    # One job, one request: the POST itself is not measured on top.
    assert body['clients']['self']['requests_per_s']['5'] == 0.2
    assert body['clients']['self']['busy']['5'] > 0
