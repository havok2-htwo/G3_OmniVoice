"""A client that goes away during a request without streaming: its job is cancelled, everybody else's goes on.

Real sockets (uvicorn, HTTP and the shared HTTPS port), mock engine with a gate: no model, no GPU.
"""
from __future__ import annotations

import contextlib
import http.client
import json
import ssl
import threading
import time

import httpx
import pytest

from omnivoice_tts_server import g3_tls
from omnivoice_tts_server.app import create_app
from omnivoice_tts_server.config import Settings
from omnivoice_tts_server.domain.models import JobStatus
from omnivoice_tts_server.runtime_v2 import MockSynthesizer
from test_g3_tls import free_port, until

ROUTES = ['/v1/audio/speech', '/api/v1/synthesize']


class GatedSynthesizer(MockSynthesizer):
    """Every batch waits for the gate. Rendered texts are kept per batch."""

    def __init__(self) -> None:
        super().__init__()
        self.gate = threading.Event()
        self.batches: list[list[str]] = []

    async def render_batch(self, items):
        import asyncio

        self.batches.append([item.text for item in items])
        while not self.gate.is_set():
            await asyncio.sleep(0.01)
        return await super().render_batch(items)


class Service:
    def __init__(self, tmp_path, **settings) -> None:
        self.port = free_port()
        values = dict(runtime_backend='mock', models_root_dir=tmp_path / 'models', data_dir=tmp_path / 'data',
                      active_model='k2-fsa/OmniVoice-AutoVoice', default_voice='Auto Voice', max_parallel_requests=4,
                      batch_wait_ms=0)
        self.app = create_app(Settings(**{**values, **settings}))
        self.engine = GatedSynthesizer()
        self.server = g3_tls.build_server(self.app, service='tts', host='127.0.0.1', port=self.port,
                                          tls_dir=tmp_path / 'tls')
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self) -> 'Service':
        self.thread.start()
        until(lambda: self.server.started)
        self.app.state.queue_service.synthesizer = self.engine
        return self

    def __exit__(self, *_) -> None:
        self.engine.gate.set()
        self.server.should_exit = True
        self.thread.join(20)
        assert not self.thread.is_alive()

    @property
    def http(self) -> str:
        return f'http://127.0.0.1:{self.port}'

    def job(self, text: str):
        return next((job for job in list(self.app.state.store.jobs.values()) if job.request.input == text), None)

    def send(self, route: str, text: str, secure: bool = False) -> http.client.HTTPConnection:
        """Send a request and do not wait for the answer."""
        if secure:
            info = httpx.get(self.http + '/v1/tls', trust_env=False).json()
            connection = http.client.HTTPSConnection('127.0.0.1', info['port'], timeout=30,
                                                     context=ssl.create_default_context(cadata=info['ca_pem']))
        else:
            connection = http.client.HTTPConnection('127.0.0.1', self.port, timeout=30)
        connection.request('POST', route, json.dumps({'input': text}), {'Content-Type': 'application/json'})
        until(lambda: self.job(text) is not None)
        return connection


@pytest.mark.parametrize('secure', [False, True], ids=['http', 'https'])
@pytest.mark.parametrize('route', ROUTES)
def test_only_the_job_of_the_client_that_left_is_cancelled(tmp_path, monkeypatch, route, secure) -> None:
    if secure:
        pytest.importorskip('cryptography')
        monkeypatch.setenv('G3_TLS_ENABLED', '1')
        monkeypatch.setenv('G3_TLS_PORT', str(free_port()))
    with Service(tmp_path) as service, contextlib.ExitStack() as stack:
        first = stack.enter_context(contextlib.closing(service.send(route, 'Der erste Text belegt die Engine.')))
        until(lambda: service.engine.batches)
        # The same text for all others: nothing is shared, so the one that leaves takes nobody along.
        leaver = service.send(route, 'Alle sagen dasselbe.', secure)
        doomed = service.job('Alle sagen dasselbe.')
        stored = httpx.post(service.http + '/v1/jobs', json={'input': 'Alle sagen dasselbe.'}, trust_env=False).json()
        waiting = stack.enter_context(contextlib.closing(service.send(route, 'Der letzte Text wartet geduldig.')))
        leaver.close()
        until(lambda: doomed.status == JobStatus.cancelled, 5)  # at once, while the engine is still busy
        assert not service.engine.gate.is_set()
        service.engine.gate.set()
        for connection in (first, waiting):
            assert connection.getresponse().status == 200
        until(lambda: service.app.state.store.jobs[stored['job_id']].status == JobStatus.completed)
        audio = httpx.get(f"{service.http}/v1/jobs/{stored['job_id']}/audio", trust_env=False)
        assert audio.status_code == 200 and audio.content[:4] == b'RIFF'
        assert doomed.status == JobStatus.cancelled and not doomed.final_audio
        assert sum(batch.count('Alle sagen dasselbe.') for batch in service.engine.batches) == 1  # the stored job


@pytest.mark.parametrize('route', ROUTES)
def test_running_job_stops_after_its_batch(tmp_path, route) -> None:
    text = 'Der erste Satz ist lang genug. Der zweite Satz ist lang genug. Der dritte Satz ist lang genug.'
    with Service(tmp_path, max_batch_size=1, max_parallel_requests=1, short_sentence_merge_max_chars=0,
                 following_sentence_merge_min_chars=0) as service:
        leaver = service.send(route, text)
        job = service.job(text)
        until(lambda: service.engine.batches)
        assert job.metrics['sentences_total'] == 3 and len(service.engine.batches[0]) == 1
        leaver.close()
        until(lambda: job.status == JobStatus.cancelling, 5)
        service.engine.gate.set()
        until(lambda: job.status == JobStatus.cancelled, 5)
        assert len(service.engine.batches) == 1
        answer = httpx.post(service.http + route, json={'input': 'Der Dienst antwortet weiter.'}, trust_env=False)
        assert answer.status_code == 200


@pytest.mark.parametrize('route', ROUTES)
def test_finished_job_stays_when_the_client_leaves_afterwards(tmp_path, route) -> None:
    with Service(tmp_path) as service:
        service.engine.gate.set()
        connection = service.send(route, 'Fertig ist fertig.')
        assert connection.getresponse().status == 200
        connection.close()
        time.sleep(0.3)
        job = service.job('Fertig ist fertig.')
        assert job.status == JobStatus.completed and job.final_audio
