"""The optional HTTPS port on the real G3_OmniVoice server (mock engine): the start command of production as a process of
its own, both ports, the same API key, speech, streaming and upload. No model, no GPU."""
from __future__ import annotations

import contextlib
import json
import os
import signal
import ssl
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from omnivoice_tts_server import g3_tls
from test_app import PROJECT_ROOT, TEST_ADMIN_PASSWORD, make_client, make_wav_bytes
from test_admin_contract import Anonymous
from test_g3_tls import free_port

TEXT = 'Erster Satz ist lang genug. Zweiter Satz ist lang genug.'
MODEL = 'k2-fsa/OmniVoice-AutoVoice'
PORTS = '/api/admin/ports'


def test_route_answers_without_a_key_before_the_catch_all() -> None:
    client = make_client()
    client.post('/api/admin/api-keys', json={'alias': 'tls'})
    anon = Anonymous(client)
    assert anon.get('/v1/models').status_code == 401
    response = anon.get('/v1/tls')
    assert response.status_code == 200
    assert response.json() == {'schema': 1, 'enabled': False}
    assert response.headers['cache-control'] == 'no-store'


def test_ports_need_the_login_and_no_other_site(monkeypatch) -> None:
    monkeypatch.setattr(g3_tls, '_http', ('0.0.0.0', 8091))
    monkeypatch.setattr(g3_tls, '_two_ports', None)
    client = make_client()
    shown = client.get(PORTS)
    assert shown.status_code == 200 and shown.headers['cache-control'] == 'no-store'
    assert shown.json() == {
        'schema': 1,
        'http': {'host': '0.0.0.0', 'port': 8091},
        'https': {'enabled': False, 'port': None, 'saved_port': None, 'default_port': None, 'error': None},
    }
    foreign = client.put(PORTS, json={'https_port': 18800}, headers={'Origin': 'http://evil.example'})
    assert foreign.status_code == 403
    own = client.put(PORTS, json={'https_port': 18800}, headers={'Origin': 'http://testserver'})
    assert own.status_code == 409 and own.json()['code'] == 'https_off'
    assert client.put(PORTS, json={'https_port': 8091}).json()['code'] == 'invalid_port'
    token = client.post('/api/admin/api-keys', json={'alias': 'ports'}).json()['token']
    for headers in ({}, {'Authorization': f'Bearer {token}'}):  # a client key is no admin login
        assert Anonymous(client).get(PORTS, headers=headers).status_code == 401
        assert Anonymous(client).put(PORTS, json={'https_port': None}, headers=headers).status_code == 401


class Server:
    """`python -m omnivoice_tts_server.main` with the mock engine and all runtime data below tmp_path."""

    def __init__(self, tmp_path: Path, **env: str) -> None:
        self.port, self.tls_port = free_port(), free_port()
        self.data_dir, self.log = tmp_path / 'data', tmp_path / 'server.log'
        clean = {name: value for name, value in os.environ.items() if not name.startswith(('G3_TLS_', 'OMNIVOICE_TTS_'))}
        self.env = {
            **clean,
            'PYTHONPATH': os.pathsep.join([str(PROJECT_ROOT / 'backend' / 'src'), clean.get('PYTHONPATH', '')]),
            'PYTHONUTF8': '1',
            'CUDA_VISIBLE_DEVICES': '',
            'OMNIVOICE_TTS_RUNTIME_BACKEND': 'mock',
            'OMNIVOICE_TTS_HOST': '127.0.0.1',
            'OMNIVOICE_TTS_PORT': str(self.port),
            'OMNIVOICE_TTS_DATA_DIR': str(self.data_dir),
            'OMNIVOICE_TTS_MODELS_ROOT_DIR': str(tmp_path / 'models'),
            'OMNIVOICE_TTS_ACTIVE_MODEL': MODEL,
            'OMNIVOICE_TTS_DEFAULT_VOICE': 'Auto Voice',
            'G3_TLS_PORT': str(self.tls_port),
            **env,
        }
        self.process: subprocess.Popen | None = None

    @property
    def http(self) -> str:
        return f'http://127.0.0.1:{self.port}'

    @property
    def https(self) -> str:
        return f'https://127.0.0.1:{self.tls_port}'

    def start(self) -> dict:
        flags = {'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == 'nt' else {}
        with self.log.open('ab') as log:
            self.process = subprocess.Popen([sys.executable, '-u', '-m', 'omnivoice_tts_server.main'], env=self.env,
                                            stdin=subprocess.DEVNULL, stdout=log, stderr=log, **flags)
        deadline = time.monotonic() + 120
        while True:
            try:
                return httpx.get(self.http + '/v1/tls', trust_env=False).json()
            except httpx.TransportError:
                assert self.process.poll() is None and time.monotonic() < deadline, self.output()
                time.sleep(0.2)

    def stop(self) -> None:
        """The signal of the systemd unit (KillSignal=SIGINT)."""
        assert self.process is not None
        self.process.send_signal(signal.CTRL_BREAK_EVENT if os.name == 'nt' else signal.SIGINT)
        self.process.wait(30)

    def output(self) -> str:
        return self.log.read_text(encoding='utf-8', errors='replace')

    def clients(self, info: dict, **headers: str) -> tuple[httpx.Client, httpx.Client]:
        """(HTTP, HTTPS); the second one trusts nothing but the reported CA."""
        shared = {'headers': headers, 'trust_env': False, 'timeout': 60}
        verify = ssl.create_default_context(cadata=info['ca_pem'])
        return httpx.Client(base_url=self.http, **shared), httpx.Client(base_url=self.https, verify=verify, **shared)


@contextlib.contextmanager
def running(tmp_path: Path, **env: str):
    pytest.importorskip('torch')  # main() sets torch flags
    server = Server(tmp_path, **env)
    try:
        yield server, server.start()
    finally:
        if server.process is not None and server.process.poll() is None:
            server.process.kill()
            server.process.wait(10)


def admin_client(plain: httpx.Client, secure: httpx.Client) -> None:
    """Log in over HTTPS; the session belongs to the HTTPS address."""
    login = secure.post('/api/admin/auth/login', json={'username': 'admin', 'password': 'admin'})
    assert login.status_code == 200, login.text
    assert 'secure' in login.headers['set-cookie'].lower()
    changed = secure.post('/api/admin/auth/change-password',
                          json={'current_password': 'admin', 'new_password': TEST_ADMIN_PASSWORD})
    assert changed.status_code == 200, changed.text
    assert plain.get('/api/admin/settings').status_code == 401


def test_real_server_on_both_ports(tmp_path) -> None:
    pytest.importorskip('cryptography')
    with running(tmp_path, G3_TLS_ENABLED='1', G3_TLS_NAMES='192.0.2.10') as (server, info):
        assert info['enabled'] is True, server.output()
        assert info['port'] == server.tls_port and info['names'][0] == '192.0.2.10'
        assert sorted(path.name for path in (server.data_dir / 'tls').iterdir()) == ['ca.pem', 'server.key', 'server.pem']
        plain, secure = server.clients(info)
        with plain, secure:
            assert secure.get('/v1/tls').json() == info
            for path in ('/v1/models', '/v1/voices', '/v1/capabilities'):
                answers = [client.get(path) for client in (plain, secure)]
                assert [answer.status_code for answer in answers] == [200, 200]
                assert answers[0].json() == answers[1].json()
            admin_client(plain, secure)
            token = secure.post('/api/admin/api-keys', json={'alias': 'both ports'}).json()['token']
            # A multipart upload with a session of the HTTPS address, larger than one TLS record and one read.
            frames = make_wav_bytes() + bytes(3_000_000)
            upload = secure.post('/api/admin/voices', files={'audio_sample': ('voice.wav', frames, 'audio/wav')},
                                 data={'name': 'Over TLS', 'consent': 'true', 'ref_text': 'Hallo.'})
            assert upload.status_code == 200, upload.text
        anonymous = server.clients(info)
        with anonymous[0], anonymous[1]:
            for client in anonymous:  # the key is needed on both ports, /v1/tls stays open
                for path in ('/v1/models', '/v1/load'):
                    assert client.get(path).status_code == 401
                assert client.post('/v1/audio/speech', json={'input': TEXT}).status_code == 401
                assert client.get('/v1/tls').json() == info
        for headers in ({'Authorization': f'Bearer {token}'}, {'X-API-Key': token}):
            spoken, streamed = [], []
            clients = server.clients(info, **headers)
            with clients[0], clients[1]:
                for client in clients:
                    assert client.get('/v1/models').status_code == 200
                    assert 'Over TLS' in client.get('/v1/voices').text
                    load = client.get('/v1/load').json()
                    assert (load['object'], load['service']) == ('load', 'tts')
                    speech = client.post('/v1/audio/speech', json={'input': TEXT, 'response_format': 'wav'})
                    assert speech.status_code == 200, speech.text
                    spoken.append(speech.content)
                    with client.stream('POST', '/v1/audio/speech', json={'input': TEXT, 'stream': True,
                                                                         'response_format': 'pcm'}) as response:
                        assert response.status_code == 200
                        streamed.append(b''.join(response.iter_bytes()))
                    with client.stream('POST', '/api/v1/synthesize/stream', json={'input': TEXT}) as response:
                        events = [json.loads(line)['type'] for line in response.iter_lines() if line]
                    assert events[0] == 'start' and events[-1] == 'done' and 'chunk' in events
            assert spoken[0][:4] == b'RIFF' and spoken[0] == spoken[1]
            assert streamed[0] and streamed[0] == streamed[1]
        server.stop()
        # Restart: the certificate, the key and the upload are still there.
        assert server.start() == info
        plain, secure = server.clients(info, Authorization=f'Bearer {token}')
        with plain, secure:
            assert secure.get('/v1/models').status_code == plain.get('/v1/models').status_code == 200
            assert 'Over TLS' in secure.get('/v1/voices').text
        server.stop()
        output = server.output()
        assert output.count('[G3_TLS] FIRST START of HTTPS') == 1 and output.count('[G3_TLS] HTTPS on ') == 2
        assert output.count('shutdown complete') >= 2 and 'Traceback' not in output
        assert token not in output and 'PRIVATE KEY' not in output


def test_dashboard_stream_over_https_ends_with_the_client(tmp_path) -> None:
    pytest.importorskip('cryptography')
    with running(tmp_path, G3_TLS_ENABLED='1') as (server, info):
        plain, secure = server.clients(info)
        with plain, secure:
            admin_client(plain, secure)
            with secure.stream('GET', '/api/admin/dashboard/stream') as response:
                lines = response.iter_lines()
                seen = 0
                while seen < 2:  # the second snapshot comes while the response is still open
                    seen += next(lines).startswith('event: dashboard.snapshot')
        server.stop()
        assert 'Traceback' not in server.output()


def test_real_server_changes_its_https_port_under_an_open_dashboard(tmp_path) -> None:
    with running(tmp_path, G3_TLS_ENABLED='1') as (server, info):
        plain, secure = server.clients(info)
        new, file = free_port(), server.data_dir / 'tls-port.json'
        with plain, secure:
            assert secure.put(PORTS, json={'https_port': new}).status_code == 401
            admin_client(plain, secure)
            foreign = secure.put(PORTS, json={'https_port': new}, headers={'Origin': 'https://evil.example'})
            assert foreign.status_code == 403
            assert secure.get('/v1/tls').json() == info and not file.exists()
            with secure.stream('GET', '/api/admin/dashboard/stream') as dashboard:  # it never ends by itself
                lines = dashboard.iter_lines()
                next(lines)
                answer = secure.put(PORTS, json={'https_port': new}, headers={'Origin': server.https})
                assert answer.status_code == 200, answer.text
                assert answer.json() == {
                    'schema': 1,
                    'http': {'host': '127.0.0.1', 'port': server.port},
                    'https': {'enabled': True, 'port': new, 'saved_port': new, 'default_port': server.tls_port,
                              'error': None},
                }
                assert any(line.startswith('event: dashboard.snapshot') for line in lines)  # it goes on
                with pytest.raises(httpx.ConnectError):
                    httpx.get(server.https + '/v1/tls', trust_env=False)
            cookies = secure.cookies
        assert json.loads(file.read_text(encoding='utf-8')) == {'schema': 1, 'https_port': new}
        server.stop()
        assert server.start() == {**info, 'port': new}  # the same certificate and CA
        with server.clients(info)[1] as secure:
            secure.base_url, secure.cookies = f'https://127.0.0.1:{new}', cookies  # the login goes on, too
            assert secure.put(PORTS, json={'https_port': None}).json()['https']['port'] == server.tls_port
        assert httpx.get(server.http + '/v1/tls', trust_env=False).json() == info and not file.exists()
        server.stop()
        assert 'Traceback' not in server.output()


def test_real_server_without_https_is_unchanged(tmp_path) -> None:
    with running(tmp_path) as (server, info):
        assert info == {'schema': 1, 'enabled': False}
        with pytest.raises(httpx.ConnectError):
            httpx.get(server.https + '/v1/tls', trust_env=False)
        assert httpx.get(server.http + '/v1/models', trust_env=False).status_code == 200
        assert not (server.data_dir / 'tls').exists()
        server.stop()
        assert 'G3_TLS' not in server.output()


def test_real_server_writes_access_lines_only_to_the_debug_log_on_both_ports(tmp_path) -> None:
    with running(tmp_path, G3_TLS_ENABLED='1') as (server, info):
        plain, secure = server.clients(info)
        with plain, secure:
            for client in (plain, secure):
                assert client.get('/v1/models').status_code == 200
            admin_client(plain, secure)
            log = server.data_dir / 'debug.log'
            assert not log.exists()
            assert secure.put('/api/admin/debug', json={'on': True, 'hours': 1}).json()['on'] is True
            time.sleep(1.5)
            for base in (plain, secure):
                with httpx.Client(base_url=base.base_url, verify=False, trust_env=False) as fresh:
                    assert fresh.get('/v1/voices?key=geheim').status_code == 200
            lines = [json.loads(line) for line in log.read_text(encoding='utf-8').splitlines()]
            access = [line for line in lines if line['kind'] == 'access' and line['path'] == '/v1/voices']
            assert len(access) == 2 and all(line['client'].startswith('127.0.0.1') for line in access)
            assert 'geheim' not in log.read_text(encoding='utf-8')
            assert secure.put('/api/admin/debug', json={'on': False}).json()['on'] is False
            assert not log.exists()
    assert '"GET /' not in server.output() and '"PUT /' not in server.output()
