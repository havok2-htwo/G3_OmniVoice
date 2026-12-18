"""Ogg/Opus streaming (stream: true + response_format "opus") on /v1/audio/speech and the NDJSON route."""

from __future__ import annotations

import asyncio
import base64
import json
import math
import struct
import subprocess
import time

import pytest

from omnivoice_tts_server import opus_stream
from omnivoice_tts_server.audio_export import _ffmpeg_executable
from omnivoice_tts_server.opus_stream import (
    AvOpusStreamEncoder,
    OggOpusStreamEncoder,
    OggPageSplitter,
    ogg_crc,
    ogg_page_granule,
)

from test_app import make_client

needs_libopus = pytest.mark.skipif(not opus_stream.opus_stream_available(), reason='ffmpeg without libopus')

TWO_SENTENCES = 'Erster Satz ist lang genug. Zweiter Satz ist lang genug.'


@pytest.fixture(autouse=True, params=['av', 'ffmpeg'])
def encoder_kind(request, monkeypatch) -> str:
    """Every test once per encoder: PyAV in process (skipped without av) and the ffmpeg child process."""
    if request.param == 'av':
        if not opus_stream.av_opus_available():
            pytest.skip('PyAV with libopus not installed')
    else:
        monkeypatch.setattr(opus_stream, 'av_opus_available', lambda: False)
    return request.param


def _encoder_type(kind: str):
    return AvOpusStreamEncoder if kind == 'av' else OggOpusStreamEncoder


def _pages(body: bytes) -> list[bytes]:
    splitter = OggPageSplitter()
    pages = splitter.push(body)
    assert splitter.pending_bytes == 0, 'the stream ends inside a page'
    return pages


def _decode_to_pcm(ogg: bytes, rate: int) -> bytes:
    completed = subprocess.run(
        [_ffmpeg_executable(), '-hide_banner', '-loglevel', 'error', '-i', 'pipe:0', '-f', 's16le', '-ar', str(rate), '-ac', '1', 'pipe:1'],
        input=ogg,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=60,
        check=True,
    )
    return completed.stdout


def _dominant_hz(pcm: bytes, rate: int) -> float:
    samples = struct.unpack(f'<{len(pcm) // 2}h', pcm)
    crossings = sum(1 for a, b in zip(samples, samples[1:]) if a < 0 <= b)
    return crossings / (len(samples) / rate)


def _sine(rate: int, ms: int, hz: float = 440.0, start: int = 0) -> bytes:
    count = rate * ms // 1000
    return struct.pack(f'<{count}h', *(int(9000 * math.sin(2 * math.pi * hz * (start + i) / rate)) for i in range(count)))


@needs_libopus
def test_speech_stream_opus_sends_whole_ogg_pages_with_end_flag() -> None:
    client = make_client(sentence_chunking=True, short_sentence_merge_max_chars=0, following_sentence_merge_min_chars=0)
    with client.stream(
        'POST', '/v1/audio/speech', json={'input': TWO_SENTENCES, 'stream': True, 'response_format': 'opus'}
    ) as response:
        assert response.status_code == 200
        assert response.headers['content-type'] == 'audio/ogg; codecs=opus'
        assert response.headers['x-opus-bitrate'] == '64'
        body = b''.join(response.iter_bytes())
    pages = _pages(body)
    head, tags, audio = pages[0], pages[1], pages[2:]
    assert head[5] == 0x02 and head[28:36] == b'OpusHead'
    version, channels, pre_skip, input_rate = struct.unpack('<BBHI', head[36:44])
    assert (version, channels, input_rate) == (1, 1, 24000)
    assert pre_skip > 0
    assert tags[28:36] == b'OpusTags'
    assert audio and all(page[5] & 0x04 == 0 for page in audio[:-1])
    assert audio[-1][5] & 0x04, 'a clean end carries the end-of-stream page'
    # One 20 ms packet per page: the granule advances by 960 (48 kHz) per page.
    steps = {ogg_page_granule(b) - ogg_page_granule(a) for a, b in zip(audio, audio[1:-1])}
    assert steps == {960}
    # The decoded stream is as long as the audio the job keeps (Opus pads to whole 20 ms frames, trimmed by the granule).
    (job_id,) = list(client.app.state.store.jobs)
    job = client.app.state.store.jobs[job_id]
    pcm_bytes = len(job.final_audio) - 44
    decoded = _decode_to_pcm(body, 24000)
    assert abs(len(decoded) - pcm_bytes) <= 2 * 24  # within 1 ms
    assert job.stream_chunks.qsize() == 0 and job.pcm_parts == []


@needs_libopus
def test_speech_stream_opus_bitrate_choices() -> None:
    client = make_client()
    sizes = {}
    for rate in (64, 128):
        with client.stream(
            'POST',
            '/v1/audio/speech',
            json={'input': TWO_SENTENCES, 'stream': True, 'response_format': 'opus', 'opus_bitrate': rate},
        ) as response:
            assert response.headers['x-opus-bitrate'] == str(rate)
            sizes[rate] = len(b''.join(response.iter_bytes()))
    assert sizes[64] < sizes[128]
    refused = client.post(
        '/v1/audio/speech', json={'input': 'x', 'stream': True, 'response_format': 'opus', 'opus_bitrate': 80}
    )
    assert refused.status_code == 422


def test_stream_without_opus_stays_pcm() -> None:
    client = make_client()
    for extra in ({}, {'response_format': 'wav'}, {'response_format': 'pcm'}, {'response_format': 'mp3'}):
        with client.stream('POST', '/v1/audio/speech', json={'input': 'Roh', 'stream': True, **extra}) as response:
            assert response.status_code == 200
            assert response.headers['content-type'] == 'audio/pcm'
            body = b''.join(response.iter_bytes())
        assert body and body[:4] != b'OggS'


def test_opus_stream_without_libopus_is_refused_and_not_announced(monkeypatch) -> None:
    monkeypatch.setattr(opus_stream, 'opus_export_available', lambda: False)
    monkeypatch.setattr(opus_stream, 'av_opus_available', lambda: False)
    client = make_client()
    for route in ('/v1/audio/speech', '/api/v1/synthesize/stream'):
        response = client.post(route, json={'input': 'x', 'stream': True, 'response_format': 'opus'})
        assert response.status_code == 400
        assert 'pcm' in response.json()['detail']
    assert client.app.state.store.jobs == {}
    assert client.get('/v1/models').json()['stream_formats'] == ['pcm']
    assert client.get('/v1/capabilities').json()['stream_formats'] == ['pcm']


@needs_libopus
def test_models_and_capabilities_announce_opus_streaming() -> None:
    client = make_client()
    models = client.get('/v1/models').json()
    assert models['stream_formats'] == ['pcm', 'opus']
    assert models['opus_bitrates'] == [64, 96, 128]
    capabilities = client.get('/v1/capabilities').json()
    assert capabilities['stream_formats'] == ['pcm', 'opus']
    assert capabilities['opus_bitrates'] == [64, 96, 128]


@needs_libopus
def test_ndjson_stream_opus_carries_ogg_events_before_done() -> None:
    client = make_client(sentence_chunking=True, short_sentence_merge_max_chars=0, following_sentence_merge_min_chars=0)
    with client.stream(
        'POST', '/api/v1/synthesize/stream', json={'input': TWO_SENTENCES, 'response_format': 'opus', 'opus_bitrate': 96}
    ) as response:
        assert response.status_code == 200
        lines = [json.loads(line) for line in response.iter_lines() if line]
    assert lines[0]['type'] == 'start'
    assert lines[0]['response_format'] == 'opus' and lines[0]['opus_bitrate'] == 96
    assert lines[-1]['type'] == 'done' and lines[-1]['result']['status'] == 'completed'
    assert all('pcm16_b64' not in line for line in lines)
    ogg = b''.join(base64.b64decode(line['ogg_opus_b64']) for line in lines if line['type'] == 'ogg')
    # Every ogg event holds whole pages.
    for line in lines:
        if line['type'] == 'ogg':
            assert len(_pages(base64.b64decode(line['ogg_opus_b64']))) == line['pages']
    pages = _pages(ogg)
    assert pages[0][28:36] == b'OpusHead' and pages[-1][5] & 0x04
    job = client.app.state.store.jobs[lines[0]['job_id']]
    assert job.stream_events.qsize() == 0 and job.pcm_parts == []
    assert abs(len(_decode_to_pcm(ogg, 24000)) - (len(job.final_audio) - 44)) <= 48


@needs_libopus
def test_failed_job_ends_opus_stream_without_end_flag(monkeypatch) -> None:
    client = make_client(sentence_chunking=True, short_sentence_merge_max_chars=0, following_sentence_merge_min_chars=0)
    synthesizer = client.app.state.synthesizer
    original = synthesizer.render_batch

    async def fail_second_sentence(items):
        if any(item.sentence_index >= 1 for item in items):
            raise RuntimeError('engine broke')
        return await original(items)

    monkeypatch.setattr(synthesizer, 'render_batch', fail_second_sentence)
    with client.stream(
        'POST', '/v1/audio/speech', json={'input': TWO_SENTENCES, 'stream': True, 'response_format': 'opus'}
    ) as response:
        body = b''.join(response.iter_bytes())
    pages = OggPageSplitter().push(body)
    assert len(pages) > 2, 'the first sentence still arrives'
    assert not any(page[5] & 0x04 for page in pages), 'a failed job must not look finished'
    with client.stream('POST', '/api/v1/synthesize/stream', json={'input': TWO_SENTENCES, 'response_format': 'opus'}) as response:
        lines = [json.loads(line) for line in response.iter_lines() if line]
    assert lines[-1]['type'] == 'error'
    assert not any(line['type'] == 'done' for line in lines)


@needs_libopus
@pytest.mark.parametrize('rate', [24000, 44100])
def test_encoder_keeps_pitch_and_length(rate: int, encoder_kind: str) -> None:
    """Pitch and length survive (ffmpeg: the tenth-rate input and asetrate; av: the frame cutting and padding)."""

    async def run() -> tuple[bytes, list[bytes]]:
        loop = asyncio.get_running_loop()
        pages: list[bytes] = []
        ended: asyncio.Future = loop.create_future()
        encoder = _encoder_type(encoder_kind)(
            sample_rate=rate, bitrate_kbps=96, loop=loop, on_pages=pages.extend, on_end=ended.set_result
        )
        encoder.start()
        position = 0
        for _ in range(33):  # 33 x 30 ms = 990 ms: pieces that are no whole 20 ms frames
            await encoder.write(_sine(rate, 30, start=position))
            position += rate * 30 // 1000
        await encoder.finish()
        assert await asyncio.wait_for(ended, 10) is True
        return b''.join(pages), pages

    ogg, pages = asyncio.run(run())
    head = pages[0]
    # libopus takes 8/12/16/24/48 kHz; ffmpeg resamples any other rate to 48 kHz, and OpusHead names that rate.
    assert struct.unpack('<I', head[40:44])[0] == (rate if rate in (8000, 12000, 16000, 24000, 48000) else 48000)
    decoded = _decode_to_pcm(ogg, rate)
    assert abs(len(decoded) // 2 - 33 * (rate * 30 // 1000)) <= rate // 1000
    for page in pages:
        assert ogg_crc(page[:22] + b'\0\0\0\0' + page[26:]) == struct.unpack('<I', page[22:26])[0]
    assert pages[-1][5] & 0x04 and not any(page[5] & 0x04 for page in pages[:-1])
    assert abs(_dominant_hz(decoded, rate) - 440) < 10


@needs_libopus
def test_encoder_discard_stops_it(encoder_kind: str) -> None:
    async def run():
        loop = asyncio.get_running_loop()
        encoder = _encoder_type(encoder_kind)(
            sample_rate=24000, loop=loop, on_pages=lambda pages: None, on_end=lambda clean: None
        )
        encoder.start()
        await encoder.write(_sine(24000, 200))
        encoder.discard()
        return encoder

    encoder = asyncio.run(run())
    deadline = time.monotonic() + 5
    while encoder.running and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not encoder.running


@needs_libopus
def test_client_leaving_an_opus_stream_kills_its_encoder(monkeypatch) -> None:
    sessions: list[opus_stream.OpusStreamSession] = []
    original_init = opus_stream.OpusStreamSession.__init__

    def recording_init(self, **kwargs):
        original_init(self, **kwargs)
        sessions.append(self)

    monkeypatch.setattr(opus_stream.OpusStreamSession, '__init__', recording_init)
    client = make_client(sentence_chunking=True, short_sentence_merge_max_chars=0, following_sentence_merge_min_chars=0)
    with client.stream(
        'POST', '/v1/audio/speech', json={'input': TWO_SENTENCES * 3, 'stream': True, 'response_format': 'opus'}
    ) as response:
        first = next(response.iter_bytes())
        assert first[:4] == b'OggS'
    deadline = time.monotonic() + 5
    while sessions[0]._encoder.running and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not sessions[0]._encoder.running


def test_page_splitter_joins_pages_split_across_reads() -> None:
    page = b'OggS' + bytes([0, 4]) + struct.pack('<qIII', 960, 1, 2, 0) + bytes([2, 255, 10]) + b'x' * 265
    splitter = OggPageSplitter()
    assert splitter.push(page[:30]) == []
    assert splitter.push(page[30:] + page[:5]) == [page]
    assert splitter.eos_seen
    assert splitter.pending_bytes == 5
    with pytest.raises(ValueError):
        OggPageSplitter().push(b'NotOgg' + b'\0' * 40)



@needs_libopus
def test_encoder_that_cannot_start_ends_the_stream_and_cancels_the_job(monkeypatch, encoder_kind: str) -> None:
    def broken_start(self):
        raise RuntimeError('no codec')

    monkeypatch.setattr(_encoder_type(encoder_kind), 'start', broken_start)
    client = make_client()
    with client.stream('POST', '/api/v1/synthesize/stream', json={'input': TWO_SENTENCES, 'response_format': 'opus'}) as response:
        assert response.status_code == 200
        lines = [json.loads(line) for line in response.iter_lines() if line]
    assert [line['type'] for line in lines] == ['error']
    with client.stream(
        'POST', '/v1/audio/speech', json={'input': TWO_SENTENCES, 'stream': True, 'response_format': 'opus'}
    ) as response:
        assert b''.join(response.iter_bytes()) == b''
    deadline = time.monotonic() + 5
    jobs = client.app.state.store.jobs.values()
    while any(job.status.value not in {'cancelled', 'completed', 'failed'} for job in jobs) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert len(jobs) == 2
    assert all(job.status.value in {'cancelled', 'completed', 'failed'} for job in jobs)


@needs_libopus
def test_encoder_started_for_a_cancelled_open_is_stopped(monkeypatch, encoder_kind: str) -> None:
    """The client leaves while the encoder still starts (its thread finishes the start-up anyway): that encoder must
    not stay behind (an ffmpeg would wait on its stdin forever)."""
    started: list = []
    encoder_type = _encoder_type(encoder_kind)
    original_start = encoder_type.start

    def slow_start(self) -> None:
        time.sleep(0.3)
        original_start(self)
        started.append(self)

    monkeypatch.setattr(encoder_type, 'start', slow_start)

    async def run() -> None:
        session = opus_stream.OpusStreamSession(sample_rate=24000, bitrate_kbps=64)
        task = asyncio.get_running_loop().create_task(session.open())
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        session.close()
        deadline = time.monotonic() + 5
        while not started and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        while started and started[0].running and time.monotonic() < deadline:
            await asyncio.sleep(0.02)

    try:
        asyncio.run(run())
        assert started, 'the start-up thread ran to its end'
        assert not started[0].running
    finally:
        for encoder in started:
            encoder.discard()


@needs_libopus
@pytest.mark.parametrize('rate', [24000, 44100])
@pytest.mark.parametrize('samples', [0, 7, 21, 100])
def test_tiny_stream_has_one_header_pair_and_one_end_page(rate: int, samples: int, encoder_kind: str) -> None:
    """A job with (almost) no audio: one OpusHead (the only BOS page), one OpusTags, exactly one EOS page at the end."""
    if encoder_kind != 'av':
        pytest.skip('the ffmpeg muxer writes its own pages')

    async def run() -> list[bytes]:
        loop = asyncio.get_running_loop()
        pages: list[bytes] = []
        ended: list[bool] = []
        encoder = AvOpusStreamEncoder(sample_rate=rate, loop=loop, on_pages=pages.extend, on_end=ended.append)
        encoder.start()
        if samples:
            await encoder.write(b'\x10\x00' * samples)
        await encoder.finish()
        assert ended == [True]
        return pages

    pages = asyncio.run(run())
    assert sum(1 for page in pages if page[5] & 0x02) == 1 and pages[0][5] & 0x02
    assert sum(1 for page in pages if page[28:36] == b'OpusHead') == 1
    assert sum(1 for page in pages if page[5] & 0x04) == 1 and pages[-1][5] & 0x04
    assert [struct.unpack('<I', page[18:22])[0] for page in pages] == list(range(len(pages)))
