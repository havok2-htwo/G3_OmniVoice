"""What an ended request sent must not stay in memory because a worker loop still holds it while it waits for the next
one: the 5 minutes of the data retention would then last until somebody speaks again."""
from __future__ import annotations

import asyncio
import collections
import gc
import threading
import time
import weakref
from types import SimpleNamespace

import numpy as np
import pytest

from omnivoice_tts_server.config import Settings
from omnivoice_tts_server.domain.models import JobStatus, SpeechRequest
from omnivoice_tts_server.domain.state import STREAM_EVENTS, InMemoryStore
from omnivoice_tts_server.runtime_v2 import BatchSynthesisItem, MockSynthesizer
from omnivoice_tts_server.services_v2 import EventHub, QueueService
from test_app import make_wav_bytes, wav_data_url
from test_concurrent_stream_queue import FakeConcurrentSynth

TEXT = 'Geheimer Satz für Frau Beispiel.'


class Text(str):
    """A str that can be watched with a weakref."""


def _gone(*refs: weakref.ref, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        gc.collect()
        if all(ref() is None for ref in refs):
            return True
        time.sleep(0.02)
    return False


class FailingSynth(MockSynthesizer):
    async def render_batch(self, items, **kwargs):
        raise RuntimeError(f'cannot speak {items[0].text}')


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('kind', ['serial', 'serial_failing', 'concurrent', 'concurrent_failing'])
def test_the_waiting_queue_worker_holds_nothing_of_the_last_job(tmp_path, monkeypatch, kind, stream) -> None:
    synth = {'serial': MockSynthesizer, 'serial_failing': FailingSynth}.get(kind, FakeConcurrentSynth)()
    if kind == 'concurrent_failing':
        synth.fail_texts = {TEXT}
    items: list[weakref.ref] = []
    build = BatchSynthesisItem.__init__
    monkeypatch.setattr(BatchSynthesisItem, '__init__',
                        lambda self, *args, **kwargs: (build(self, *args, **kwargs), items.append(weakref.ref(self)))[0])
    store = InMemoryStore(max_queue_size=8)
    queue = QueueService(store, synth, EventHub(store), Settings(data_dir=tmp_path, batch_wait_ms=0, sentence_chunking=True))

    async def speak() -> list[weakref.ref]:
        job = await queue.submit(SpeechRequest(input=f'{TEXT} {TEXT} {TEXT}', stream=stream, ref_audio=wav_data_url(make_wav_bytes()),
                                               ref_text=TEXT), stream_consumer=STREAM_EVENTS if stream else None)
        await asyncio.wait_for(queue.wait_for_completion(job.job_id), 10)
        assert job.status == (JobStatus.failed if 'failing' in kind else JobStatus.completed)
        return [weakref.ref(job), weakref.ref(job.request)]

    async def run() -> None:
        await queue.start_worker()
        refs = await speak()
        await asyncio.sleep(0.1)  # the worker is back at its wait
        async with store.job_condition:
            store.drop_ended_jobs(0)
        assert items and await asyncio.to_thread(_gone, *refs, *items)
        assert not store.worker_task.done()
        await speak()  # and it still works
        await queue.stop_worker()

    asyncio.run(run())


def _wait_for(predicate) -> None:
    deadline = time.monotonic() + 5
    while not predicate():
        assert time.monotonic() < deadline, 'timed out'
        time.sleep(0.01)


def _task_result_is_gone(engine) -> bool:
    """A voice is encoded on the GPU thread by a function that holds the recording and its transcript."""
    text = Text(TEXT)
    ref = weakref.ref(text)
    assert engine._run_on_gpu_thread(lambda text=text: len(text)) == len(TEXT)
    del text
    return _gone(ref)


def test_the_waiting_audio8_engine_holds_nothing_of_the_last_row(monkeypatch) -> None:
    pytest.importorskip('torch')
    from omnivoice_tts_server.audio8 import engine as module
    from test_audio8_engine import _drain, _engine

    monkeypatch.setattr(module.logger, 'disabled', True)  # pytest keeps log records with their traceback
    engine = _engine()
    try:
        def speak(fail: bool) -> weakref.ref:
            stream = engine.submit('n6 x', prompt=None, seed=1)
            ref = weakref.ref(stream._row)
            if fail:
                engine.lm.fail_at = engine.lm.samples + 1
                with pytest.raises(RuntimeError, match='step exploded'):
                    _drain(stream)
            else:
                _drain(stream)
            return ref

        assert _gone(speak(fail=False))
        assert _gone(speak(fail=True)), 'after an error'
        assert _task_result_is_gone(engine)
    finally:
        engine.close()


def test_the_waiting_audio8_cpu_engine_holds_nothing_of_the_last_row() -> None:
    from test_audio8_onnx import FakeEngine

    engine = FakeEngine()
    engine.load()
    try:
        def speak() -> weakref.ref:
            stream = engine.submit('Hallo.', prompt=None, seed=1)
            ref = weakref.ref(stream._row)
            assert sum(chunk.size for chunk in stream)
            return ref

        assert _gone(speak())
    finally:
        engine.close()


def test_the_waiting_ming_engine_holds_nothing_of_the_last_row(monkeypatch) -> None:
    torch = pytest.importorskip('torch')
    from omnivoice_tts_server.ming import engine as module
    from omnivoice_tts_server.ming.engine import MingEngine, MingStream

    monkeypatch.setattr(module.logger, 'disabled', True)  # pytest keeps log records with their traceback
    engine = MingEngine.__new__(MingEngine)
    engine.device, engine.dtype = torch.device('cpu'), torch.bfloat16
    engine._allocate = engine._prepare = engine._deliver = lambda: None
    engine._cv = threading.Condition()
    engine._pending, engine._tasks, engine._rows = collections.deque(), collections.deque(), {}
    engine._free_slots, engine._vae_job, engine._stop, engine._ahead_bk = [0], None, False, None

    def iteration(rows) -> None:
        raise RuntimeError('step exploded')

    engine._iteration = iteration
    ready = {'event': threading.Event()}
    engine._thread = threading.Thread(target=engine._loop, args=(ready,), daemon=True)
    engine._thread.start()
    assert ready['event'].wait(5)
    try:
        def speak() -> weakref.ref:
            stream = MingStream('r', SimpleNamespace(output_sample_rate=24_000, _cancel=lambda s: None))
            row = _Row(stream)
            with engine._cv:
                engine._pending.append(row)
                engine._cv.notify_all()
            with pytest.raises(RuntimeError, match='step exploded'):
                stream.next_chunk(timeout=5)
            return weakref.ref(row)

        assert _gone(speak()), 'after an error'
        assert _task_result_is_gone(engine)
    finally:
        with engine._cv:
            engine._stop = True
            engine._cv.notify_all()
        engine._thread.join(5)


class _Row(SimpleNamespace):
    def __init__(self, stream) -> None:
        super().__init__(stream=stream, slot=-1, cancelled=False, total_steps=0)
