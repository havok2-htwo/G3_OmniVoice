"""The language model of the narration, WER and finetune calls: the loaded one, unless a loaded one is picked."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import pytest

from omnivoice_tts_server.config import Settings
from omnivoice_tts_server.finetune.service import FinetuneService
from omnivoice_tts_server import llm_model
from omnivoice_tts_server.llm_model import current_model, listed_models, picked_model
from omnivoice_tts_server.text_optimizer import table_narration


@pytest.fixture(autouse=True)
def _no_earlier_list(monkeypatch) -> None:
    monkeypatch.setattr(llm_model, '_LAST_LISTED', {})


def _client(*names: str, status: int = 200):
    """An LLM server that lists `names`; `asked` collects the paths it was asked for."""
    asked: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path)
        return httpx.Response(status, json={'object': 'list', 'data': [{'id': name} for name in names]})

    return httpx.AsyncClient(transport=httpx.MockTransport(answer)), asked


def _model(picked, *names: str, status: int = 200) -> str:
    client, asked = _client(*names, status=status)
    model = asyncio.run(current_model(client, 'http://llm:8000', picked))
    assert asked == ['/v1/models']
    return model


def test_the_default_is_the_automatic_choice(monkeypatch) -> None:
    monkeypatch.delenv('OMNIVOICE_TTS_VLLM_MODEL', raising=False)
    assert Settings(_env_file=None).vllm_model == ''


@pytest.mark.parametrize('value', ['', None, '  ', 'auto', 'AUTO', ' Auto '])
def test_empty_and_auto_mean_the_loaded_model(value) -> None:
    assert picked_model(value) == ''
    assert _model(value, 'loaded-now', 'second') == 'loaded-now'


def test_a_picked_model_counts_while_it_is_loaded() -> None:
    assert _model('second', 'loaded-now', 'second') == 'second'


def test_a_picked_model_that_is_gone_gives_way_to_the_loaded_one(caplog) -> None:
    with caplog.at_level('WARNING', logger='omnivoice_tts_server.llm_model'):
        assert _model('old-model', 'loaded-now') == 'loaded-now'
    assert 'old-model' in caplog.text and 'loaded-now' in caplog.text


def test_without_a_model_list_only_a_picked_name_can_be_sent() -> None:
    assert _model('picked', status=404) == 'picked'
    assert _model('picked') == 'picked'
    with pytest.raises(httpx.HTTPStatusError):
        _model('', status=404)
    with pytest.raises(RuntimeError):
        _model('')


def test_a_server_that_gives_no_list_in_time_is_called_with_the_last_known_model() -> None:
    assert _model('', 'loaded-now') == 'loaded-now'
    assert _model('', status=503) == 'loaded-now'
    assert _model('old-model', status=503) == 'loaded-now'
    client, _ = _client(status=503)
    with pytest.raises(httpx.HTTPStatusError):  # another server has no earlier list
        asyncio.run(current_model(client, 'http://other:8000', ''))


def test_the_first_audio_waits_only_briefly_for_the_model_list() -> None:
    limits = []

    def answer(request: httpx.Request) -> httpx.Response:
        limits.append(request.extensions['timeout']['read'])
        raise httpx.ReadTimeout('slow', request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    settings = SimpleNamespace(vllm_model='picked')
    assert asyncio.run(table_narration._resolve_model(client, 'http://llm:8000', settings)) == 'picked'
    assert limits == [table_narration.MODELS_TIMEOUT_SECONDS] and limits[0] <= 2


def test_the_model_list_is_read_in_order_and_without_repeats() -> None:
    assert listed_models({'data': [{'id': 'a'}, {'model': 'b'}, {'id': ' a '}, {'id': ''}, 'x', {}]}) == ['a', 'b']
    assert listed_models({'data': None}) == [] and listed_models([]) == []


def test_a_model_change_at_the_llm_server_is_followed_without_a_restart() -> None:
    settings = SimpleNamespace(vllm_model='')
    seen = []
    for loaded in ('model-before', 'model-after'):
        client, _ = _client(loaded)
        seen.append(asyncio.run(table_narration._resolve_model(client, 'http://llm:8000', settings)))
    assert seen == ['model-before', 'model-after']


@pytest.mark.parametrize(
    ('override', 'setting', 'picked'), [(None, 'saved', 'saved'), ('', 'saved', 'saved'), ('mine', 'saved', 'mine'), ('auto', 'saved', 'auto')]
)
def test_the_finetune_request_goes_before_the_setting(override, setting, picked) -> None:
    asked = []

    async def resolve(base_url, name):
        asked.append((base_url, name))
        return 'model'

    service = FinetuneService.__new__(FinetuneService)
    service.settings = SimpleNamespace(vllm_model=setting)
    service.wer_service = SimpleNamespace(_resolve_vllm_model=resolve)
    assert asyncio.run(service._resolve_vllm_model('http://llm:8000', override)) == 'model'
    assert asked == [('http://llm:8000', picked)]
