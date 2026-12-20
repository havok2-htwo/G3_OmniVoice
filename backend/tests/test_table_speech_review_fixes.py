"""Regression tests for the review of table_speech (Genesis3 main cf935b642).

The expected values of the header and sentence cases were taken from the Genesis3 modules themselves
(SpeculativeMessageParser with tableSpeech, SentenceChunker minWords 1, checkTtsCandidateSentenceIntegrity
mode 'verbalize'), run through tsx.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from omnivoice_tts_server.domain.models import SpeechRequest
from omnivoice_tts_server.services_v2 import QueueSaturatedError
from omnivoice_tts_server.text_optimizer import table_narration
from omnivoice_tts_server.text_optimizer.sentence_chunker import SentenceChunker, split_chunker_sentences
from omnivoice_tts_server.text_optimizer.service import optimize_request_text, optimize_request_text_async
from omnivoice_tts_server.text_optimizer.table_narration import NarrationResult
from omnivoice_tts_server.text_optimizer.table_speech import (
    MAX_NARRATED_TABLES_PER_REQUEST,
    check_verbalize_sentence_integrity,
    plan_narrations,
    segment_table_blocks,
)

from test_text_optimization_api import make_queue, submit


def kinds(text: str) -> list[str]:
    return [segment.kind for segment in segment_table_blocks(text)]


# --- the header of a table without edge pipes (Bug 828): Genesis3's chunker decides ---------------------


@pytest.mark.parametrize(
    'text,is_table',
    [
        ('Dr. Meier | Wert\n--- | ---\nA | 1', True),
        ('1. Name | Punkte\n--- | ---\nAnna | 12', True),
        ('Version 2. Menge | Datum\n--- | ---\n12 | heute', True),
        ('Preis in euro. menge | Datum\n--- | ---\n12 | heute', True),
        ('Frage? menge | Datum\n--- | ---\n12 | heute', True),
        ('Warte… Menge | Datum\n--- | ---\n12 | heute', True),
        ('Siehe Abs. Menge | Datum\n--- | ---\n12 | heute', True),
        ('z.B. Name | Wert\n--- | ---\nA | 1', True),
        ('Hallo. | Menge | Datum\n--- | --- | ---\n1 | 2 | 3', True),
        ('Ende."Menge | Datum\n--- | ---\n12 | heute', False),
        ('Ende.(Menge | Datum\n--- | ---\n12 | heute', False),
        ('Preis in Euro. Menge | Datum\n--- | ---\n12 | heute', False),
        # Prose lines before the header: a sentence end there never takes part of the header.
        ('Das war gut.\nEnde."\n  "Menge | Datum\n--- | ---\n12 | heute', True),
        ('Wert 3.\nMenge | Datum\n--- | ---\n12 | heute', True),
        ('Ja!\nOk? ja Menge | Datum\n--- | ---\n12 | heute', True),
        ('Text ohne Ende\nJ. R. Name | Wert\n---|---\nA | 1', True),
    ],
)
def test_the_header_is_taken_back_as_genesis3_chunker_allows(text: str, is_table: bool) -> None:
    assert ('table' in kinds(text)) is is_table


def test_a_header_with_an_abbreviation_is_announced() -> None:
    outcome = optimize_request_text('Dr. Meier | Wert\n--- | ---\nA | 1', 'de', table_speech='announce')
    assert [block['reason'] for block in outcome.blocks] == ['announce_mode']
    assert 'Tabelle' in outcome.text


def test_u2029_separates_table_lines_like_a_line_break() -> None:
    for text in ('| a | b |\u2029|---|---|\u2029| 1 | 2 |', 'Name | Punkte\u2029--- | ---\u2029Anna | 12'):
        outcome = optimize_request_text(text, 'de', table_speech='announce')
        assert [block['kind'] for block in outcome.blocks] == ['table'], text


# --- the ported SentenceChunker and the duplicate guard -------------------------------------------------


def test_the_chunker_splits_as_genesis3() -> None:
    assert split_chunker_sentences(
        'Anna works at Acme Inc. and scores well. Anna works at Acme Inc. and scores well.'
    ) == ['Anna works at Acme Inc. and scores well.', 'Anna works at Acme Inc. and scores well.']
    assert split_chunker_sentences('Anna hat zwölf Punkte erzielt heute\nAnna hat zwölf Punkte erzielt heute') == [
        'Anna hat zwölf Punkte erzielt heute\nAnna hat zwölf Punkte erzielt heute'
    ]
    assert split_chunker_sentences('Dr. Meier kam am Mo. 3 Mal. Dann ging er.') == ['Dr. Meier kam am Mo. 3 Mal.', 'Dann ging er.']
    assert split_chunker_sentences('Das ist z. B. gut. Version 2. kam. Warte... Na gut! Und? nein.') == [
        'Das ist z. B. gut.', 'Version 2. kam.', 'Warte... Na gut!', 'Und? nein.'
    ]
    assert split_chunker_sentences('Siehe Index.Html und ![Logo](x)! Fertig.') == ['Siehe Index.Html und ![Logo](x)!', 'Fertig.']


def test_the_chunker_retracts_only_a_whole_line() -> None:
    chunker = SentenceChunker(min_words=1)
    chunker.push_with_line_ends('Intro.\n  Name | Wert\n')
    # The indentation stays, as in TS (the pushed line is compared without it).
    assert chunker.try_retract_line('  Name | Wert') and chunker.peek_buffer() == '  '
    chunker = SentenceChunker(min_words=1)
    chunker.push_with_line_ends('Preis in Euro. Menge | Datum\n')
    assert not chunker.try_retract_line('Preis in Euro. Menge | Datum')


def test_the_duplicate_guard_splits_with_the_chunker() -> None:
    source = 'Table columns: Name, Punkte\nRow 1: Name = Anna; Punkte = 12'
    # Genesis3 rejects this; a splitter that cut at "Inc. and" let it through.
    assert check_verbalize_sentence_integrity(
        source, 'Anna works at Acme Inc. and scores well. Anna works at Acme Inc. and scores well.'
    ) == 'duplicated_sentence'
    # Genesis3 speaks this: the chunker does not end a sentence at a line break.
    assert check_verbalize_sentence_integrity(
        source, 'Anna hat zwölf Punkte erzielt heute\nAnna hat zwölf Punkte erzielt heute'
    ) is None


# --- narrate: load bounds, base URL, unbound language ------------------------------------------------------

TABLE = '| Name | Punkte |\n|---|---|\n| Anna | 7 |\n| Ben | 9 |'


def test_a_request_narrates_at_most_four_tables(monkeypatch) -> None:
    calls: list[str] = []

    async def fake(verbalize_input: str, settings, **_session) -> NarrationResult:
        calls.append(verbalize_input)
        return NarrationResult('Anna hat 7 Punkte, Ben hat 9 Punkte.')

    monkeypatch.setattr(table_narration, 'request_narration', fake)
    text = '\n\n'.join([TABLE] * 6)
    plan = plan_narrations(text)
    assert len(plan.requests) == MAX_NARRATED_TABLES_PER_REQUEST == 4 and plan.over_limit == [4, 5]
    outcome = asyncio.run(optimize_request_text_async(text, 'de', table_speech='narrate', settings=None))
    assert len(calls) == 4
    assert [(block['action'], block['reason']) for block in outcome.blocks] == [('narrate', None)] * 4 + [
        ('announce', 'narration_limit')
    ] * 2


class _CountingClient:
    instances = 0
    gets: list[str] = []
    posts: list[str] = []
    in_flight = 0
    max_in_flight = 0

    def __init__(self, *args, **kwargs) -> None:
        type(self).instances += 1
        assert kwargs.get('trust_env') is False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, url: str, timeout=None):
        type(self).gets.append(url)
        await asyncio.sleep(0.01)
        return _Response({'data': [{'id': 'first-model'}]})

    async def post(self, url: str, json: dict):
        cls = type(self)
        cls.posts.append(url)
        cls.in_flight += 1
        cls.max_in_flight = max(cls.max_in_flight, cls.in_flight)
        try:
            await asyncio.sleep(0.05)
        finally:
            cls.in_flight -= 1
        return _Response({'choices': [{'message': {'content': 'Anna hat 7 Punkte, Ben hat 9 Punkte.'}, 'finish_reason': 'stop'}]})


class _Response:
    def __init__(self, payload) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self):
        return self.payload


@pytest.fixture
def counting_client(monkeypatch):
    _CountingClient.instances = 0
    _CountingClient.gets = []
    _CountingClient.posts = []
    _CountingClient.in_flight = 0
    _CountingClient.max_in_flight = 0
    monkeypatch.setattr(table_narration.httpx, 'AsyncClient', _CountingClient)
    return _CountingClient


def test_the_tables_of_a_request_share_one_client_and_one_model_lookup(counting_client) -> None:
    settings = SimpleNamespace(vllm_base_url='127.0.0.1:8000/v1', vllm_model='', runtime_backend='omnivoice')
    results = asyncio.run(table_narration.narrate_tables({0: 'Anna 7 9', 1: 'Anna 7 9', 2: 'Anna 7 9'}, settings))
    assert all(result.error is None for result in results.values())
    assert counting_client.instances == 1
    # A base URL without scheme is read as the admin vLLM page reads it.
    assert counting_client.gets == ['http://127.0.0.1:8000/v1/models']
    assert counting_client.posts == ['http://127.0.0.1:8000/v1/chat/completions'] * 3


def test_narration_calls_in_flight_are_bounded_across_requests(counting_client) -> None:
    settings = SimpleNamespace(vllm_base_url='http://llm:8000', vllm_model='m', runtime_backend='omnivoice')

    async def two_requests():
        requests = {index: 'Anna 7 9' for index in range(4)}
        return await asyncio.gather(
            table_narration.narrate_tables(requests, settings), table_narration.narrate_tables(requests, settings)
        )

    first, second = asyncio.run(two_requests())
    assert all(result.error is None for result in [*first.values(), *second.values()])
    assert len(counting_client.posts) == 8
    assert counting_client.max_in_flight == table_narration.MAX_CONCURRENT_NARRATIONS == 4


def test_the_base_url_is_normalized_like_the_admin_vllm_page() -> None:
    normalize = table_narration._normalize_base_url
    assert normalize('127.0.0.1:8000/v1/') == 'http://127.0.0.1:8000'
    assert normalize('https://llm.example/v1/chat/completions') == 'https://llm.example'
    assert normalize('mock') == 'mock' and normalize('MOCK/v1') == 'MOCK'
    for value in ('mock', 'MOCK/v1', ''):
        settings = SimpleNamespace(vllm_base_url=value, vllm_model='m', runtime_backend='omnivoice')
        assert not table_narration.narration_available(settings)


@pytest.mark.parametrize('language', ['fr', 'Auto'])
def test_a_narration_in_an_unbound_language_gets_no_english_number_words(language: str) -> None:
    text = "Voici les points :\n| Nom | Points |\n|---|---|\n| Anna | 7 |\n| Ben | 12 |\nC'est tout."
    outcome = optimize_request_text(
        text, language, table_speech='narrate', narrations={0: NarrationResult('Anna a 7 points et Ben a 12 points.')}
    )
    assert outcome.language is None
    assert outcome.text == "Voici les points :\nAnna a 7 points et Ben a 12 points.\nC'est tout."
    assert outcome.blocks[0]['action'] == 'narrate'
    # The announcement stays English, as Genesis3's announcement language for any other language.
    announced = optimize_request_text(text, language, table_speech='announce')
    assert announced.text == (
        "Voici les points :\nA table with two rows and the columns Nom and Points follows. The details are in the chat.\n"
        "C'est tout."
    )


def test_a_full_queue_rejects_narrate_before_the_model_call(tmp_path, monkeypatch) -> None:
    calls: list[str] = []

    async def fake(verbalize_input: str, settings, **_session) -> NarrationResult:
        calls.append(verbalize_input)
        return NarrationResult('Anna hat 7 Punkte, Ben hat 9 Punkte.')

    monkeypatch.setattr(table_narration, 'request_narration', fake)
    queue, store = make_queue(tmp_path)
    store.max_queue_size = 0
    with pytest.raises(QueueSaturatedError):
        submit(queue, SpeechRequest(input=TABLE, language='de', text_optimization=True, table_speech='narrate'))
    assert calls == []
