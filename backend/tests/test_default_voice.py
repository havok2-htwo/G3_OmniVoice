from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pytest

from omnivoice_tts_server.config import Settings
from omnivoice_tts_server.domain.models import SpeechRequest, TaskType
from omnivoice_tts_server.domain.state import InMemoryStore, VoiceProfileRecord
from omnivoice_tts_server.services_v2 import EventHub, QueueService


def make_queue(tmp_path, *profiles: VoiceProfileRecord) -> tuple[QueueService, InMemoryStore]:
    settings = Settings(data_dir=tmp_path, sentence_chunking=False)
    store = InMemoryStore(max_queue_size=settings.max_queue_size)
    for profile in profiles:
        store.voice_profiles[profile.voice_id] = profile
    return QueueService(store, object(), EventHub(store), settings), store


def sonja_profile(ref_text: str = 'Hallo, ich bin Sonja.') -> VoiceProfileRecord:
    return VoiceProfileRecord(
        voice_id='voice_sonja',
        name='SonjaV2',
        source='upload',
        created_at=datetime(2026, 10, 1, tzinfo=timezone.utc),
        audio_bytes=b'RIFF',
        ref_text=ref_text,
        consent=True,
    )


def test_defaults_are_base_with_sonja_v2(tmp_path) -> None:
    settings = Settings(data_dir=tmp_path)
    assert settings.active_model == 'k2-fsa/OmniVoice-Base'
    assert settings.default_voice == 'SonjaV2'
    assert settings.num_step == 25
    assert settings.torch_dtype == 'bfloat16'
    assert (settings.max_parallel_requests, settings.max_batch_size) == (8, 8)
    assert settings.vram_budget_mb == 7000


def test_base_request_without_voice_uses_default_voice_profile(tmp_path) -> None:
    queue, _ = make_queue(tmp_path, sonja_profile())
    job = asyncio.run(queue.submit(SpeechRequest(input='Guten Tag.')))
    assert job.request.voice == 'voice_sonja'


def test_explicit_voice_is_not_replaced_by_default(tmp_path) -> None:
    other = VoiceProfileRecord(
        voice_id='voice_other',
        name='Other',
        source='upload',
        created_at=datetime(2026, 10, 1, tzinfo=timezone.utc),
        audio_bytes=b'RIFF',
        ref_text='Andere Stimme.',
        consent=True,
    )
    queue, _ = make_queue(tmp_path, sonja_profile(), other)
    job = asyncio.run(queue.submit(SpeechRequest(input='Guten Tag.', voice='Other')))
    assert job.request.voice == 'Other'


def test_base_request_without_voice_fails_when_default_profile_missing(tmp_path) -> None:
    queue, _ = make_queue(tmp_path)
    with pytest.raises(RuntimeError, match='Base voice cloning requires'):
        asyncio.run(queue.submit(SpeechRequest(input='Guten Tag.')))


def test_built_in_voice_under_base_renders_as_auto_voice(tmp_path) -> None:
    queue, store = make_queue(tmp_path, sonja_profile())
    store.active_model = 'k2-fsa/OmniVoice-Base'
    job = asyncio.run(queue.submit(SpeechRequest(input='Guten Tag.', voice='Auto Voice')))
    assert job.request.voice == 'Auto Voice'
    assert job.request.task_type == TaskType.custom_voice
    assert job.request.model is None
    assert store.active_model == 'k2-fsa/OmniVoice-Base'


def test_built_in_voice_with_explicit_base_model_renders_as_auto_voice(tmp_path) -> None:
    # 18.12.2026: only Base is offered outside, so Base + "Auto Voice" must work (it was refused while AutoVoice
    # was its own listed model). The model stays as sent; the task is AutoVoice.
    queue, _ = make_queue(tmp_path, sonja_profile())
    for task_type in (None, TaskType.base):
        job = asyncio.run(queue.submit(SpeechRequest(input='Guten Tag.', voice='Auto Voice',
                                                     model='k2-fsa/OmniVoice-Base', task_type=task_type)))
        assert job.request.task_type == TaskType.custom_voice
        assert job.request.model == 'k2-fsa/OmniVoice-Base'


def test_saved_voice_with_base_still_clones(tmp_path) -> None:
    queue, _ = make_queue(tmp_path, sonja_profile())
    job = asyncio.run(queue.submit(SpeechRequest(input='Guten Tag.', voice=sonja_profile().voice_id,
                                                 model='k2-fsa/OmniVoice-Base', task_type=TaskType.base)))
    assert job.request.task_type == TaskType.base


def test_unknown_voice_with_base_is_still_rejected(tmp_path) -> None:
    queue, _ = make_queue(tmp_path, sonja_profile())
    with pytest.raises(RuntimeError, match='Base voice cloning requires'):
        asyncio.run(queue.submit(SpeechRequest(input='Guten Tag.', voice='Niemand', model='k2-fsa/OmniVoice-Base',
                                               task_type=TaskType.base)))


def test_default_voice_matches_profile_name_ignoring_case(tmp_path) -> None:
    lowercase = sonja_profile()
    lowercase.voice_id = 'voice_own'
    lowercase.name = 'sonjav2'
    queue, _ = make_queue(tmp_path, lowercase)
    job = asyncio.run(queue.submit(SpeechRequest(input='Guten Tag.')))
    assert job.request.voice == 'voice_own'


def test_voice_seed_applies_when_the_request_sends_none(tmp_path) -> None:
    profile = sonja_profile()
    profile.seed = 4711
    queue, _ = make_queue(tmp_path, profile)
    job = asyncio.run(queue.submit(SpeechRequest(input='Guten Tag.')))
    assert job.request.seed == 4711


def test_explicit_request_seed_wins_over_the_voice_seed(tmp_path) -> None:
    profile = sonja_profile()
    profile.seed = 4711
    queue, _ = make_queue(tmp_path, profile)
    job = asyncio.run(queue.submit(SpeechRequest(input='Guten Tag.', seed=12)))
    assert job.request.seed == 12


def test_voice_without_seed_leaves_the_request_random(tmp_path) -> None:
    queue, _ = make_queue(tmp_path, sonja_profile())
    job = asyncio.run(queue.submit(SpeechRequest(input='Guten Tag.')))
    assert job.request.seed is None
