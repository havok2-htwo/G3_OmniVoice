"""Server-decided loaded models: only settings.loaded_models is loaded and offered, each entry with its own settings;
a request never loads anything else, and an admin change reloads only the entries it touches."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from omnivoice_tts_server.config import Settings, load_runtime_settings, save_runtime_settings
from omnivoice_tts_server.domain.models import SpeechRequest, TaskType
from omnivoice_tts_server.domain.state import InMemoryStore
from omnivoice_tts_server.engines import fix_active_model, fix_loaded_models
from omnivoice_tts_server.model_routing import ModelNotLoadedError, loaded_model_ids, served_entry
from omnivoice_tts_server.runtime_v2 import (
    OMNIVOICE_AUTO_ALIAS,
    OMNIVOICE_BASE_ALIAS,
    OMNIVOICE_DESIGN_ALIAS,
    BatchSynthesisItem,
    OmniVoiceSynthesizer,
)

from test_app import make_client
from test_model_selection import RecordingSynthesizer, _record
from test_runtime_v2 import FakeOmniVoice, install_fake_omnivoice, make_settings

ALL_ALIASES = [OMNIVOICE_AUTO_ALIAS, OMNIVOICE_DESIGN_ALIAS, OMNIVOICE_BASE_ALIAS]
FT_A = 'local/FT-A'
FT_B = 'local/FT-B'

# data/runtime_settings.json of the live server (Optimus, 17.12.2026), read before this change: no model keys at all.
LIVE_FILE = {
    'attention_implementation': 'sdpa',
    'audio_chunk_duration': 30.1,
    'audio_chunk_threshold': 30.0,
    'batch_wait_ms': 30,
    'compile_cudagraphs': False,
    'compile_model': True,
    'cuda_memory_trim_after_batch': True,
    'cudagraph_skip_dynamic_graphs': True,
    'enable_flashinfer': False,
    'max_batch_size': 4,
    'max_input_chars': 25000,
    'max_parallel_requests': 4,
    'num_step': 25,
    'packed_cfg': True,
    'sdpa_prefer_cudnn': True,
    'stream_first_preempt': True,
    'torch_dtype': 'bfloat16',
    'vram_budget_mb': 5000,
    'warmup_on_startup': True,
}


def _local_dirs(settings: Settings, *ids: str) -> None:
    for model_id in ids:
        folder = settings.models_root_dir / model_id[len('local/'):]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'config.json').write_text('{}', encoding='utf-8')


def _synth(tmp_path: Path, monkeypatch, loaded: list, **overrides) -> OmniVoiceSynthesizer:
    install_fake_omnivoice(monkeypatch)
    settings = make_settings(
        tmp_path,
        active_model=overrides.pop('active_model', OMNIVOICE_BASE_ALIAS),
        supported_models=[*ALL_ALIASES, FT_A, FT_B],
        loaded_models=loaded,
        **overrides,
    )
    # A hidden data dir an OmniVoice-Base load resolves to without a download.
    (settings.models_root_dir / 'OmniVoice').mkdir(parents=True, exist_ok=True)
    _local_dirs(settings, FT_A, FT_B)
    fix_loaded_models(settings)
    return OmniVoiceSynthesizer(settings=settings, store=InMemoryStore(max_queue_size=8))


def _sources() -> list[str]:
    return [Path(call['model_source']).name for call in FakeOmniVoice.load_calls]


# --- migration ------------------------------------------------------------------------------------------------------


def test_old_live_settings_file_serves_exactly_the_old_default(tmp_path) -> None:
    data_dir = tmp_path / 'data'
    data_dir.mkdir()
    (data_dir / 'runtime_settings.json').write_text(json.dumps(LIVE_FILE), encoding='utf-8')
    settings = Settings(runtime_backend='omnivoice', data_dir=data_dir, models_root_dir=tmp_path / 'models')
    load_runtime_settings(settings, environ={})
    fix_active_model(settings)
    fix_loaded_models(settings)

    assert settings.active_model == OMNIVOICE_BASE_ALIAS
    assert settings.loaded_models == [{'id': OMNIVOICE_BASE_ALIAS}], 'no overrides: every global value applies as before'
    assert settings.torch_dtype == 'bfloat16' and settings.compile_model is True
    assert loaded_model_ids(settings) == [OMNIVOICE_BASE_ALIAS]


def test_old_file_with_a_promoted_default_keeps_it(tmp_path) -> None:
    data_dir = tmp_path / 'data'
    data_dir.mkdir()
    (data_dir / 'runtime_settings.json').write_text(json.dumps({**LIVE_FILE, 'active_model': FT_A}), encoding='utf-8')
    settings = Settings(
        runtime_backend='omnivoice', data_dir=data_dir, models_root_dir=tmp_path / 'models',
        supported_models=[*ALL_ALIASES, FT_A],
    )
    load_runtime_settings(settings, environ={})
    fix_active_model(settings)
    fix_loaded_models(settings)
    assert settings.loaded_models == [{'id': FT_A}]


def test_saved_loaded_models_round_trip_and_garbage_never_stops_the_start(tmp_path) -> None:
    settings = Settings(runtime_backend='omnivoice', data_dir=tmp_path, models_root_dir=tmp_path / 'models',
                        supported_models=[*ALL_ALIASES, FT_A])
    settings.loaded_models = [{'id': OMNIVOICE_BASE_ALIAS}, {'id': FT_A, 'device': 'cuda:1', 'dtype': 'float16'}]
    save_runtime_settings(settings)
    fresh = Settings(runtime_backend='omnivoice', data_dir=tmp_path, models_root_dir=tmp_path / 'models',
                     supported_models=[*ALL_ALIASES, FT_A])
    load_runtime_settings(fresh, environ={})
    fix_loaded_models(fresh)
    assert fresh.loaded_models == [
        {'id': OMNIVOICE_BASE_ALIAS},
        {'id': FT_A, 'preferred_device': 'cuda:1', 'torch_dtype': 'float16'},
    ]

    # Unknown ids, a second entry of the same checkpoint, junk keys and values: dropped, the start goes on.
    (tmp_path / 'runtime_settings.json').write_text(json.dumps({'loaded_models': [
        'nope/unknown', {'id': OMNIVOICE_AUTO_ALIAS, 'num_step': 'many', 'colour': 'red'}, OMNIVOICE_BASE_ALIAS, 7,
    ]}), encoding='utf-8')
    broken = Settings(runtime_backend='omnivoice', data_dir=tmp_path, models_root_dir=tmp_path / 'models',
                      supported_models=[*ALL_ALIASES, FT_A], active_model=OMNIVOICE_BASE_ALIAS)
    load_runtime_settings(broken, environ={})
    fix_loaded_models(broken)
    assert broken.loaded_models == [{'id': OMNIVOICE_AUTO_ALIAS}]
    assert broken.active_model == OMNIVOICE_AUTO_ALIAS


# --- routing and the lowest load function ---------------------------------------------------------------------------


def test_routing_serves_loaded_ids_aliases_and_generic_names_only(tmp_path) -> None:
    settings = make_settings(tmp_path, supported_models=[*ALL_ALIASES, FT_A, FT_B],
                             loaded_models=[{'id': OMNIVOICE_BASE_ALIAS}, {'id': FT_A}], active_model=OMNIVOICE_BASE_ALIAS)
    fix_loaded_models(settings)
    assert served_entry(settings, None) == OMNIVOICE_BASE_ALIAS
    assert served_entry(settings, 'TTS-1') == OMNIVOICE_BASE_ALIAS
    assert served_entry(settings, 'k2-fsa/omnivoice-base') == OMNIVOICE_BASE_ALIAS
    assert served_entry(settings, OMNIVOICE_DESIGN_ALIAS) == OMNIVOICE_BASE_ALIAS, 'a task variant of the loaded checkpoint'
    assert served_entry(settings, FT_A.upper()) == FT_A
    assert served_entry(settings, FT_B) is None, 'a catalog model that is not loaded'
    assert served_entry(settings, 'local/../etc') is None


def test_the_synthesizer_refuses_to_load_a_model_that_is_not_configured(tmp_path, monkeypatch) -> None:
    synthesizer = _synth(tmp_path, monkeypatch, [{'id': OMNIVOICE_BASE_ALIAS}])
    with pytest.raises(ModelNotLoadedError) as caught:
        asyncio.run(synthesizer.ensure_model(FT_B))
    assert caught.value.loaded == [OMNIVOICE_BASE_ALIAS]
    assert FakeOmniVoice.load_calls == []


def test_two_models_are_resident_and_each_request_runs_on_its_own(tmp_path, monkeypatch) -> None:
    synthesizer = _synth(tmp_path, monkeypatch, [{'id': OMNIVOICE_BASE_ALIAS}, {'id': FT_A}])
    asyncio.run(synthesizer.apply_loaded_models())
    assert _sources() == ['OmniVoice', 'FT-A'], 'default first'
    assert synthesizer.model_resident(OMNIVOICE_BASE_ALIAS) and synthesizer.model_resident(FT_A)

    base_model = synthesizer._slots['k2-fsa/OmniVoice'].model
    ft_model = synthesizer._slots[FT_A].model
    for model_id, expected in ((FT_A, ft_model), (OMNIVOICE_AUTO_ALIAS, base_model)):
        item = BatchSynthesisItem(
            job_id='j', sentence_index=0, text='Hallo.',
            request=SpeechRequest(input='Hallo.', model=model_id, task_type=TaskType.custom_voice, voice='Auto Voice'),
        )
        asyncio.run(synthesizer.ensure_model(model_id))
        before = len(expected.calls)
        asyncio.run(synthesizer.render_batch([item]))
        assert len(expected.calls) == before + 1
    assert len(FakeOmniVoice.load_calls) == 2, 'no load for a request of a resident model'


def test_per_model_overrides_reach_the_load_call(tmp_path, monkeypatch) -> None:
    import torch

    synthesizer = _synth(
        tmp_path, monkeypatch,
        [{'id': OMNIVOICE_BASE_ALIAS}, {'id': FT_A, 'dtype': 'float32', 'attention_implementation': 'eager'}],
        torch_dtype='bfloat16',
    )
    asyncio.run(synthesizer.apply_loaded_models())
    first: dict[str, dict] = {}
    for call in FakeOmniVoice.load_calls:
        first.setdefault(Path(call['model_source']).name, call)
    assert first['OmniVoice']['dtype'] == torch.bfloat16
    assert first['FT-A']['dtype'] == torch.float32
    # The first FT-A load asks for its own attention (the fake model then falls back to sdpa).
    assert first['FT-A']['attn_implementation'] == 'eager'
    assert first['OmniVoice']['attn_implementation'] != 'eager'
    # The global settings are untouched by a model's override.
    assert synthesizer.settings.torch_dtype == 'bfloat16'
    states = {state['id']: state for state in synthesizer.model_states()}
    assert states[FT_A]['torch_dtype'] == 'float32' and states[FT_A]['state'] == 'ready'


def test_device_override_is_the_load_device(tmp_path, monkeypatch) -> None:
    """The second model goes to the second card (Optimus: cuda:1 = RTX 2070 SUPER) while the default stays global."""
    import torch

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 2)
    selected: list[int] = []
    monkeypatch.setattr(torch.cuda, 'set_device', lambda index: selected.append(index))
    monkeypatch.setattr(torch.cuda, 'memory_allocated', lambda index=None: 0)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda *args, **kwargs: None)
    # A CUDA load also sets process-wide torch state; keep it out of the other tests.
    from omnivoice_tts_server import runtime_v2

    monkeypatch.setattr(runtime_v2, 'apply_sdpa_backend_preference', lambda *args, **kwargs: False)
    monkeypatch.setattr(torch, 'set_float32_matmul_precision', lambda *args, **kwargs: None)
    import types

    monkeypatch.setattr(torch.backends.cuda, 'matmul', types.SimpleNamespace(allow_tf32=False))
    monkeypatch.setattr(torch.backends.cudnn, 'allow_tf32', torch.backends.cudnn.allow_tf32)
    synthesizer = _synth(tmp_path, monkeypatch, [{'id': OMNIVOICE_BASE_ALIAS}, {'id': FT_A, 'device': 'cuda:1'}])
    asyncio.run(synthesizer.apply_loaded_models())
    assert [call['device_map'] for call in FakeOmniVoice.load_calls] == ['cpu', 'cuda:1']
    assert 1 in selected
    assert {state['id']: state['device'] for state in synthesizer.model_states()} == {OMNIVOICE_BASE_ALIAS: 'cpu', FT_A: 'cuda:1'}
    assert synthesizer.settings.preferred_device == 'cpu', 'the global device stays'


def test_bf16_on_a_card_without_bf16_loads_in_float16(tmp_path, monkeypatch) -> None:
    """Optimus: global torch_dtype bfloat16, a second model on cuda:1 (RTX 2070 SUPER, Turing 7.5, no bf16). That model
    loads in float16 and says so; the model on the Ampere card and the CPU one keep bf16."""
    import types

    import torch

    from omnivoice_tts_server import runtime_v2

    capability = {0: (8, 6), 1: (7, 5)}
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 2)
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda index=None: capability[index])
    monkeypatch.setattr(torch.cuda, 'set_device', lambda index: None)
    monkeypatch.setattr(torch.cuda, 'memory_allocated', lambda index=None: 0)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda *args, **kwargs: None)
    monkeypatch.setattr(runtime_v2, 'apply_sdpa_backend_preference', lambda *args, **kwargs: False)
    monkeypatch.setattr(torch, 'set_float32_matmul_precision', lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.backends.cuda, 'matmul', types.SimpleNamespace(allow_tf32=False))
    monkeypatch.setattr(torch.backends.cudnn, 'allow_tf32', torch.backends.cudnn.allow_tf32)
    synthesizer = _synth(
        tmp_path, monkeypatch,
        [{'id': OMNIVOICE_BASE_ALIAS}, {'id': FT_A, 'device': 'cuda:1'}, {'id': FT_B, 'device': 'cuda:0'}],
        torch_dtype='bfloat16',
    )
    asyncio.run(synthesizer.apply_loaded_models())
    dtypes = {Path(call['model_source']).name: call['dtype'] for call in FakeOmniVoice.load_calls}
    assert dtypes == {'OmniVoice': torch.bfloat16, 'FT-A': torch.float16, 'FT-B': torch.bfloat16}
    states = {state['id']: state for state in synthesizer.model_states()}
    assert states[FT_A]['torch_dtype'] == 'float16'
    assert 'compute capability 7.5' in states[FT_A]['torch_dtype_note']
    assert (states[FT_B]['torch_dtype'], states[FT_B]['torch_dtype_note']) == ('bfloat16', None)
    assert synthesizer.settings.torch_dtype == 'bfloat16', 'the global setting is untouched'

    assert runtime_v2.bf16_unsupported_reason(torch, 'cpu') is None
    assert runtime_v2.bf16_unsupported_reason(torch, 'cuda:0') is None
    assert runtime_v2.bf16_unsupported_reason(torch, 'cuda:1') == 'cuda:1 (compute capability 7.5) has no bf16'


def test_a_device_the_machine_lacks_fails_only_that_model(tmp_path, monkeypatch) -> None:
    synthesizer = _synth(tmp_path, monkeypatch, [{'id': OMNIVOICE_BASE_ALIAS}, {'id': FT_A, 'device': 'cuda:7'}])
    asyncio.run(synthesizer.apply_loaded_models())
    states = {state['id']: state for state in synthesizer.model_states()}
    assert states[OMNIVOICE_BASE_ALIAS]['state'] == 'ready'
    assert states[FT_A]['state'] == 'failed'


def test_apply_loads_added_unloads_removed_and_reloads_only_the_changed_entry(tmp_path, monkeypatch) -> None:
    synthesizer = _synth(tmp_path, monkeypatch, [{'id': OMNIVOICE_BASE_ALIAS}, {'id': FT_A}])
    asyncio.run(synthesizer.apply_loaded_models())
    base_model = synthesizer._slots['k2-fsa/OmniVoice'].model
    assert _sources() == ['OmniVoice', 'FT-A']

    # FT-A out, FT-B in: Base stays as it is.
    synthesizer.settings.loaded_models = [{'id': OMNIVOICE_BASE_ALIAS}, {'id': FT_B}]
    asyncio.run(synthesizer.apply_loaded_models())
    assert _sources() == ['OmniVoice', 'FT-A', 'FT-B']
    assert FT_A not in synthesizer._slots
    assert synthesizer._slots['k2-fsa/OmniVoice'].model is base_model

    # FT-B's own settings change: only FT-B loads again.
    synthesizer.settings.loaded_models = [{'id': OMNIVOICE_BASE_ALIAS}, {'id': FT_B, 'num_step': 16}]
    asyncio.run(synthesizer.apply_loaded_models())
    assert _sources() == ['OmniVoice', 'FT-A', 'FT-B', 'FT-B']
    assert synthesizer._slots['k2-fsa/OmniVoice'].model is base_model

    # Nothing changed: nothing loads.
    asyncio.run(synthesizer.apply_loaded_models())
    assert len(FakeOmniVoice.load_calls) == 4


def test_a_failing_model_does_not_keep_the_others_out(tmp_path, monkeypatch) -> None:
    synthesizer = _synth(tmp_path, monkeypatch, [{'id': FT_A}, {'id': OMNIVOICE_BASE_ALIAS}], active_model=FT_A)
    (synthesizer.settings.models_root_dir / 'FT-A' / 'config.json').unlink()
    asyncio.run(synthesizer.apply_loaded_models())
    states = {state['id']: state for state in synthesizer.model_states()}
    assert states[FT_A]['state'] == 'failed' and states[FT_A]['error']
    assert states[OMNIVOICE_BASE_ALIAS]['state'] == 'ready'


def test_unload_model_releases_only_that_model(tmp_path, monkeypatch) -> None:
    synthesizer = _synth(tmp_path, monkeypatch, [{'id': OMNIVOICE_BASE_ALIAS}, {'id': FT_A}])
    asyncio.run(synthesizer.apply_loaded_models())
    asyncio.run(synthesizer.unload_model(FT_A))
    assert not synthesizer.model_resident(FT_A)
    assert synthesizer.model_resident(OMNIVOICE_BASE_ALIAS)
    with pytest.raises(ModelNotLoadedError):
        asyncio.run(synthesizer.unload_model(FT_B))


# --- HTTP: listing, 404, admin ----------------------------------------------------------------------------------------


def _client(**overrides):
    overrides.setdefault('active_model', OMNIVOICE_BASE_ALIAS)
    overrides.setdefault('supported_models', [*ALL_ALIASES, FT_A, FT_B])
    return make_client(**overrides)


def test_v1_models_lists_exactly_the_loaded_checkpoints_default_first() -> None:
    client = _client(loaded_models=[{'id': FT_A}, {'id': OMNIVOICE_BASE_ALIAS}])
    try:
        data = client.get('/v1/models').json()['data']
        assert [entry['id'] for entry in data] == [OMNIVOICE_BASE_ALIAS, FT_A]
        assert [entry['default'] for entry in data] == [True, False]
        assert all(entry['object'] == 'model' and entry['owned_by'] == 'omnivoice-local' for entry in data)
        assert {'loaded', 'active', 'created', 'name'} <= set(data[0])
        api = client.get('/api/v1/models').json()
        assert [entry['model_id'] for entry in api] == [OMNIVOICE_BASE_ALIAS, FT_A]
        # OmniVoice offers only Base to the outside (owner, 17.12.2026); other task types are still served on request.
        assert api[0]['task_types'] == ['Base']
        assert [entry['id'] for entry in client.get('/v1/audio/models').json()['models']] == [OMNIVOICE_BASE_ALIAS, FT_A]
        caps = client.get('/v1/capabilities').json()
        assert caps['model'] == OMNIVOICE_BASE_ALIAS
        assert [(model['id'], model['default']) for model in caps['models']] == [(OMNIVOICE_BASE_ALIAS, True), (FT_A, False)]
    finally:
        client.__exit__(None, None, None)


@pytest.mark.parametrize('route', ['/api/v1/synthesize', '/v1/audio/speech', '/v1/jobs'])
def test_a_public_request_for_an_unloaded_model_is_404_and_loads_nothing(route) -> None:
    client = _client()
    try:
        recorder: RecordingSynthesizer = _record(client)
        response = client.post(route, json={'input': 'Hallo.', 'model': FT_B, 'voice': 'Auto Voice'})
        assert response.status_code == 404, response.text
        error = response.json()['error']
        assert error == {
            'code': 'model_not_loaded',
            'message': f"model '{FT_B}' is not loaded on this server",
            'type': 'invalid_request_error',
            'loaded_models': [OMNIVOICE_BASE_ALIAS],
        }
        assert recorder.ensure_calls == []
        assert client.app.state.settings.loaded_models == [{'id': OMNIVOICE_BASE_ALIAS}]
    finally:
        client.__exit__(None, None, None)


class _RenderProbe(RecordingSynthesizer):
    """Records what was rendered: the request's model and task type."""

    def __init__(self) -> None:
        super().__init__()
        self.rendered: list[tuple[str | None, str]] = []

    async def render_batch(self, items):
        self.rendered.extend((item.request.model, getattr(item.request.task_type, 'value', item.request.task_type)) for item in items)
        return await super().render_batch(items)


def test_genesis3_request_and_old_aliases_keep_working() -> None:
    """Genesis3 sends OmniVoice-Base with task_type Base and a saved voice; old pages send AutoVoice, tts-1 or nothing.
    All render on a loaded checkpoint (the aliases share the default's) with the task they always had, never a 4xx."""
    from test_model_selection import _add_voice

    client = _client()
    try:
        probe = _RenderProbe()
        client.app.state.synthesizer = probe
        client.app.state.queue_service.synthesizer = probe
        voice = _add_voice(client)
        cases = [
            ({'model': OMNIVOICE_BASE_ALIAS, 'voice': voice, 'task_type': 'Base'}, (OMNIVOICE_BASE_ALIAS, 'Base')),
            ({'model': OMNIVOICE_AUTO_ALIAS, 'voice': 'Auto Voice'}, (OMNIVOICE_AUTO_ALIAS, None)),
            # Not listed any more, still served: an explicit task type the listing leaves out.
            ({'model': OMNIVOICE_BASE_ALIAS, 'voice': 'Auto Voice', 'task_type': 'CustomVoice'}, (OMNIVOICE_BASE_ALIAS, 'CustomVoice')),
            # A generic or empty model reaches the runtime as None: the server's default model.
            ({'model': 'tts-1', 'voice': 'Auto Voice'}, (None, 'CustomVoice')),
            ({'model': '', 'voice': 'Auto Voice'}, (None, 'CustomVoice')),
            ({'voice': voice, 'task_type': 'Base'}, (OMNIVOICE_BASE_ALIAS, 'Base')),
        ]
        for body, expected in cases:
            probe.rendered.clear()
            response = client.post('/v1/audio/speech', json={'input': 'Hallo.', **body})
            assert response.status_code == 200, (body, response.text)
            assert response.headers['content-type'].startswith('audio/'), body
            assert probe.rendered and set(probe.rendered) == {expected}, (body, probe.rendered)
        assert client.app.state.settings.loaded_models == [{'id': OMNIVOICE_BASE_ALIAS}]
    finally:
        client.__exit__(None, None, None)


class _ApplyProbe(RecordingSynthesizer):
    def __init__(self) -> None:
        super().__init__()
        self.applies = 0

    async def apply_loaded_models(self) -> None:
        self.applies += 1


def test_admin_put_validates_saves_and_applies_loaded_models() -> None:
    client = _client()
    try:
        probe = _ApplyProbe()
        client.app.state.synthesizer = probe
        client.app.state.queue_service.synthesizer = probe

        bad = [
            ({'loaded_models': []}, 400),
            ({'loaded_models': [{'id': 'nope/x'}]}, 400),
            ({'loaded_models': [{'id': OMNIVOICE_BASE_ALIAS}, {'id': OMNIVOICE_AUTO_ALIAS}]}, 400),
            ({'loaded_models': [{'id': FT_A, 'colour': 'red'}]}, 400),
            ({'loaded_models': [{'id': FT_A, 'device': 'gpu-two'}]}, 400),
            ({'loaded_models': [{'id': FT_A}], 'default_model': OMNIVOICE_BASE_ALIAS}, 400),
        ]
        for body, code in bad:
            assert client.put('/api/admin/settings', json=body).status_code == code, body
        assert probe.applies == 0

        response = client.put('/api/admin/settings', json={
            'loaded_models': [{'id': OMNIVOICE_BASE_ALIAS}, {'id': FT_A, 'device': 'cpu', 'torch_dtype': 'float16'}],
            'default_model': FT_A,
        })
        assert response.status_code == 200, response.text
        body = response.json()
        assert body['default_model'] == FT_A
        assert [entry['id'] for entry in body['loaded_models']] == [FT_A, OMNIVOICE_BASE_ALIAS]
        assert 'preferred_device' in body['model_override_fields']
        saved = json.loads((client.app.state.settings.data_dir / 'runtime_settings.json').read_text(encoding='utf-8'))
        assert saved['loaded_models'] == [
            {'id': OMNIVOICE_BASE_ALIAS}, {'id': FT_A, 'preferred_device': 'cpu', 'torch_dtype': 'float16'},
        ]
        assert saved['active_model'] == FT_A
        # The apply runs in the background.
        for _ in range(50):
            if probe.applies:
                break
            asyncio.run(asyncio.sleep(0.02))
        assert probe.applies == 1
        assert [entry['id'] for entry in client.get('/v1/models').json()['data']] == [FT_A, OMNIVOICE_BASE_ALIAS]

        # The same list again changes nothing and applies nothing.
        client.put('/api/admin/settings', json={'retention_days': 3})
        assert probe.applies == 1
    finally:
        client.__exit__(None, None, None)


def test_admin_model_actions_act_on_loaded_models_only() -> None:
    client = _client()
    try:
        recorder = _record(client)
        assert client.post('/api/admin/models/preload', json={'model': FT_B}).status_code == 409
        assert recorder.ensure_calls == []
        assert client.app.state.settings.active_model == OMNIVOICE_BASE_ALIAS
        assert client.post('/api/admin/models/preload', json={'model': OMNIVOICE_BASE_ALIAS}).status_code == 200
    finally:
        client.__exit__(None, None, None)


def test_a_refused_admin_put_changes_no_served_model() -> None:
    """Every check runs before the first value is set: a 400 leaves loaded_models, the default and /v1/models alone."""
    client = _client()
    try:
        probe = _ApplyProbe()
        client.app.state.synthesizer = probe
        client.app.state.queue_service.synthesizer = probe
        settings = client.app.state.settings
        before = (list(settings.loaded_models), settings.active_model, settings.torch_dtype, settings.preferred_device)
        for bad in ({'torch_dtype': 'bogus'}, {'preferred_device': 'gpu-two'}, {'attention_implementation': 'nope'}):
            response = client.put('/api/admin/settings', json={
                'loaded_models': [{'id': OMNIVOICE_BASE_ALIAS}, {'id': FT_A}], 'default_model': FT_A, **bad,
            })
            assert response.status_code == 400, (bad, response.text)
            assert (list(settings.loaded_models), settings.active_model, settings.torch_dtype, settings.preferred_device) == before
            assert [entry['id'] for entry in client.get('/v1/models').json()['data']] == [OMNIVOICE_BASE_ALIAS]
        assert probe.applies == 0
    finally:
        client.__exit__(None, None, None)


def test_one_model_engines_refuse_changed_per_model_settings_instead_of_dropping_them() -> None:
    """On Ming/Audio8/Phonon the saved list is OmniVoice's own baseline: a changed override would be lost, so it is a
    409. The unchanged list (in any order) still saves."""
    from types import SimpleNamespace

    from fastapi import HTTPException

    from omnivoice_tts_server.api.router_v2 import _requested_loaded_models
    from omnivoice_tts_server.domain.models import ServerSettingsUpdateRequest

    settings = SimpleNamespace(
        runtime_backend='ming', active_model=OMNIVOICE_BASE_ALIAS,
        supported_models=[*ALL_ALIASES, FT_A],
        loaded_models=[{'id': OMNIVOICE_BASE_ALIAS}, {'id': FT_A, 'torch_dtype': 'float16'}],
    )
    for changed in (
        [{'id': OMNIVOICE_BASE_ALIAS}, {'id': FT_A, 'torch_dtype': 'bfloat16'}],
        [{'id': OMNIVOICE_BASE_ALIAS, 'num_step': 16}, {'id': FT_A, 'torch_dtype': 'float16'}],
        [{'id': OMNIVOICE_BASE_ALIAS}],
    ):
        with pytest.raises(HTTPException) as refused:
            _requested_loaded_models(settings, ServerSettingsUpdateRequest(loaded_models=changed))
        assert refused.value.status_code == 409, changed
    same = [{'id': FT_A, 'torch_dtype': 'float16'}, {'id': OMNIVOICE_BASE_ALIAS}]
    entries, default = _requested_loaded_models(settings, ServerSettingsUpdateRequest(loaded_models=same))
    assert default == OMNIVOICE_BASE_ALIAS and sorted(entry['id'] for entry in entries) == [OMNIVOICE_BASE_ALIAS, FT_A]
