from __future__ import annotations

import types

import pytest
import torch

from omnivoice_tts_server import packed_decode

ov = pytest.importorskip('omnivoice.models.omnivoice')


class TinyOmni:
    """Stand-in exposing what _generate_iterative uses. Its forward is per-row and attention-free except for a
    masked mean over the row's visible keys, so a packed row must reproduce the stock rows exactly if the layout,
    the masks and the positions are right."""

    def __init__(self) -> None:
        self.config = types.SimpleNamespace(num_audio_codebook=2, audio_mask_id=7, audio_vocab_size=8)
        self.device = torch.device('cpu')
        torch.manual_seed(0)
        self.emb = torch.randn(64, 4, dtype=torch.float64)
        self.pos = torch.randn(512, 4, dtype=torch.float64)
        self.head = torch.randn(4, 2 * 8, dtype=torch.float64)
        self.inputs: dict[str, torch.Tensor] = {}

    def _prepare_inference_inputs(self, text, target, ref_text, ref_audio, lang, instruct, denoise):
        cond_len = 3 + len(text)
        ids = torch.tensor([[[(hash(text) + j) % 7 for j in range(cond_len - target)] + [7] * target] * 2])
        mask = torch.zeros(1, cond_len, dtype=torch.bool)
        mask[0, cond_len - target:] = True
        return {'input_ids': ids, 'audio_mask': mask}

    def __call__(self, input_ids, audio_mask, attention_mask, position_ids=None):
        B, C, S = input_ids.shape
        if position_ids is None:
            position_ids = torch.arange(S).repeat(B, 1)
        x = self.emb[input_ids.sum(1) % 64] + self.pos[position_ids]          # [B, S, 4]
        m = attention_mask[:, 0].to(torch.float64)                             # [B, S, S]
        ctx = (m @ x) / m.sum(-1, keepdim=True).clamp(min=1)                   # masked mean over visible keys
        logits = (ctx @ self.head).view(B, S, 2, 8).permute(0, 2, 1, 3)
        return types.SimpleNamespace(logits=logits)

    _predict_tokens_with_scoring = ov.OmniVoice._predict_tokens_with_scoring


def _task(texts, targets):
    return types.SimpleNamespace(
        batch_size=len(texts), texts=texts, target_lens=targets, ref_texts=[None] * len(texts),
        ref_audio_tokens=[None] * len(texts), langs=[None] * len(texts), instructs=[None] * len(texts),
    )


def test_packed_loop_matches_stock_layout_exactly_on_a_per_row_model() -> None:
    config = ov.OmniVoiceGenerationConfig(num_step=6, guidance_scale=2.0, position_temperature=0.0)
    task = _task(['abcdefgh', 'xyz', 'hello world!'], [5, 3, 6])
    stock_model, packed_model = TinyOmni(), TinyOmni()
    stock = ov.OmniVoice._generate_iterative(stock_model, task, config)
    assert packed_decode.install(packed_model)
    packed = packed_model._generate_iterative(task, config)
    assert [t.shape for t in stock] == [t.shape for t in packed]
    assert all(torch.equal(a, b) for a, b in zip(stock, packed))
    packed_decode.uninstall(packed_model)
    assert not packed_decode.is_installed(packed_model)


def test_length_bucket_only_adds_padding() -> None:
    config = ov.OmniVoiceGenerationConfig(num_step=6, guidance_scale=2.0, position_temperature=0.0)
    task = _task(['abcdefgh', 'xyz', 'hello world!'], [5, 3, 6])
    exact_model, bucket_model = TinyOmni(), TinyOmni()
    assert packed_decode.install(exact_model) and packed_decode.install(bucket_model)
    seen: list[int] = []
    inner = TinyOmni.__call__

    def recording_call(self, input_ids, audio_mask, attention_mask, position_ids=None):
        seen.append(input_ids.shape[-1])
        return inner(self, input_ids, audio_mask, attention_mask, position_ids)

    bucket_model.__class__ = type('RecordingOmni', (TinyOmni,), {'__call__': recording_call})
    packed_decode.set_length_bucket(bucket_model, 16)
    exact = exact_model._generate_iterative(task, config)
    bucketed = bucket_model._generate_iterative(task, config)
    assert seen and all(length % 16 == 0 for length in seen)
    assert all(torch.equal(a, b) for a, b in zip(exact, bucketed))
    packed_decode.set_length_bucket(bucket_model, 0)
    seen.clear()
    bucket_model._generate_iterative(task, config)
    assert seen[0] == max(3 + len(text) + target for text, target in zip(task.texts, task.target_lens))


class TinyCudaOmni(TinyOmni):
    """TinyOmni on the GPU with a real ``forward``, as the CUDA graph path calls it."""

    def __init__(self) -> None:
        super().__init__()
        self.device = torch.device('cuda')
        self.emb, self.pos, self.head = (t.to(self.device) for t in (self.emb, self.pos, self.head))
        self.forward_calls = 0

    def _prepare_inference_inputs(self, *args):
        return {key: value.to(self.device) for key, value in super()._prepare_inference_inputs(*args).items()}

    def forward(self, input_ids, audio_mask, attention_mask, position_ids=None):
        self.forward_calls += 1
        return TinyOmni.__call__(self, input_ids, audio_mask, attention_mask, position_ids)

    __call__ = forward


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA graphs need a GPU')
def test_cuda_graph_replay_matches_direct_launches() -> None:
    config = ov.OmniVoiceGenerationConfig(num_step=6, guidance_scale=2.0, position_temperature=0.0)
    small = _task(['abcdefgh', 'xyz'], [5, 3])
    large = _task(['abcdefgh', 'xyz', 'hello world!'], [5, 3, 6])
    direct_model, graph_model = TinyCudaOmni(), TinyCudaOmni()
    assert packed_decode.install(direct_model) and packed_decode.install(graph_model)
    packed_decode.set_graph_rows(graph_model, 2)
    boundaries: list[int] = []
    packed_decode.set_step_boundary(graph_model, lambda: boundaries.append(1))
    try:
        direct = direct_model._generate_iterative(small, config)
        assert direct_model.forward_calls == 6 and not packed_decode.graph_pool_active()

        first = graph_model._generate_iterative(small, config)
        # First generate with 2 rows: step 0 runs directly, then one capture; the other steps are replays.
        assert graph_model.forward_calls == 2 and len(boundaries) == 6
        assert packed_decode.graph_pool_active() and packed_decode.graph_disabled_reason() is None
        second = graph_model._generate_iterative(small, config)
        assert graph_model.forward_calls == 3  # capture only
        for got in (first, second):
            assert all(torch.equal(a, b) for a, b in zip(direct, got))

        # More rows than the limit: direct launches; the pool stays for the next small batch until a trim drops it.
        calls = graph_model.forward_calls
        big = graph_model._generate_iterative(large, config)
        assert graph_model.forward_calls == calls + 6 and packed_decode.graph_pool_active()
        assert all(torch.equal(a, b) for a, b in zip(direct_model._generate_iterative(large, config), big))
        assert packed_decode.release_graph_pool() and not packed_decode.graph_pool_active()
    finally:
        packed_decode.release_graph_pool()
        torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA graphs need a GPU')
def test_failed_capture_falls_back_to_direct_launches(monkeypatch) -> None:
    config = ov.OmniVoiceGenerationConfig(num_step=4, guidance_scale=2.0, position_temperature=0.0)
    task = _task(['abcdefgh'], [5])
    direct_model, graph_model = TinyCudaOmni(), TinyCudaOmni()
    assert packed_decode.install(direct_model) and packed_decode.install(graph_model)
    packed_decode.set_graph_rows(graph_model, 2)
    real_capture = packed_decode._capture_forward

    def failing_capture(device, forward):
        def raising():
            forward()
            raise RuntimeError('boom')

        return real_capture(device, raising)

    monkeypatch.setattr(packed_decode, '_capture_forward', failing_capture)
    try:
        expected = direct_model._generate_iterative(task, config)
        got = graph_model._generate_iterative(task, config)
        assert all(torch.equal(a, b) for a, b in zip(expected, got))
        assert 'boom' in (packed_decode.graph_disabled_reason() or '')
        assert not packed_decode.graph_pool_active()
        torch.rand(1, device='cuda')  # the generator is usable after the aborted capture
    finally:
        monkeypatch.setattr(packed_decode, '_graph_disabled', None)
        packed_decode.release_graph_pool()
        torch.cuda.empty_cache()
