"""Classifier-free guidance without the padding: one row per item holding [conditional | unconditional].

Stock ``OmniVoice._generate_iterative`` runs 2B rows per diffusion step: B conditional rows (style + text + voice
prompt + target, length c) and B unconditional rows (target only, length t), all padded to the longest conditional
row. The unconditional rows are mostly padding: with a ~8 s voice prompt and a ~7 s sentence, c ~ 450 and t ~ 175,
so ~31 % of the tokens every step computes are padding.

Here item i is one row ``[cond_i | uncond_i]`` of length c_i + t_i with a block-diagonal mask (each part only sees
itself, as in its own stock row) and positions that restart at 0 for the unconditional part (as in its stock row).
Rows are padded to the longest c + t. Same model, same inputs per segment, same schedule, same sampler calls in the
same order (so seeds and ``row_seeds`` behave as before); only the forward's arithmetic layout changes, so results
are equal up to floating-point rounding, not bit-identical.

``install(model)`` binds the packed loop as the model's ``_generate_iterative``; ``uninstall`` restores the stock one.
The loop below follows omnivoice 0.1.5 ``_generate_iterative`` line by line except for the batch layout.

CUDA graph replay (``set_graph_rows``): a forward launches ~440 kernels (28 layers), and on Windows/WDDM launching
them costs more CPU time than a small batch needs GPU time, so a batch of 1 or 2 rows is launch-bound (RTX 4090 +
Ryzen 5900X: 15-21 ms per step at 1 row against ~6 ms of GPU work). For batches up to ``graph_rows`` rows the loop
captures the forward once per generate into a ``torch.cuda.CUDAGraph`` and replays it for the remaining steps: one
launch per step. Same kernels on the same inputs, so the audio stays bit-identical to the direct packed loop. The
input tensors already live for the whole generate and are updated in place, which is what a replay needs. Larger
batches are GPU-bound (2-3 % gain measured at 3-4 rows) and keep the direct path.

Graph memory: captured activations live in a private allocator pool that the idle cache trim cannot see. All graphs
of one device share one pool, kept alive by a trivial keep-alive graph (a pool dies with its last graph), so consecutive small
generates reuse the same blocks: about 90 MB for 1 row and 230 MB for 2 rows of ~7 s sentences. The pool stays
while requests keep coming, also across larger direct batches (handing it back there would make the large batch
re-acquire its working set from the driver); ``release_graph_pool`` drops it, and the synthesizer calls that before
every cache trim.
"""
from __future__ import annotations

import logging
import math
from types import MethodType
from typing import Any, Callable

import torch

logger = logging.getLogger(__name__)

_ATTR = '_g3_packed_cfg'
_GRAPH_ROWS_ATTR = '_g3_graph_rows'
_GRAPH_SEEN_ATTR = '_g3_graph_seen_rows'
_STEP_BOUNDARY_ATTR = '_g3_step_boundary'
_LENGTH_BUCKET_ATTR = '_g3_length_bucket'

# Shared by all graphs on one CUDA device (one generate runs at a time; a stream's urgent first sentence nests inside a
# running generate on the same thread). Keyed by device: models on different cards each capture on their own.
_capture_streams: dict[str, Any] = {}
_graph_pools: dict[str, Any] = {}
_keep_alives: dict[str, Any] = {}
_graph_disabled: str | None = None


def set_graph_rows(model: Any, rows: int) -> None:
    """Replay the forward from a CUDA graph for batches of up to ``rows`` rows (0 = always launch directly)."""
    setattr(model, _GRAPH_ROWS_ATTR, max(0, int(rows or 0)))


def set_length_bucket(model: Any, bucket: int) -> None:
    """Round the padded row length up to a multiple of ``bucket`` (0 or 1 = exact length).

    cuDNN builds an attention plan per distinct (rows, L) and per thread, ~37 ms on the RTX 4090 box, and never
    for a mask-free shortcut (PyTorch aten/native/cudnn/MHA.cpp: thread-local cache keyed on the exact shape).
    Sentence lengths rarely repeat exactly, so almost every generate paid that build. Rounding L up makes the
    shapes repeat. The extra positions are padding that attends only to itself, exactly like the padding a
    shorter row already gets next to a longer one in the same batch. Not bit-identical: the padded shape changes
    kernel rounding, and the sampler then often lands on another, equally valid take for the same seed.
    """
    setattr(model, _LENGTH_BUCKET_ATTR, max(0, int(bucket or 0)))


def set_step_boundary(model: Any, callback: Callable[[], None] | None) -> None:
    """Called before every diffusion step of the graph path, which bypasses the model's forward pre-hooks."""
    setattr(model, _STEP_BOUNDARY_ATTR, callback)


def graph_pool_active(device: Any = None) -> bool:
    if device is None:
        return bool(_graph_pools)
    return _device_key(device) in _graph_pools


def graph_disabled_reason() -> str | None:
    return _graph_disabled


def _device_key(device: Any) -> str:
    text = str(device)
    return 'cuda:0' if text == 'cuda' else text


def release_graph_pool(device: Any = None) -> bool:
    """Drop the graph pool of ``device`` (None: of every device); its blocks return to the driver with the next
    ``torch.cuda.empty_cache()``.

    Only between generates or before a generate's first capture: a live graph of a running generate keeps the pool.
    Returns True if there was a pool.
    """
    keys = list(_graph_pools) if device is None else [_device_key(device)]
    had = False
    for key in keys:
        had = _graph_pools.pop(key, None) is not None or had
        _keep_alives.pop(key, None)
    return had


def _ensure_graph_pool(device: Any) -> None:
    key = _device_key(device)
    if key not in _capture_streams:
        _capture_streams[key] = torch.cuda.Stream(device=device)
    if key in _graph_pools:
        return
    pool = torch.cuda.graph_pool_handle()
    keep = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.stream(_capture_streams[key]):
        keep.capture_begin(pool=pool)
        try:
            anchor = torch.zeros(1, device=device) + 1
        finally:
            keep.capture_end()
    _graph_pools[key] = pool
    _keep_alives[key] = (keep, anchor)


def _capture_forward(device: Any, forward: Callable[[], torch.Tensor]) -> tuple[Any, torch.Tensor]:
    """Record one forward (not executed) into a graph on the capture stream; ``replay`` runs it."""
    _ensure_graph_pool(device)
    key = _device_key(device)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.stream(_capture_streams[key]):
        graph.capture_begin(pool=_graph_pools[key])
        try:
            out = forward()
        finally:
            graph.capture_end()
    return graph, out


def _packed_generate_iterative(self: Any, task: Any, gen_config: Any) -> list[torch.Tensor]:
    from omnivoice.models import omnivoice as ov

    B = task.batch_size
    C = self.config.num_audio_codebook
    inputs_list = [
        self._prepare_inference_inputs(
            task.texts[i],
            task.target_lens[i],
            task.ref_texts[i],
            task.ref_audio_tokens[i],
            task.langs[i],
            task.instructs[i],
            gen_config.denoise,
        )
        for i in range(B)
    ]

    c_lens = [inp['input_ids'].size(2) for inp in inputs_list]
    t_lens = list(task.target_lens)
    row_lens = [c + t for c, t in zip(c_lens, t_lens)]
    L = max(row_lens)
    bucket = int(getattr(self, _LENGTH_BUCKET_ATTR, 0) or 0)
    if bucket > 1:
        # Same padding rule as a shorter row next to a longer one; makes (rows, L) repeat (see set_length_bucket).
        L = -(-L // bucket) * bucket
    pad_id = self.config.audio_mask_id

    batch_input_ids = torch.full((B, C, L), pad_id, dtype=torch.long, device=self.device)
    batch_audio_mask = torch.zeros((B, L), dtype=torch.bool, device=self.device)
    batch_attention_mask = torch.zeros((B, 1, L, L), dtype=torch.bool, device=self.device)
    position_ids = torch.arange(L, device=self.device).repeat(B, 1)

    for i, inp in enumerate(inputs_list):
        c, t = c_lens[i], t_lens[i]
        # Conditional part: positions 0..c-1, attends to itself.
        batch_input_ids[i, :, :c] = inp['input_ids'][0]
        batch_audio_mask[i, :c] = inp['audio_mask'][0]
        batch_attention_mask[i, :, :c, :c] = True
        # Unconditional part: the target tokens only, positions 0..t-1, attends to itself.
        batch_input_ids[i, :, c:c + t] = inp['input_ids'][0, :, -t:]
        batch_audio_mask[i, c:c + t] = inp['audio_mask'][0, -t:]
        batch_attention_mask[i, :, c:c + t, c:c + t] = True
        position_ids[i, c:c + t] = torch.arange(t, device=self.device)
        if L > c + t:
            # Padding attends to itself only, so no attention row is fully masked.
            pad_diag = torch.arange(c + t, L, device=self.device)
            batch_attention_mask[i, :, pad_diag, pad_diag] = True

    tokens = torch.full((B, C, max(t_lens)), self.config.audio_mask_id, dtype=torch.long, device=self.device)

    timesteps = ov._get_time_steps(t_start=0.0, t_end=1.0, num_step=gen_config.num_step, t_shift=gen_config.t_shift).tolist()
    schedules = []
    for t_len in t_lens:
        total_mask = t_len * C
        rem = total_mask
        sched = []
        for step in range(gen_config.num_step):
            num = (
                rem
                if step == gen_config.num_step - 1
                else min(math.ceil(total_mask * (timesteps[step + 1] - timesteps[step])), rem)
            )
            sched.append(int(num))
            rem -= int(num)
        schedules.append(sched)

    layer_ids = torch.arange(C, device=self.device).view(1, -1, 1)

    global _graph_disabled
    graph_rows = int(getattr(self, _GRAPH_ROWS_ATTR, 0) or 0)
    use_graph = 0 < B <= graph_rows and self.device.type == 'cuda' and _graph_disabled is None
    graph: Any = None
    graph_logits: torch.Tensor | None = None
    step_boundary = getattr(self, _STEP_BOUNDARY_ATTR, None) if use_graph else None
    seen_rows: set[int] = self.__dict__.setdefault(_GRAPH_SEEN_ATTR, set())

    def graph_forward() -> torch.Tensor:
        # self.forward, not self(...): no hooks inside the capture (step_boundary runs them outside).
        return self.forward(
            input_ids=batch_input_ids,
            audio_mask=batch_audio_mask,
            attention_mask=batch_attention_mask,
            position_ids=position_ids,
        ).logits

    for step in range(gen_config.num_step):
        if use_graph:
            if step_boundary is not None:
                step_boundary()
            if graph is None and B not in seen_rows:
                # First generate with this row count: run one step directly so torch.compile builds (or loads)
                # its graph outside a capture.
                seen_rows.add(B)
                logits = graph_forward()
            else:
                if graph is None:
                    try:
                        graph, graph_logits = _capture_forward(self.device, graph_forward)
                    except Exception as exc:  # noqa: BLE001 - never fail a request over an optimisation
                        _graph_disabled = f'{type(exc).__name__}: {exc}'
                        logger.warning('CUDA graph capture failed, direct launches from now on: %s', _graph_disabled)
                        graph, graph_logits, use_graph = None, None, False
                        release_graph_pool(self.device)
                if graph is not None:
                    graph.replay()
                    logits = graph_logits
                else:
                    logits = graph_forward()
            batch_logits = logits.to(torch.float32)
        else:
            batch_logits = self(
                input_ids=batch_input_ids,
                audio_mask=batch_audio_mask,
                attention_mask=batch_attention_mask,
                position_ids=position_ids,
            ).logits.to(torch.float32)

        for i in range(B):
            k = schedules[i][step]
            if k <= 0:
                continue
            c_len, t_len = c_lens[i], t_lens[i]
            c_logits = batch_logits[i:i + 1, :, c_len - t_len:c_len, :]
            u_logits = batch_logits[i:i + 1, :, c_len:c_len + t_len, :]

            pred_tokens, scores = self._predict_tokens_with_scoring(c_logits, u_logits, gen_config)
            scores = scores - (layer_ids * gen_config.layer_penalty_factor)
            if gen_config.position_temperature > 0.0:
                # Looked up on the module at call time, like the stock loop, so row_seeds' patch applies.
                scores = ov._gumbel_sample(scores, gen_config.position_temperature)

            sample_tokens = tokens[i:i + 1, :, :t_len]
            scores.masked_fill_(sample_tokens != self.config.audio_mask_id, -float('inf'))
            _, topk_idx = torch.topk(scores.flatten(), k)
            flat_tokens = sample_tokens.flatten()
            flat_tokens[topk_idx] = pred_tokens.flatten()[topk_idx]
            sample_tokens.copy_(flat_tokens.view_as(sample_tokens))

            tokens[i:i + 1, :, :t_len] = sample_tokens
            batch_input_ids[i:i + 1, :, c_len - t_len:c_len] = sample_tokens
            batch_input_ids[i:i + 1, :, c_len:c_len + t_len] = sample_tokens

    return [tokens[i, :, :t_lens[i]] for i in range(B)]


def install(model: Any) -> bool:
    """Make ``model._generate_iterative`` the packed loop (an instance attribute; the class keeps the stock one)."""
    if not callable(getattr(model, '_prepare_inference_inputs', None)) or not hasattr(model, 'config'):
        return False
    model._generate_iterative = MethodType(_packed_generate_iterative, model)
    setattr(model, _ATTR, True)
    return True


def uninstall(model: Any) -> None:
    attrs = (_ATTR, _GRAPH_ROWS_ATTR, _GRAPH_SEEN_ATTR, _STEP_BOUNDARY_ATTR, _LENGTH_BUCKET_ATTR)
    for name in ('_generate_iterative', *attrs):
        try:
            delattr(model, name)
        except AttributeError:
            pass


def is_installed(model: Any) -> bool:
    return bool(getattr(model, _ATTR, False))
