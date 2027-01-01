# SPDX-License-Identifier: Apache-2.0
# Adapted from sgl-project/sgl-amd-mono#268 at 53ef802e1f (Apache-2.0):
# test/kernels/glm53_flash/check_layer.py (``moe_slots``)
"""SGLANG_AMD_MONO_CHECK=1 (eager only): each layer's launch also runs the normal
layer on its input (layer 0: SGLang's embedding of the step's tokens), on the caches
as they were, and checks the kernel's outputs against it: the written streams (the
last layer's contracted), and the state or cache rows the layer writes; a dense
layer's MLP output also against an f32 MLP on the launch's own FFN input. The tail's
logits are checked against SGLang's final norm and logits, and against an f32 tail.
Each value against its ``spec.NUMERICS`` bound. Every check is logged; a miss is
logged as a violation.

gfx942's launches serve MTP verify steps only, and there the check runs on those:
the normal layer is called as the model's loop calls it, and a KDA layer writes
SGLang's verify scratch (a row a request). SGLang's own verify step also rolls its
draft tokens into the committed conv state, which its commit after the step writes
again from the scratch; a launch leaves the committed state alone. So the committed
state is put back after the normal layer, the launch reads it as that layer found
it, and the launch is held to leaving it as it was, to the bit (``committed``). The
values are judged as a decode step's are, the scratch rows and the committed state
against bounds of their own, and a second line a layer gives each row's distances
and each stream's. A rank's scratch holds the KDA heads that rank holds, so every
rank compares its own scratch rows and rank 0 reports the worst of the ranks; the
second line gives each rank's. Besides the distances, the share of values that
differ as bf16 (``bf16_diff``) of the written streams. The layer's FFN output after
the ranks' sum is not compared: SGLang's layer hands it to its own write-back with
no module in between, and the check reads a layer only through what its modules
are called with and return. Two values of a verify step's layer say where its FFN
output parts from SGLang's: the launch's FFN input rows against the rows SGLang's
MLP or MoE is called with (``mlp_in``), and, of a MoE, the experts the launch
routes each row to against the ones SGLang's router picks (``route``): one expert
of a row's 8 swapped moves the row's FFN output by that expert's share of it, where
the same 8 leave what the two sides' FP8 activations make of the difference in
their input rows. So the written streams are also reported on the rows routed to
the same 8 alone (``streams_same_route``: the largest relative distance of such a
row, not a number in a step without one), which is what an ISA's own bound of the
streams holds. SGLang's layer routes its own FFN input rows, which are not the
launch's to the bit, so ``route`` cannot tell a launch that routes by another rule
from one that routes other rows. A third value does: ``route_same_input``, the
launch's experts against what SGLang's own gate and top-k give for the LAUNCH's FFN
input rows (the layer's MoE called a second time, routing only: ``gate_and_topk``).
The launch routes by SGLang's rule on logits it sums itself: its router logit is
its own f32 sum rounded to bf16 and SGLang's is its GEMM's, so the two logits of an
expert may be adjacent bf16 values, and a row may so take one expert outside that
router's 8 for one of them, where one such step carries a key across the row's
boundary (most often its 9th expert for its 8th). So the most of that router's 8
experts a row of the step leaves out is reported (``route_same_input_missed``), and
judged is the most a row leaves out that one bf16 step of one logit does not
explain (``route_same_input_unexplained``, which must be 0; ``_one_step`` has the
rule). Each row that leaves one out is logged with both sets, the two keys at its
boundary, the key such a step moves beside the key it has to reach, and whether
the row is within one bf16 step of a logit. The keys are this module's arithmetic
on that router's logits, so in a step where a row leaves one out they are first
held to its picks, on every row of the step and to a few steps of f32; where they
are not, or the router returned no logits, whether a step explains the row is not
told. Then, and where that router gives no answer for a MoE layer of a verify step,
``route_same_input_unexplained`` is not a number, which is a miss as well. Where
the experts are split over the ranks every rank routes for itself, so every rank
asks SGLang's router with its own launch's rows; rank 0 reports the worst of the
ranks, and the second line gives each rank's (``missed_by_rank``,
``unexplained_by_rank``). With both comparisons comes the distance between the 8th
and the 9th key of a row (``gap89``). Of ``route``, a row routed elsewhere with a
wide gap is a rule that differs, one with a narrow gap an input that does. Of
``route_same_input`` the input is the launch's own: a row routed elsewhere with a
narrow gap is a logit's rounding, one with a wide gap a rule that differs."""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F

from sgl_amd_mono.glm53_flash.target import isa_module

logger = logging.getLogger(__name__)

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "kernels/ops/layernorm/mhc.py": ("hc_contract",),
    "srt/distributed/parallel_state.py": ("device_group",),
    "srt/layers/attention/hybrid_linear_attn_backend.py": (
        "linear_attn_backend",
        "state_layer_cache",
    ),
    "srt/layers/layer_boundary/residual/batch.py": (
        "start",
        "take_output",
        "set_written",
    ),
    "srt/layers/logits_processor.py": ("LogitsMetadata", "from_forward_batch"),
    # what the MoE's top-k returns: the experts of each row and their route weights,
    # the logits it routed; what would make a second call leave a trace (the expert
    # distribution recorder's hooks, a waterfill balancer)
    "srt/layers/moe/topk.py": (
        "topk_ids",
        "topk_weights",
        "router_logits",
        "select_experts_hooks_enabled",
        "topk_config",
        "waterfill_balancer",
    ),
    "srt/layers/layernorm.py": ("variance_epsilon",),
    # the two allocators Glm5NextModel.forward hands each layer
    # (test_glm53_flash_forward_drift.py)
    "srt/models/glm5_next.py": (
        "model",
        "norm",
        "lm_head",
        "gemm_output_zero_allocator_size",
        "mlp",
    ),
    # the MoE (``Glm5NextMoE`` is ``DeepseekV2MoE``): its top-k, its routing as its
    # forward calls it, its gate's f32 selection bias
    "srt/models/deepseek_v2.py": (
        "topk",
        "gate",
        "gate_and_topk",
        "DeepseekV2MoE.gate_and_topk(hidden_states)",
        "DeepseekV2MoE.gate_and_topk(gemm_output_zero_allocator)",
        "DeepseekV2MoE.gate_and_topk(input_ids_global)",
        "DeepseekV2MoE.gate_and_topk(use_vision_topk)",
        "e_score_correction_bias",
    ),
    "srt/mem_cache/memory_pool.py": (
        "conv",
        "temporal",
        "intermediate_ssm",
        "intermediate_conv_window",
        "get_key_buffer",
        "get_index_k_with_scale_buffer",
        "get_compress_tail_buffers",
    ),
    "srt/model_executor/forward_batch_info.py": ("out_cache_loc", "req_pool_indices"),
    "srt/model_executor/forward_context.py": (
        "get_attn_backend",
        "get_token_to_kv_pool",
    ),
    "srt/runtime_context.py": (
        "get_parallel",
        '"tp_rank"',
        '"tp_size"',
        '"tp_group"',
    ),
    "srt/utils/common.py": ("BumpAllocator",),
}

PAGE_SIZE = 256  # tokens an index-cache page covers
INDEX_POOLS = 64  # kpool pools an index-cache page holds
INDEX_VALUE_BYTES = INDEX_POOLS * 128  # their FP8 values; one f32 scale a pool follows


def _index_keys(page: torch.Tensor) -> torch.Tensor:
    """An index-cache page's keys as the indexer reads them: each pool's FP8 values
    (AITER's 16-pool x 16-byte tiles) times the pool's power-of-two scale."""
    j = torch.arange(INDEX_VALUE_BYTES, device=page.device)
    pool = (j // 2048) * 16 + (j % 256) // 16
    values = page[:, :INDEX_VALUE_BYTES].contiguous().view(torch.float8_e4m3fn)
    scales = page[:, INDEX_VALUE_BYTES:].contiguous().view(torch.float32)
    return values.float() * scales[:, pool]


def _metrics(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    if a.numel() == 0:
        return {}
    return {
        "cosine": F.cosine_similarity(a, b, dim=0).item(),
        "rel": ((a - b).norm() / b.norm().clamp_min(1e-30)).item(),
        "max_abs": (a - b).abs().max().item(),
    }


def _bf16_differ(a: torch.Tensor, b: torch.Tensor, rows: int = 1) -> list:
    """The share of values that differ once both are rounded to bf16, of each of
    ``rows`` rows (``a`` and ``b`` as [rows, -1])."""
    a, b = (t.to(torch.bfloat16).reshape(rows, -1) for t in (a, b))
    if a.shape[1] == 0:
        return [0.0] * rows
    return (a != b).float().mean(dim=1).tolist()


def _outputs(name: str, a: torch.Tensor, b: torch.Tensor) -> dict[str, dict]:
    if name != "index":
        return {name: _metrics(a, b)}
    # the dequantized keys: a pool whose amax sits at a power of two may take the
    # next scale with its values requantized, the same keys to FP8 precision
    return {"index": _metrics(_index_keys(a), _index_keys(b))}


def _regions(L, forward_batch, S: int, state_idx, verify: int = 1) -> dict:
    """The cache entries the layer writes this step: name -> (tensor, index). A KDA
    layer's verify step (``verify`` rows a request) writes SGLang's verify scratch,
    a row a request at its position in the step: the recurrent state and the conv
    window after each of the request's draft tokens."""
    from sglang.srt.model_executor.forward_context import (
        get_attn_backend,
        get_token_to_kv_pool,
    )

    if L.kda:
        cache = get_attn_backend().linear_attn_backend.state_layer_cache(L.i)
        if verify > 1:
            rows = torch.arange(S // verify, device=state_idx.device)
            return {
                "inter_rec": (cache.intermediate_ssm, rows),
                "inter_conv": (cache.intermediate_conv_window[0], rows),
            }
        sel = state_idx[state_idx > 0].long()
        return {"conv": (cache.conv[0], sel), "state": (cache.temporal, sel)}
    pool = get_token_to_kv_pool()
    loc = forward_batch.out_cache_loc[:S]
    valid = loc != 0
    slots = loc[valid].long()
    kv = pool.get_key_buffer(L.i)
    tail_k, tail_g = pool.get_compress_tail_buffers(L.i)
    req = forward_batch.req_pool_indices[:S][valid].long()
    return {
        "kv": (kv.view(kv.shape[0], -1), slots),
        "index": (
            pool.get_index_k_with_scale_buffer(L.i),
            (slots // PAGE_SIZE).unique(),
        ),
        "tail_k": (tail_k, req),
        "tail_g": (tail_g, req),
    }


def _committed(L, state_idx) -> list:
    """A KDA layer's committed state of the step's requests, which a verify step
    starts from: (tensor, slots, a copy of those rows) for the conv state and the
    recurrent state."""
    from sglang.srt.model_executor.forward_context import get_attn_backend

    cache = get_attn_backend().linear_attn_backend.state_layer_cache(L.i)
    sel = state_idx[state_idx > 0].long().unique()
    return [(t, sel, t[sel].clone()) for t in (cache.conv[0], cache.temporal)]


def _moved(held: list) -> float:
    """How far the committed rows are from the copies taken of them: 0 when every
    bit is as it was, else the largest difference (inf where only bits differ: a
    zero's sign, a NaN's payload)."""
    worst = 0.0
    for t, sel, was in held:
        now = t[sel]
        if torch.equal(now.view(torch.uint8), was.view(torch.uint8)):
            continue
        d = (now.float() - was.float()).abs().max().item()
        worst = max(worst, d if d > 0 else float("inf"))
    return worst


def _allocators(model, layers: int, device) -> tuple:
    """The two allocators ``Glm5NextModel.forward`` makes a step and hands each of
    its layers, as ``gfx942/forward.py`` makes them for the layers SGLang runs."""
    from sglang.srt.utils.common import BumpAllocator

    zero = BumpAllocator(buffer_size=2 * layers, dtype=torch.float32, device=device)
    size = getattr(model, "gemm_output_zero_allocator_size", 0)
    if size > 0:
        return zero, BumpAllocator(buffer_size=size, dtype=torch.float32, device=device)
    return zero, None


def _picks(seen: list):
    """A forward hook (with kwargs) for a MoE's top-k: each call leaves the experts it
    picked a row, their route weights, the logits it routed (None where the output
    has none) and the names of the keyword arguments it was called with in ``seen``
    (an output without picks, a packed or bypassed one, is not recorded)."""

    def hook(module, args, kwargs, output):
        ids = getattr(output, "topk_ids", None)
        weights = getattr(output, "topk_weights", None)
        if ids is not None and weights is not None:
            logits = getattr(output, "router_logits", None)
            seen.append(
                (
                    ids.clone(),
                    weights.clone(),
                    None if logits is None else logits.clone(),
                    tuple(sorted(kwargs)),
                )
            )

    return hook


def reference(
    L,
    positions,
    hidden_in,
    forward_batch,
    S: int,
    state_idx,
    verify: int = 1,
    model=None,
    layers: int = 0,
) -> dict:
    """The normal layer's outputs on ``hidden_in`` (the written streams, or layer 0's
    embedded tokens); the caches are restored after. A verify step's (``verify``
    rows a request) layer is called as ``model``'s loop over its ``layers`` layers
    calls it, and the committed state of a KDA layer is restored with its scratch:
    SGLang's verify step rolls the draft tokens into the conv state."""
    from sglang.srt.layers.layer_boundary.residual.batch import (
        set_written,
        start,
        take_output,
    )
    from sglang.srt.utils.common import BumpAllocator

    regions = _regions(L, forward_batch, S, state_idx, verify)
    saved = {name: t[idx].clone() for name, (t, idx) in regions.items()}
    held = _committed(L, state_idx) if verify > 1 and L.kda else None
    if L.i == 0:
        start(forward_batch)
        hidden = hidden_in
    else:
        hidden = set_written(hidden_in, forward_batch)
    device = hidden_in.device
    if verify > 1:
        zero, gemm_out = _allocators(model, layers, device)
    else:
        zero = BumpAllocator(buffer_size=4, dtype=torch.float32, device=device)
        gemm_out = None
    mlp_in, picked, hooks = [], [], []
    mlp = getattr(L.module, "mlp", None)
    if mlp is not None and (L.kind == "dense" or verify > 1):
        hooks.append(
            mlp.register_forward_pre_hook(
                lambda module, args: mlp_in.append(args[0].clone())
            )
        )
        topk = getattr(mlp, "topk", None)
        if verify > 1 and hasattr(topk, "register_forward_hook"):
            hooks.append(topk.register_forward_hook(_picks(picked), with_kwargs=True))
    try:
        out, _ = L.module(
            positions, hidden, forward_batch, zero, gemm_out, prev_topk_indices=None
        )
    finally:
        for hook in hooks:
            hook.remove()
    ref = {"streams": take_output(out, forward_batch).clone()}
    if mlp_in:
        ref["mlp_in"] = mlp_in[0][:S]
    if picked:
        ids, weights, logits, called_with = picked[0]
        ref["route"] = (ids[:S], weights[:S])
        ref["route_logits"] = None if logits is None else logits[:S]
        # how the layer called its top-k: a plain call takes no keyword argument
        ref["route_called_with"] = called_with
    for name, (t, idx) in regions.items():
        ref[name] = t[idx].clone()
        t[idx] = saved[name]
    if held is not None:
        # the launch reads this state next: it gets what SGLang's layer got
        ref["committed"], ref["rolled"] = held, _moved(held)
        for t, sel, was in held:
            t[sel] = was
    return ref


def contract(streams: torch.Tensor) -> torch.Tensor:
    """The mean of the four streams, as the last layer's FFN exit hands it on."""
    from sglang.kernels.ops.layernorm.mhc import hc_contract

    return hc_contract(streams, isa_module("config").HC_MULT)


def _all_reduce(t: torch.Tensor) -> torch.Tensor:
    from sglang.srt.runtime_context import get_parallel

    torch.distributed.all_reduce(t, group=get_parallel().tp_group.device_group)
    return t


def _dequant(w: torch.Tensor, s: torch.Tensor, shuffled: bool) -> torch.Tensor:
    """A block-FP8 weight (row-major or AITER (16, 16)-shuffled) in f32. Its bytes
    are the FP8 type SGLang holds it in on this ISA: E4M3FN, or on gfx942 E4M3FNUZ,
    whose block scales SGLang doubled for it."""
    n, k = w.shape
    if shuffled:
        fp8 = w.dtype
        w = w.view(torch.uint8).reshape(n // 16, k // 32, 2, 16, 16)
        w = w.permute(0, 3, 1, 2, 4).reshape(n, k).view(fp8)
    scale = s.repeat_interleave(128, 0).repeat_interleave(128, 1)
    return w.float() * scale


def ffn_input(L, W: int, S: int) -> torch.Tensor:
    """The launch's RMSNorm'd FFN input rows (bf16), from its scratch."""
    HIDDEN = isa_module("config").HIDDEN

    rt = L.ops[W].rt
    a = rt.scratch[rt.sc["a"] :].view(torch.int32)[: S * HIDDEN : 2]
    return a.contiguous().view(torch.bfloat16).view(S, HIDDEN)


def moe_slots(L, W: int, S: int) -> tuple:
    """The experts the launch routed each of its rows to and their route weights
    ([S, 8] ids and f32), from its scratch: a row's slots are the shared expert,
    then its picks in order (tagged pairs: every other word is a value)."""
    SLOTS = isa_module("config").MOE_SLOTS

    rt = L.ops[W].rt

    def words(name):
        w = rt.scratch[rt.sc[name] :].view(torch.int32)[: 2 * S * SLOTS : 2]
        return w.contiguous().view(S, SLOTS)[:, 1:]

    return words("sel"), words("prob").contiguous().view(torch.float32)


def _route(mine: tuple, theirs: tuple) -> tuple:
    """The launch's routing of each row (``moe_slots``) against the experts SGLang's
    router picked and their route weights, a row's 8 as a set: (the step's values,
    each row's). ``differ``: the share of rows whose 8 are not SGLang's; over the
    rows that pick alike, the route weights' distance. By row: how many of SGLang's
    8 the launch left out, and the share of SGLang's route weight on those."""
    ids, weights = (t.reshape(t.shape[0], -1) for t in mine)
    ref_ids, ref_weights = (t.reshape(t.shape[0], -1) for t in theirs)
    ids, order = ids.long().sort(dim=1)
    weights = weights.float().gather(1, order)
    ref_ids, order = ref_ids.long().sort(dim=1)
    ref_weights = ref_weights.float().gather(1, order)
    kept = (ref_ids[:, :, None] == ids[:, None, :]).any(dim=2)
    missed = (~kept).sum(dim=1)
    total = ref_weights.sum(dim=1).clamp_min(1e-30)
    share = (ref_weights * ~kept).sum(dim=1) / total
    alike = missed == 0
    values = {"differ": 1 - alike.float().mean().item()}
    if alike.any():
        m = _metrics(weights[alike], ref_weights[alike])
        values.update(rel=m["rel"], max_abs=m["max_abs"])
    return values, {
        "route.missed": missed.tolist(),
        "route.missed_weight": share.tolist(),
    }


def _keys(L, logits: torch.Tensor) -> torch.Tensor:
    """Each row's key of each expert: sigmoid(logits) + the gate's selection bias, in
    f32. The formula is written here (it is SGLang's scoring of this model) to READ
    how close a row's boundary is (``_gap89``) and to tell where one bf16 step of a
    logit carries a key (``_one_step``, which first holds these keys to the
    router's own picks)."""
    bias = L.module.mlp.gate.e_score_correction_bias
    return torch.sigmoid(logits.float()) + bias.float().to(logits.device)


def _gap89(L, logits: torch.Tensor) -> tuple:
    """The 8th and the 9th of each row's keys (``_keys``), largest first: (8th - 9th,
    8th, 9th, the 8th's expert, the 9th's). They are read to see how close a row's
    boundary is; nothing is compared against them (what one bf16 step of a logit
    explains of a row is told from all its keys and the router's own picks:
    ``_one_step``)."""
    key = _keys(L, logits)
    top = key.topk(9, dim=1)
    v, e = top.values, top.indices
    return (v[:, 7] - v[:, 8]).tolist(), v[:, 7], v[:, 8], e[:, 7], e[:, 8]


_NOT_AGAIN = (
    set()
)  # the reasons SGLang's router was not called a second time, logged once


def _route_again(L, fed: torch.Tensor, ref: dict):
    """SGLang's own router on the launch's FFN input rows ``fed``: the layer's MoE
    gate and top-k as its forward calls them (``gate_and_topk``), a second time this
    step, routing only: (ids, route weights, logits). A verify step is no extend step
    with image inputs, so the forward's own call takes the text top-k (no vision
    top-k) and, for a MoE that is not hash-routed, no ids. None, with the reason
    logged once, where a second call would not be the forward's own or would leave a
    trace: the layer's own call had keyword arguments (hash ids, split-K partials),
    a waterfill balancer expands the picks, or the expert distribution recorder's
    hooks would count the rows twice. The hooks of ``reference`` are off by now. A
    call that raises, or one that returns no picks, is logged as an error of its
    layer, each time, and leaves the step's other checks as they are: this
    comparison is the only one that calls into SGLang after the launch. Without an
    answer the layer's ``route_same_input_missed`` and its
    ``route_same_input_unexplained`` are not numbers (``compare``)."""
    mlp = L.module.mlp
    topk = getattr(mlp, "topk", None)
    why = None
    if not callable(getattr(mlp, "gate_and_topk", None)):
        why = "the MoE has no gate_and_topk"
    elif ref.get("route_called_with"):
        why = f"the layer called its top-k with {', '.join(ref['route_called_with'])}"
    elif getattr(topk, "waterfill_balancer", None) is not None:
        why = "a waterfill balancer expands the picks"
    else:
        from sglang.srt.layers.moe.topk import select_experts_hooks_enabled

        if select_experts_hooks_enabled(topk.topk_config):
            why = "the expert distribution recorder would count the rows twice"
    if why is not None:
        if why not in _NOT_AGAIN:
            _NOT_AGAIN.add(why)
            logger.info(
                "monokernel check: SGLang's router is not run on the launch's FFN "
                "input rows (route_same_input): %s",
                why,
            )
        return None
    try:
        out = mlp.gate_and_topk(fed, None, None, False)
    except Exception as exc:  # noqa: BLE001 (whatever SGLang's router raises)
        logger.error(
            "monokernel check: layer %d: SGLang's router could not be run on the "
            "launch's FFN input rows (route_same_input): its call raised %s: %s",
            L.i,
            type(exc).__name__,
            str(exc)[:200],
        )
        return None
    ids = getattr(out, "topk_ids", None)
    weights = getattr(out, "topk_weights", None)
    if ids is None or weights is None:
        logger.error(
            "monokernel check: layer %d: SGLang's router returned no picks for the "
            "launch's FFN input rows (route_same_input)",
            L.i,
        )
        return None
    return ids, weights, getattr(out, "router_logits", None)


def _routes(L) -> bool:
    """Whether the layer's FFN is a MoE with a router: its ``mlp`` has a top-k (the
    one ``reference`` hooks)."""
    return getattr(getattr(L.module, "mlp", None), "topk", None) is not None


def _same_input(L, W: int, S: int, ref: dict, fed) -> tuple:
    """A verify step's MoE layer on this rank: the experts the launch routed its rows
    to (``moe_slots``) against SGLang's router on the launch's own FFN input rows
    ``fed``: (the launch's routing, (the router's answer, the step's values, each
    row's)). The comparison is None where there is none to make, and why is logged
    as an error of the layer, each time: SGLang's layer left no picks of its own
    top-k (then nothing of the launch's routing is read either: None), its FFN input
    rows were not seen (``fed`` is None), or its router gives no answer for the
    launch's rows (``_route_again`` says why)."""
    if "route" not in ref:
        logger.error(
            "monokernel check: layer %d: SGLang's layer left no picks of its top-k "
            "(no hook on it, no call of it, or a call that returned none): the "
            "launch's routing is not compared",
            L.i,
        )
        return None, None
    mine = moe_slots(L, W, S)
    if fed is None:
        logger.error(
            "monokernel check: layer %d: the FFN input rows of SGLang's layer "
            "were not seen: its router is not asked for the launch's rows",
            L.i,
        )
        return mine, None
    again = _route_again(L, fed, ref)
    if again is None:
        return mine, None
    values, rows = _route(mine, again[:2])
    return mine, (again, values, rows)


def _bf16_beside(x: torch.Tensor, up: bool) -> torch.Tensor:
    """The bf16 value next above (``up``) or next below each value of ``x`` (bf16),
    by its bits: the magnitude one more where the step leads away from zero, one
    less where it leads towards it; a zero's step is to the smallest value of the
    side it leads to, and the largest finite value's step away from zero is to the
    infinity. An infinity and a value that is not a number have none beside them:
    they come back as they are."""
    bits = x.contiguous().view(torch.int16).int() & 0xFFFF
    magnitude, negative = bits & 0x7FFF, bits >= 0x8000
    away = negative != up
    across = ~away & (magnitude == 0)
    beside = torch.where(away | across, magnitude + 1, magnitude - 1)
    beside = beside | ((negative != across).int() << 15)
    bits = torch.where(magnitude >= 0x7F80, bits, beside)
    bits = bits - (bits >= 0x8000).int() * 0x10000
    return bits.to(torch.int16).view(torch.bfloat16)


# How many steps of f32 a key SGLang's router left out may lie above the smallest key
# it picked of the same row before ``_keys`` is taken not to be that router's scoring
# (``_one_step``). Chosen, not measured.
KEY_STEPS = 4


def _untold(L, why: str) -> None:
    """Says, as an error of the layer, that a row leaves out an expert and whether
    one bf16 step of a logit explains it cannot be told, and why."""
    logger.error(
        "monokernel check: layer %d: a row leaves out one of the 8 experts SGLang's "
        "router picks for the launch's FFN input rows, and whether one bf16 step "
        "of a logit explains it is not told (route_same_input_unexplained): %s",
        L.i,
        why,
    )


def _one_step(L, mine: tuple, answer: tuple) -> tuple:
    """What one bf16 step of one logit explains of the rows of a verify step's MoE
    layer, on this rank: (the most of SGLang's router's 8 experts a row leaves out
    that such a step does not explain, what is said of each row that leaves one
    out and None of a row that leaves out none).

    The launch's router logit is its own f32 sum rounded to bf16 and SGLang's is
    its GEMM's, so the launch's logit of an expert may be the bf16 value next to
    the router's. With K a row's keys on the router's logits for the launch's rows
    (``_keys``), a row that leaves out one expert y of the router's 8 for one
    other x is within one such step where K[y] > K[x] and either y's is the
    smallest key of the 8 (the 8th key) and x's key with its logit the next bf16
    value up is no smaller (the launch's logit of x one value above the router's:
    x enters, the 8th leaves), or x's is the largest key of the others (the 9th
    key) and y's key with its logit the next bf16 value down is no larger (its
    logit of y one value below: y leaves, the 9th enters). Most often that is the
    9th expert for the 8th; it is also the 10th above the 8th and the 7th below the
    9th. A step that makes the two keys equal counts: either expert is then the
    rule's pick up to its order of equal keys. Two keys that are equal as they are
    do not: the other expert is then another order of equal keys, not a step. A
    row that leaves out two or more, or one for no single other, is not within a
    step. An infinite logit has no value beside it and explains nothing. The rule
    takes the router's logits as bf16 values (``.to(torch.bfloat16)``), and the
    row's line prints the keys at its boundary of the logits as the router returned
    them (``_parted``): the same numbers, since SGLang's gate returns its logits
    in bf16. Were they not bf16, the rule would be told on their values rounded to
    bf16, not on the ones the line prints.

    The keys are this module's arithmetic, not the router's: the router's score is
    AITER's and the check's is torch's sigmoid, which may differ in a score's last
    bit, and the sum with the bias, several times a score, turns that into one step
    of the key now and then; another scoring rule or another bias misorders a row
    by far more. So before a step explains anything the keys are held to the
    router's picks on every row of the step: the largest key it left out may lie
    above the smallest it picked by at most eps, ``KEY_STEPS`` steps of f32 at the
    larger of the two. Where a row is past eps (a key that is not a number puts its
    row there), or the router returned no logits, whether a step explains a row is
    not told: that is logged as an error of the layer, each time (``_untold``), and
    the value is not a number. A step whose rows leave out none is not asked:
    nothing is left out there, whatever the keys."""
    again, _, rows = answer
    missed = rows["route.missed"]
    said = [None] * len(missed)
    if not any(missed):
        return 0.0, said
    if again[2] is None:
        _untold(L, "the router returned no logits")
        return float("nan"), said
    logits = again[2].to(torch.bfloat16)
    key = _keys(L, logits)
    up = _keys(L, _bf16_beside(logits, True))
    down = _keys(L, _bf16_beside(logits, False))
    experts = torch.arange(key.shape[1], device=key.device)
    inside = (again[0].long().to(key.device)[:, :, None] == experts).any(dim=1)
    ours = (mine[0].long().to(key.device)[:, :, None] == experts).any(dim=1)
    # of each row: the router's 8th key (the smallest of its picks') and its 9th (the
    # largest of the others'), how far the 9th lies above the 8th, and eps. A key
    # that is not a number puts its row past eps
    low = key.masked_fill(~inside, float("inf")).amin(dim=1)
    high = key.masked_fill(inside, float("-inf")).amax(dim=1)
    excursion = (high - low).clamp_min(0).cpu()
    top = torch.maximum(low.abs(), high.abs()).cpu()
    eps = KEY_STEPS * (torch.nextafter(top, torch.full_like(top, float("inf"))) - top)
    past = ~(excursion <= eps) | key.isnan().any(dim=1).cpu()
    past = past.nonzero().flatten().tolist()
    # the step's worst row: the first one past eps, else the largest excursion's
    worst = past[0] if past else excursion.argmax().item()
    far, tol = excursion[worst].item(), eps[worst].item()
    placed = f"the keys place the router's 8 within {far:.9g} (eps {tol:.9g})"
    if past:
        _untold(
            L,
            f"the router's 8 experts of row {worst} are not the row's 8 largest keys: "
            f"one it left out lies {far:.9g} above one it picked (eps {tol:.9g})",
        )
    unexplained = 0.0
    for s, left_out in enumerate(missed):
        if not left_out:
            continue
        left = (inside[s] & ~ours[s]).nonzero().flatten().tolist()
        took = (ours[s] & ~inside[s]).nonzero().flatten().tolist()
        step, within = "", False
        if left_out == 1 and len(left) == 1 and len(took) == 1:
            y, x = left[0], took[0]
            ky, kx = key[s, y].item(), key[s, x].item()
            ux, dy = up[s, x].item(), down[s, y].item()
            eighth, ninth = ky == low[s].item(), kx == high[s].item()
            rose = ky > kx and eighth and ux >= ky
            fell = ky > kx and ninth and dy <= kx
            within = rose or fell
            # the step that explains the row; else the nearer of the two, one that
            # moves a key at the row's boundary before one that does not. Equal keys
            # have no step to say
            if ky == kx:
                step = (
                    "the two keys are equal as they are: another order of equal "
                    "keys, not a step; "
                )
            elif rose or (not fell and (eighth, ux - ky) >= (ninth, kx - dy)):
                reach = "the 8th's" if eighth else f"not the 8th's but expert {y}'s"
                step = (
                    f"expert {x}'s key with its logit the next bf16 value up is "
                    f"{ux:.9g}, {reach} {ky:.9g}; "
                )
            else:
                reach = "the 9th's" if ninth else f"not the 9th's but expert {x}'s"
                step = (
                    f"expert {y}'s key with its logit the next bf16 value down is "
                    f"{dy:.9g}, {reach} {kx:.9g}; "
                )
        if past:
            ending = "whether within one bf16 step of a logit is not told"
        elif within:
            ending = "within one bf16 step of a logit"
        else:
            ending = "not within one bf16 step of a logit"
            unexplained = max(unexplained, float(left_out))
        said[s] = f"{step}{placed}: {ending}"
    number = float("nan") if past else unexplained
    return number, said


def _parted(L, mine: tuple, answer: tuple, said: list, rank: int):
    """Each row's ``gap89`` on SGLang's router's logits for the launch's rows (None
    where its answer has no logits). A row that leaves out one of that router's 8
    experts is logged with both sets, the two keys at its boundary and what
    ``_one_step`` says of it (``said``: the key one bf16 step of a logit moves
    beside the key it has to reach, how far the step's keys lie from the router's
    picks, and whether the row is within one such step), on the rank it parts on
    (a rank other than 0 is named)."""
    again, _, rows = answer
    if again[2] is None:
        return None
    gap, k8, k9, e8, e9 = _gap89(L, again[2])
    theirs = again[0].long().sort(dim=1).values
    ours = mine[0].long().sort(dim=1).values
    where = "" if rank == 0 else f" on rank {rank}"
    for s, left_out in enumerate(rows["route.missed"]):
        if left_out:
            logger.info(
                "monokernel check layer %d row %d%s: on its own FFN input the "
                "launch routes to %s, SGLang's router to %s; SGLang's keys "
                "at the boundary: 8th %.9g (expert %d), 9th %.9g (expert %d); %s",
                L.i,
                s,
                where,
                ours[s].tolist(),
                theirs[s].tolist(),
                k8[s].item(),
                e8[s].item(),
                k9[s].item(),
                e9[s].item(),
                said[s],
            )
    return gap


def _routing_over_ranks(answer, unexplained: float, device) -> tuple:
    """Each rank's two numbers of a verify step's MoE layer (collective), each rank's
    against SGLang's router's answer for its own launch's rows (``_same_input``'s
    ``answer``): the most of that router's 8 experts a row of the step leaves out
    (``route_same_input_missed``) and the most a row leaves out that one bf16 step
    of one logit does not explain (``route_same_input_unexplained``: what
    ``_one_step`` made of the rank's rows, ``unexplained``). Not numbers for a rank
    without an answer."""
    if answer is None:
        mine = [float("nan"), float("nan")]
    else:
        mine = [float(max(answer[2]["route.missed"])), unexplained]
    got = _gather(torch.tensor(mine, dtype=torch.float32, device=device))
    return got[:, 0].tolist(), got[:, 1].tolist()


def dense_mlp_fp32(L, W: int, S: int) -> torch.Tensor:
    """The dense MLP in f32 on dequantized weights, on the launch's own FFN input,
    summed over the ranks (collective)."""
    SWIGLU_LIMIT = isa_module("config").SWIGLU_LIMIT

    w = L.ops[W].w
    a = ffn_input(L, W, S).float()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        gu = a @ _dequant(w.w_ug, w.s_ug, w.shuffled).T
        gate, up = gu.chunk(2, dim=-1)
        gate = gate.clamp(max=SWIGLU_LIMIT)
        up = up.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
        x = (F.silu(gate) * up) @ _dequant(w.w_dn, w.s_dn, w.shuffled).T
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    return _all_reduce(x)


# the outputs each kind's check reports (``<kind>.<output>.<metric>``); a verify
# step's KDA state: the verify scratch (``inter_rec``, ``inter_conv``) and how far
# the launch moved the committed state (``committed``, which must be 0); of a verify
# step's MoE layer, the largest relative distance of the written streams of a row
# the launch routed to the same 8 experts as SGLang's layer routed its own
# (``streams_same_route``: not a number where no row of the step is routed so); of
# a MoE's routing of the launch's own FFN input rows, the most of SGLang's 8 experts
# a row leaves out (``route_same_input_missed``) and the most it leaves out that one
# bf16 step of one logit does not explain (``route_same_input_unexplained``, which
# must be 0, and is not a number where SGLang's router gives no answer or whether
# such a step explains a row cannot be told)
REPORTED = {
    "kda": (
        "streams",
        "streams_same_route",
        "conv",
        "state",
        "inter_rec",
        "inter_conv",
        "committed",
        "mlp_in",
        "route",
        "route_same_input",
        "route_same_input_missed",
        "route_same_input_unexplained",
    ),
    "dense": (
        "streams",
        "conv",
        "state",
        "inter_rec",
        "inter_conv",
        "committed",
        "x_vs_fp32",
        "mlp_in",
    ),
    "dsa": (
        "streams",
        # of a verify step's MoE layer, as a KDA layer's; no ISA's check reaches it yet
        "streams_same_route",
        "kv",
        "index",
        "tail_k",
        "tail_g",
        "mlp_in",
        "route",
        "route_same_input",
        "route_same_input_missed",
        "route_same_input_unexplained",
    ),
    "head": ("logits", "logits_vs_fp32"),
}
# ``bf16_diff``: the share of values that differ as bf16; ``differ``: the share of
# rows a MoE routes to other experts than SGLang's
METRICS = ("cosine", "rel", "max_abs", "bf16_diff", "differ")


def _report(what: str, values: dict) -> None:
    from sgl_amd_mono.glm53_flash.spec import NUMERICS

    for name in values:
        kind, out, metric = name.split(".")
        if out not in REPORTED[kind] or metric not in METRICS:
            raise ValueError(f"the check reports {name}, which REPORTED does not list")

    logger.info(
        "monokernel check %s: %s",
        what,
        " ".join(f"{k}={v:.6g}" for k, v in values.items()),
    )
    for name, bound in NUMERICS.bounds.items():
        v = values.get(name)
        if v is None:
            continue
        ok = v >= bound if name.endswith(".cosine") else v <= bound
        if not ok:
            logger.error(
                "monokernel check violation: %s %s = %.6g, bound %g",
                what.split(" (")[0],
                name,
                v,
                bound,
            )


def _by_row(a: torch.Tensor, b: torch.Tensor, rows: int) -> list:
    """Each row's relative distance, ``a`` against ``b``, both as [rows, -1]."""
    a, b = a.float().reshape(rows, -1), b.float().reshape(rows, -1)
    return ((a - b).norm(dim=1) / b.norm(dim=1).clamp_min(1e-30)).tolist()


def _gather(t: torch.Tensor) -> torch.Tensor:
    """``t`` as each rank of the TP group holds it, [ranks, ...] (collective: every
    rank calls it, with a tensor of the same shape)."""
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    parts = [torch.empty_like(t) for _ in range(p.tp_size)]
    torch.distributed.all_gather(parts, t, group=p.tp_group.device_group)
    return torch.stack(parts)


def _worst(values: list, least: bool = False) -> float:
    """The largest of ``values`` (the smallest with ``least``), and not a number
    where one of them is not one: a rank that could not compare is the worst."""
    if any(v != v for v in values):
        return float("nan")
    return min(values) if least else max(values)


def _scratch_over_ranks(regions: dict, ref: dict, S: int) -> dict:
    """A verify step's scratch against SGLang's on every rank (collective). The KDA
    heads are split over the TP group, and a rank's scratch holds the heads that
    rank holds: each rank compares its own. Name -> (the worst of the ranks'
    cosine, rel and max_abs, each row's largest rel over the ranks, each rank's
    rel over the step's rows)."""
    names = list(regions)
    mine = []
    for name in names:
        t, idx = regions[name]
        m = _metrics(t[idx], ref[name])
        own = [m.get(k, float("nan")) for k in ("cosine", "rel", "max_abs")]
        mine.append(own + _by_row(t[idx], ref[name], S))
    # the values are f32 already: they cross the ranks as they are
    device = regions[names[0]][0].device
    got = _gather(torch.tensor(mine, dtype=torch.float32, device=device))
    over = {}
    for j, name in enumerate(names):
        cosine, rel, max_abs = (got[:, j, k].tolist() for k in range(3))
        worst = {
            "cosine": _worst(cosine, least=True),
            "rel": _worst(rel),
            "max_abs": _worst(max_abs),
        }
        by_row = [_worst(row) for row in got[:, j, 3:].t().tolist()]
        over[name] = (worst, by_row, rel)
    return over


def _report_rows(
    L,
    S: int,
    verify: int,
    streams,
    ref: dict,
    regions: dict,
    more: dict,
    scratch: dict,
) -> None:
    """A verify step's distances by row (a request's rows are its draft tokens, in
    order), one line a layer: the written streams of each row, each of the four
    streams over the step's rows (the last layer's are contracted to one), the
    verify scratch after each row, and what SGLang's layer did to the committed
    state (which the check put back). The streams' distances come with the share
    of values that differ as bf16. ``more``: the layer's other values by row (its
    FFN input, its routing), as they are. ``scratch``: the verify scratch over
    the ranks (``_scratch_over_ranks``): a row's distance is the largest of the
    ranks', and ``rel_by_rank`` gives each rank's over the step's rows."""
    config = isa_module("config")
    HC, HIDDEN = config.HC_MULT, config.HIDDEN
    a, b = streams.float().reshape(S, -1), ref["streams"].float().reshape(S, -1)
    detail = {
        "streams.rel": _by_row(a, b, S),
        "streams.bf16_diff": _bf16_differ(streams, ref["streams"], S),
    }
    if a.shape[1] == HC * HIDDEN:
        a, b = a.reshape(S, HC, HIDDEN), b.reshape(S, HC, HIDDEN)
        each = [_metrics(a[:, j], b[:, j]) for j in range(HC)]
        detail["stream.rel"] = [m["rel"] for m in each]
        detail["stream.cosine"] = [m["cosine"] for m in each]
        detail["stream.bf16_diff"] = [
            _bf16_differ(a[:, j], b[:, j])[0] for j in range(HC)
        ]
    for name, (t, idx) in regions.items():
        if name in scratch:
            _, detail[f"{name}.rel"], detail[f"{name}.rel_by_rank"] = scratch[name]
        else:
            detail[f"{name}.rel"] = _by_row(t[idx], ref[name], S)
    detail.update(more)
    if "rolled" in ref:
        # how far SGLang's layer left the committed state from where it found it
        detail["committed_by_sglang.max_abs"] = [ref["rolled"]]
    logger.info(
        "monokernel check layer %d by row (%s, %d rows of %d a request): %s",
        L.i,
        L.kind,
        S,
        verify,
        " ".join(
            f"{name}={','.join(f'{v:.6g}' for v in values)}"
            for name, values in detail.items()
        ),
    )


def compare(
    L,
    ref: dict,
    streams: torch.Tensor,
    out,
    positions,
    forward_batch,
    S: int,
    state_idx,
    verify: int = 1,
) -> None:
    from sglang.srt.runtime_context import get_parallel

    rank = get_parallel().tp_rank
    x32 = dense_mlp_fp32(L, out[0].shape[0], S) if L.kind == "dense" else None
    moved = None
    if "committed" in ref:
        # each rank's own state: a verify launch reads it and writes the scratch
        moved = _moved(ref["committed"])
        if moved:
            logger.error(
                "monokernel check: layer %d: the launch changed the committed KDA "
                "state in a verify step (max_abs %.6g)",
                L.i,
                moved,
            )
    # a verify step's KDA scratch: every rank compares the heads it holds, before
    # any but rank 0 leaves (the ranks meet in one collective a layer)
    regions, scratch = None, {}
    if verify > 1 and L.kda:
        regions = _regions(L, forward_batch, S, state_idx, verify)
        scratch = _scratch_over_ranks(regions, ref, S)
    # a verify step's MoE: with the experts split over the ranks every rank routes
    # for itself, so every rank asks SGLang's router with its own launch's FFN
    # input rows, and the ranks meet once more a layer
    routes = verify > 1 and _routes(L)
    fed = None
    if "mlp_in" in ref and (routes or rank == 0):
        fed = ffn_input(L, out[0].shape[0], S)
    mine, answer, gap, by_rank = None, None, None, None
    if routes:
        mine, answer = _same_input(L, out[0].shape[0], S, ref, fed)
        unexplained = float("nan")
        if answer is not None:
            unexplained, said = _one_step(L, mine, answer)
            gap = _parted(L, mine, answer, said, rank)
        by_rank = _routing_over_ranks(answer, unexplained, streams.device)
    if rank != 0:
        return
    outputs = _outputs("streams", streams, ref["streams"])
    if verify > 1:
        # a verify step's line; a decode step's names the three distances only
        outputs["streams"]["bf16_diff"] = _bf16_differ(streams, ref["streams"])[0]
    if regions is None:
        regions = _regions(L, forward_batch, S, state_idx, verify)
    for name, (t, idx) in regions.items():
        if name in scratch:
            # the worst of the ranks: what is judged, and what a violation names
            outputs[name] = scratch[name][0]
        else:
            outputs.update(_outputs(name, t[idx], ref[name]))
    if moved is not None:
        outputs["committed"] = {"max_abs": moved}
    more = {}
    if x32 is not None:
        outputs["x_vs_fp32"] = _metrics(out[0][:S], x32)
    if "mlp_in" in ref:
        # the launch's FFN input rows against the rows SGLang's MLP or MoE got
        outputs["mlp_in"] = _metrics(fed, ref["mlp_in"])
        if verify > 1:
            outputs["mlp_in"]["bf16_diff"] = _bf16_differ(fed, ref["mlp_in"])[0]
            more["mlp_in.rel"] = _by_row(fed, ref["mlp_in"], S)
            more["mlp_in.bf16_diff"] = _bf16_differ(fed, ref["mlp_in"], S)
    if mine is not None:
        # against SGLang's layer's own picks, made on ITS FFN input rows
        outputs["route"], rows = _route(mine, ref["route"])
        more.update(rows)
        # the written streams of the rows routed to the same 8 experts as SGLang's
        # layer routed them to: the largest of those rows' distances. A row routed
        # elsewhere is moved by the expert it lost, and is left to the step's own
        # distance. A step without a row routed alike has no row to hold: its value
        # is not a number, which is past a bound, so that the bound is not skipped
        # in silence
        alike = [
            distance
            for distance, missed in zip(
                _by_row(streams, ref["streams"], S), rows["route.missed"]
            )
            if missed == 0
        ]
        far = _worst(alike) if alike else float("nan")
        outputs["streams_same_route"] = {"rel": far}
        if ref.get("route_logits") is not None:
            more["route.gap89"] = _gap89(L, ref["route_logits"])[0]
    if answer is not None:
        # against SGLang's router on the LAUNCH's FFN input rows, on this rank
        _, outputs["route_same_input"], rows = answer
        for name, values in rows.items():
            more[name.replace("route.", "route_same_input.", 1)] = values
        if gap is not None:
            more["route_same_input.gap89"] = gap
    if by_rank is not None:
        # the most of that router's 8 experts a row of the step leaves out, and the
        # most a row leaves out that one bf16 step of one logit does not explain,
        # which is what is judged: each on the rank where it is largest. A rank
        # without an answer of the router (each says why, ``_same_input``), or one
        # that could not tell whether a step explains a row (``_one_step``), is not
        # a number, and so is the layer's value, which is past its bound: the bound
        # is not skipped in silence
        missed, unexplained = by_rank
        outputs["route_same_input_missed"] = {"max_abs": _worst(missed)}
        outputs["route_same_input_unexplained"] = {"max_abs": _worst(unexplained)}
        more["route_same_input.missed_by_rank"] = missed
        more["route_same_input.unexplained_by_rank"] = unexplained
    values = {
        f"{L.kind}.{out}.{metric}": v
        for out, ms in outputs.items()
        for metric, v in ms.items()
    }
    pos = positions[:S]
    _report(
        f"layer {L.i} ({L.kind}, {S} rows, positions {pos.min().item()}.."
        f"{pos.max().item()})",
        values,
    )
    if verify > 1:
        _report_rows(L, S, verify, streams, ref, regions, more, scratch)


def tail_fp32(owed, g_norm, eps: float, w_head) -> torch.Tensor:
    """The tail in f32 on the last layer's owed (x, residual, post, comb): the four
    streams (post_j x + sum_i comb_ij R_i), their mean, RMSNorm and the logits of
    this rank's LM-head rows."""
    s = owed.x.shape[0]
    x, r, post, comb = (
        t.float() for t in (owed.x, owed.residual, owed.post, owed.comb)
    )
    streams = post.reshape(s, -1, 1) * x[:, None] + torch.einsum(
        "sij,sih->sjh", comb, r
    )
    h = streams.mean(1)
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps) * g_norm.float()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        return h @ w_head.float().T
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32


def tail(lm, own_get_logits, owed, logits, forward_batch, S: int) -> None:
    """The tail's logits against SGLang's final norm and logits on the last layer's
    contracted output, and against an f32 tail: per row, the launch's distance to it
    in excess of SGLang's, relative to SGLang's (collective)."""
    from sglang.srt.layers.logits_processor import LogitsMetadata
    from sglang.srt.runtime_context import get_parallel

    from sgl_amd_mono.glm53_flash.spec import normed_rows

    p = get_parallel()
    normed = normed_rows(lm, owed, S)
    owed = type(owed)(*(t[:S] for t in (owed.x, owed.residual, owed.post, owed.comb)))
    meta = LogitsMetadata.from_forward_batch(forward_batch)
    ref = own_get_logits(normed, lm.lm_head, meta).float()
    norm = lm.model.norm
    shard = tail_fp32(owed, norm.weight, norm.variance_epsilon, lm.lm_head.weight)
    parts = [torch.empty_like(shard) for _ in range(p.tp_size)]
    torch.distributed.all_gather(parts, shard, group=p.tp_group.device_group)
    f32 = torch.cat(parts, -1)
    if p.tp_rank != 0:
        return
    got = logits[:S].float()
    values = {f"head.logits.{k}": v for k, v in _metrics(got, ref).items()}
    nf = f32.norm(dim=-1)
    eg, es = (got - f32).norm(dim=-1) / nf, (ref - f32).norm(dim=-1) / nf
    ratio = eg / es.clamp_min(torch.finfo(torch.float32).tiny)
    finite = bool(torch.isfinite(got).all())
    values["head.logits_vs_fp32.rel"] = (
        ratio.max().item() - 1 if finite else float("inf")
    )
    _report(f"tail ({S} rows)", values)
