# SPDX-License-Identifier: Apache-2.0
# Adapted from sgl-project/sgl-amd-mono#140 at 2a9f8a8 (sgl_amd_mono/minimax_m31/draft.py),
# which is not merged: the skeleton of the spec and its first admission checks (_cfg,
# _model_disable_reasons).
"""MiniMax-M3.1-Flash's DSpark draft on gfx942 (MI300X): its spec and forward (RFC
#43949).

A routed draft step (a block of 7 rows a request, 1 to 4 requests, run as a
TARGET_VERIFY batch) runs ``_Draft.forward``, which takes and returns what
``DSparkMiniMaxDraftModel.forward`` does: the final-normed hidden states of the block,
the block's K / V rows of every layer written to the draft's caches. After SGLang's
embedding the step is six launches (``gfx942/draft_layer.py``): the entry (layer 0's
input norm, q / k / v projection, per-head norm and RoPE) and one a layer, from the
block's window attention through o_proj, the dense MLP and the two all-reduces to the
next layer's q / k / v, the last one to the model's final norm. The LM head, the
Markov head and the sampling stay SGLang's, which runs them on the hidden states
after the forward, in the same graph.

Which steps are routed is their row count: one to four requests of 7 rows. The
launches read SGLang's tensors by address, so before them the host holds a routed
step to what they read: dtypes, shapes, the backend's verify path, and that the KV
pools and rotary caches are the ones the tables were bound to. These are static
properties of the step that every rank shares and a captured graph replays; a step
that fails one runs SGLang's own forward, and the log says why (once a width). Every
stage of a launch is SGLang's bits for the same inputs, the window attention too
(SGLang's kernel operation by operation), so a routed step's hidden states are the
bytes SGLang's own forward gives.

After a verify step, the committed rows' K / V of every draft layer are one launch
(``gfx942/draft_kv.py``) in place of ``write_target_hidden_kv``'s per-layer ops after
the ``fc`` gather: the bytes SGLang writes. It is checked against SGLang's ops on this
model's weights at its first eager call, on every rank, and SGLang's stay where a rank
disagrees (the glue rule of AGENTS.md).

A test hook, never set in serving. ``SGLANG_AMD_MONO_CHECK=1``: an eager routed step
first runs SGLang's own forward on the same batch, and the log says how many of the
launches' hidden states are not its bytes (none, or a warning on every rank, with how
far they are and in how many rows the draft's most likely token, by its base logits,
is still the same), and how many values of the block's K / V rows in the caches. A KV
write first runs SGLang's own ops, and the log says how many values of the rows it
commits the launch then writes otherwise. Cache rows hold other bytes between SGLang's
write and the launches', so a launch that leaves a row alone shows; such a row gets
SGLang's bytes back. A step or a write with a value that is not SGLang's also logs
``monokernel check violation: ...``, the line of the other models' checks. A KV write
is in no graph, so with the hook a served step's write runs SGLang's ops and the
comparison too, on the host at every step: a server in check mode is not one to take
step times from.
"""

from __future__ import annotations

import functools
import logging
import os

import torch
from sglang.kernels.plugin_kernels.amd.spec import (
    DeviceLimits,
    Feature,
    MonoSpec,
    Numerics,
    NumericsKind,
    Requirements,
)

logger = logging.getLogger(__name__)

TP = 4
QPR = 7  # rows of a draft block a request
MAX_REQUESTS = 4
LAYERS = 5
HIDDEN, HEADS, HEAD_DIM, ROT = 6144, 16, 128, 64
QS = HEADS * HEAD_DIM  # a rank's q columns, o_proj's input
QKV = (HEADS + 2) * HEAD_DIM
INTER = 3072  # a rank's MLP width
WINDOW_LEFT = 4095  # config.sliding_window - 1, as SGLang stores it
SWIGLU = (7.0, 1.702)  # config.swiglu_limit, config.swiglu_alpha
WIDTHS = tuple(QPR * n for n in range(1, MAX_REQUESTS + 1))
BLOCKS = 256

# What a rank logs once for the steps of a width and once for its KV write, and
# the halves that say whose they are; the serving test reads these lines.
STEP_LINE = "monokernel: MiniMax-M3.1 draft, %d rows: %s"
STEP_LAUNCHES = f"{1 + LAYERS} launches (the entry's and one a layer)"
STEP_STOCK = "no launch: SGLang's forward (%s)"
KV_LINE = "monokernel: MiniMax-M3.1 draft KV write: %s"
KV_LAUNCH = "one launch after the fc gather"
KV_STOCK = "SGLang's ops (%s)"

# by file under sglang/ (``f(p)``: a parameter, ``"x"``: a literal); test_contract.py
# pins them
SGLANG_READS = {
    "kernels/plugin_kernels/amd/spec.py": (
        "DeviceLimits",
        "Feature",
        "MonoSpec",
        "Numerics",
        "NumericsKind",
        "Requirements",
    ),
    "srt/layers/logits_processor.py": ("LogitsProcessorOutput",),
    # DSparkMiniMaxDraftModel.forward, which the routed forward stands in for
    "srt/models/dspark_minimax.py": (
        "DSparkMiniMaxDraftModel",
        "forward(input_ids)",
        "forward(positions)",
        "forward(forward_batch)",
        "forward(input_embeds)",
        "decoder_layer",
        "layers",
        "norm",
        "hidden_norm",
        "fc",
        "_fc_gatherer",
        "kv_proj_only",
        "apply_k_norm",
        "apply_k_rope",
    ),
    "srt/models/dspark.py": (
        "forward_embed",
        "compute_base_logits",
        "gamma",
        "sample_from_anchor",
        "write_target_hidden_kv(target_hidden)",
        "write_target_hidden_kv(pool)",
        "write_target_hidden_kv(positions)",
        "write_target_hidden_kv(cache_loc)",
        "write_target_hidden_kv(cache_loc_2d)",
        "write_target_hidden_kv(commit_lens)",
        "write_target_hidden_kv(target_hidden_is_projected)",
        "write_target_hidden_kv(ctx_kv)",
    ),
    # the modules of a dense MiniMaxM3DecoderLayer whose weights the launches read
    "srt/models/minimax_m3.py": (
        "input_layernorm",
        "post_attention_layernorm",
        "self_attn",
        "mlp",
        "is_layer_sparse",
        "gate_up_proj",
        "down_proj",
        "o_proj",
        "qkv_proj",
        "q_norm",
        "k_norm",
        "rotary_emb",
        "num_heads",
        "num_kv_heads",
        "head_dim",
        "attn",
        "layer_id",
        "swiglu_limit",
        "swiglu_alpha",
    ),
    "srt/layers/rotary_embedding/base.py": ("cos_sin_cache", "is_neox_style"),
    # Fp8LinearMethod's layer on gfx942: FNUZ bytes, block scales, CK's preshuffle
    "srt/layers/quantization/fp8.py": ("weight_scale_inv", "aiter_bpreshuffled"),
    "srt/model_executor/forward_context.py": ("get_attn_backend",),
    # TritonAttnBackend: the draft block's window is req_to_token's last entries
    # where _update_target_verify_buffers takes its one-launch metadata
    "srt/layers/attention/base_attn_backend.py": ("kv_layers",),
    "srt/layers/attention/triton_backend.py": (
        "req_to_token",
        "runner_ids",
        "window_lengths",
        "dcp_size",
        "token_to_kv_pool",
        "_use_dflash_draft_verify",
        "verify_reads_window_kv_only",
    ),
    "srt/mem_cache/kv/alloc/runner_ids.py": ("reads_are_translated",),
    "srt/mem_cache/kv/alloc/id_space.py": ("IdSpaceKind", "FULL"),
    "srt/mem_cache/base_swa_memory_pool.py": ("BaseSWAKVPool",),
    "srt/mem_cache/kv/router.py": ("read", "layer", "key", "value", "owner"),
    "srt/model_executor/forward_batch_info.py": (
        "seq_lens",
        "req_pool_indices",
        "out_cache_loc",
        "spec_info",
    ),
    "srt/speculative/spec_info.py": ("custom_mask",),
    # a quantized checkpoint's attention layers carry KV scales (kv_cache.py), 1.0
    # where it stores none
    "srt/layers/radix_attention.py": (
        "k_scale",
        "v_scale",
        "k_scale_float",
        "v_scale_float",
    ),
    "srt/runtime_context.py": ("get_parallel", "get_spec", '"tp_group"'),
    "srt/distributed/parallel_state.py": ("cpu_group",),
    "srt/speculative/dspark_components/dspark_config.py": (
        "dspark_gamma_from_num_draft_tokens",
    ),
    "srt/arg_groups/fields/spec.py": ("speculative_num_draft_tokens",),
    "srt/speculative/dflash_utils.py": ("get_dflash_attention_sliding_window_size",),
}


def _tokens_per_request(model) -> int:
    """A draft step's rows a request, as the DSpark worker counts them (its
    ``query_token_num``): gamma, or gamma + 1 without the anchor."""
    from sglang.srt.runtime_context import get_spec
    from sglang.srt.speculative.dspark_components.dspark_config import (
        dspark_gamma_from_num_draft_tokens,
    )

    tokens = get_spec().speculative_num_draft_tokens
    gamma = (
        int(model.gamma)
        if tokens is None
        else dspark_gamma_from_num_draft_tokens(int(tokens))
    )
    return gamma if model.sample_from_anchor else gamma + 1


def _cfg(config, name):
    v = getattr(config, name, None)
    return getattr(getattr(config, "text_config", None), name, None) if v is None else v


def _is(t, dtype, *shape) -> bool:
    return (
        isinstance(t, torch.Tensor)
        and t.dtype == dtype
        and t.is_contiguous()
        and tuple(t.shape) == shape
    )


def _weight(module):
    return getattr(module, "weight", None)


def _fp8_reason(name: str, linear, n: int, k: int) -> str | None:
    """Why ``linear`` is not a 128 x 128 block-FP8 layer as SGLang's
    ``Fp8LinearMethod`` leaves it on gfx942 (FNUZ bytes, f32 block scales, the
    (16, 16) preshuffle recorded), or None."""
    if (
        _is(_weight(linear), torch.float8_e4m3fnuz, n, k)
        and _is(
            getattr(linear, "weight_scale_inv", None), torch.float32, n // 128, k // 128
        )
        and getattr(linear, "aiter_bpreshuffled", False)
    ):
        return None
    return (
        f"{name} is not block FP8 (e4m3fnuz [{n}, {k}], (16, 16) preshuffled, f32 "
        "128 x 128 scales) as SGLang loads it on gfx942"
    )


def _model_disable_reasons(model, hf_config, copies: dict) -> list[str]:
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.speculative.dflash_utils import (
        get_dflash_attention_sliding_window_size,
    )

    reasons = []
    tp = get_parallel().tp_size
    if tp != TP:
        reasons.append(f"draft TP {tp}: the launches take TP {TP}")
    rows = _tokens_per_request(model)
    if rows != QPR:
        reasons.append(f"draft steps of {rows} rows a request: the launches take {QPR}")
    layers = list(getattr(model, "layers", ()))
    if len(layers) != LAYERS:
        reasons.append(f"{len(layers)} draft layers: the launches take {LAYERS}")
    config = getattr(model, "config", hf_config)
    window = get_dflash_attention_sliding_window_size(config)
    if window != WINDOW_LEFT:
        reasons.append(f"draft window left {window}: the launch takes {WINDOW_LEFT}")
    if not _cfg(config, "use_gemma_norm"):
        reasons.append("the draft's norms are not Gemma RMSNorms")
    bf16 = torch.bfloat16
    for name in ("hidden_norm", "norm"):
        if not _is(_weight(getattr(model, name, None)), bf16, HIDDEN):
            reasons.append(f"{name}.weight is not bf16 [{HIDDEN}]")
    for i, layer in enumerate(layers):
        dl = layer.decoder_layer
        a = dl.self_attn
        where = f"draft layer {i}"
        if dl.is_layer_sparse:
            reasons.append(f"{where}: an MoE layer")
            continue
        if (a.num_heads, a.num_kv_heads, a.head_dim) != (HEADS, 1, HEAD_DIM):
            reasons.append(
                f"{where}: {a.num_heads} / {a.num_kv_heads} heads of {a.head_dim} "
                "a rank"
            )
        mlp = dl.mlp
        gate_up = getattr(mlp, "gate_up_proj", None)
        down = getattr(mlp, "down_proj", None)
        for why in (
            _fp8_reason("qkv_proj", a.qkv_proj, QKV, HIDDEN),
            _fp8_reason("o_proj", a.o_proj, HIDDEN, QS),
            _fp8_reason("mlp.gate_up_proj", gate_up, 2 * INTER, HIDDEN),
            _fp8_reason("mlp.down_proj", down, HIDDEN, INTER),
        ):
            if why is not None:
                reasons.append(f"{where}: {why}")
        swiglu = tuple(
            getattr(mlp, name, None) for name in ("swiglu_limit", "swiglu_alpha")
        )
        if swiglu != SWIGLU:
            reasons.append(
                f"{where}: the MLP's activation is not SwiGLU-OAI of limit "
                f"{SWIGLU[0]}, alpha {SWIGLU[1]}"
            )
        for name, owner, n in (
            ("input_layernorm", dl, HIDDEN),
            ("post_attention_layernorm", dl, HIDDEN),
            ("q_norm", a, HEAD_DIM),
            ("k_norm", a, HEAD_DIM),
        ):
            if not _is(_weight(getattr(owner, name, None)), bf16, n):
                reasons.append(f"{where}: {name}.weight is not bf16 [{n}]")
        rot = a.rotary_emb
        table = getattr(rot, "cos_sin_cache", None)
        if not (
            getattr(rot, "is_neox_style", False)
            and isinstance(table, torch.Tensor)
            and table.dtype == torch.float32
            and table.dim() == 2
            and table.shape[1] == ROT
        ):
            reasons.append(
                f"{where}: needs NeoX RoPE over {ROT} dims with an f32 cache"
            )
    return reasons


def _layer_rows(model, pool):
    """(qkv weight, scales, K norm weight, pool K, pool V) of each draft layer, or the
    reason the KV write launch cannot write this pool (``draft_kv``: bf16 rows of one
    head, every layer on the sub-pool the request's token ids address)."""
    rows = []
    for i, layer in enumerate(model.layers):
        a = layer.decoder_layer.self_attn
        lid = a.attn.layer_id
        if not pool.layer_router.layer(lid).owner:
            return None, f"draft layer {i} writes a window sub-pool"
        kv = pool.layer_router.read(lid)
        k_buf, v_buf = kv.key(), kv.value()
        for buf in (k_buf, v_buf):
            if not (
                buf.dtype == torch.bfloat16
                and buf.dim() == 3
                and tuple(buf.shape[1:]) == (1, HEAD_DIM)
                and buf.is_contiguous()
                and buf.shape[0] == k_buf.shape[0]
            ):
                return None, f"draft layer {i}: a {buf.dtype} {tuple(buf.shape)} pool"
        qkv = a.qkv_proj
        rows.append((qkv.weight, qkv.weight_scale_inv, a.k_norm.weight, k_buf, v_buf))
    table = model.layers[0].decoder_layer.self_attn.rotary_emb.cos_sin_cache
    if not (table.is_cuda and table.is_contiguous() and table.dtype == torch.float32):
        return None, f"the rotary cache is {table.dtype} on {table.device}"
    return rows, None


def _at(t) -> tuple:
    """A tensor's (address, bytes), as a runner's table holds it."""
    return t.data_ptr(), t.numel() * t.element_size()


def _differing(a, b) -> int:
    """How many elements of two tensors hold other bytes (all of them when the
    tensors are not of one dtype and shape)."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return a.numel()
    size = a.element_size()
    x = a.contiguous().view(torch.uint8).view(-1, size)
    y = b.contiguous().view(torch.uint8).view(-1, size)
    return int((x != y).any(dim=-1).sum())


def _rows_of(idx, slots: int) -> bool:
    """Whether ``idx`` names rows of a pool of ``slots`` rows, each once."""
    inside = bool(((idx >= 0) & (idx < slots)).all())
    return inside and idx.unique().numel() == idx.numel()


def _scrambled(pools, idx) -> list:
    """The bytes rows ``idx`` of every (K, V) pool hold, a pair a layer. The rows are
    then filled with other bytes (every bit flipped): what a launch that does not
    write them leaves there."""
    want = []
    for k, v in pools:
        pair = (k[idx].clone(), v[idx].clone())
        want.append(pair)
        for buf, w in zip((k, v), pair):
            buf[idx] = (~w.view(torch.int16)).view(torch.bfloat16)
    return want


def _rows_differing(pools, idx, want) -> tuple:
    """(How many values of rows ``idx`` of the pools are not ``want``'s bytes, the
    values, the sum of ``want``'s squares, how many rows still hold what
    ``_scrambled`` left). A row nothing wrote gets ``want``'s bytes back; a row
    written with other bytes keeps them, as it would without the check."""
    diff = total = alone = 0
    square = 0.0
    for (k, v), pair in zip(pools, want):
        for buf, w in zip((k, v), pair):
            total += w.numel()
            square += float(torch.nan_to_num(w.float()).double().square().sum())
            got = buf[idx]
            bad = _differing(got, w) if w.numel() else 0
            if not bad:
                continue
            diff += bad
            left = (got.view(torch.int16) == ~w.view(torch.int16)).flatten(1).all(1)
            if bool(left.any()):
                buf[idx[left]] = w[left]
                alone += int(left.sum())
    return diff, total, square, alone


def _kv_descale(attn) -> tuple:
    """The (K, V) factors SGLang's attention reads a layer's cache with
    (``TritonAttnBackend.forward_extend``, which hands them to its kernels): the
    layer's scales where it holds both, else 1. The launches read the cache as it
    is, so they take 1 and 1 only; a bf16 pool stores K / V as given whatever the
    scales."""
    if attn.k_scale is not None and attn.v_scale is not None:
        return attn.k_scale_float, attn.v_scale_float
    return 1.0, 1.0


def _front(dl) -> dict:
    """What a launch reads of a layer's front (``draft_layer.WEIGHTS``): its input
    norm, q / k / v projection, q and k norms and rotary cache."""
    a = dl.self_attn
    return dict(
        norm2_w=dl.input_layernorm.weight,
        w_qkv=a.qkv_proj.weight,
        s_qkv=a.qkv_proj.weight_scale_inv,
        q_w=a.q_norm.weight,
        k_w=a.k_norm.weight,
        rope=a.rotary_emb.cos_sin_cache,
    )


class _Draft:
    """One rank's draft: the launches of a routed step and of the KV write.

    ``stock``: the model's own forward; ``layers``: the step's launches
    (``DraftLayerRunner``); ``runner``: the KV write's (``DraftRunner``); ``held``:
    what the launches' tables point at besides SGLang's own tensors."""

    def __init__(self, model, stock, layers, runner, held=()):
        self.model, self.stock = model, stock
        self.layers, self.runner, self.held = layers, runner, held
        self._said: set = set()
        self._sig = None
        self._slots = self._max_pos = 0
        self._pools = None  # (K, V) of each layer, as the tables hold them
        # SGLANG_AMD_MONO_CHECK: eager steps against SGLang's own forward
        self.check = os.environ.get("SGLANG_AMD_MONO_CHECK", "0") == "1"
        self._checked: dict = {}
        self._tokens = self.check  # the check also compares the base candidates
        # the KV write: None until its first eager call, then whether every rank's
        # launch wrote SGLang's bytes (and the pool it was checked for, its rows)
        self._kv_ok = None
        self._kv_pool = None
        self._kv_rows = None
        self._kv_checked = {"n": 0, "diff": 0, "bad": 0}

    # ------------------------------------------------------------ the draft step
    def forward(
        self,
        plan,
        input_ids,
        positions,
        forward_batch,
        input_embeds=None,
        *args,
        **kwargs,
    ):
        """``DSparkMiniMaxDraftModel.forward`` for a routed draft step: SGLang's
        embedding, then the step's six launches; SGLang's own forward where they
        cannot read the step's tensors as they are."""
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang.srt.model_executor.forward_context import get_attn_backend

        backend = get_attn_backend()
        rows = int(input_ids.shape[0])
        why = self._refusal(backend, rows, positions, forward_batch, input_embeds)
        if (rows, why) not in self._said:
            self._said.add((rows, why))
            logger.info(
                STEP_LINE, rows, STEP_LAUNCHES if why is None else STEP_STOCK % why
            )
        if why is not None:
            return self.stock(
                input_ids, positions, forward_batch, input_embeds, *args, **kwargs
            )
        want = named = None
        if self.check and not torch.cuda.is_current_stream_capturing():
            # SGLang's own forward first: the step leaves the launches' pool rows
            want = self._stock_hidden(
                input_ids, positions, forward_batch, input_embeds, *args, **kwargs
            )
            named = self._block_rows(rows, forward_batch.out_cache_loc)
        m = self.model
        x = m.forward_embed(input_ids) if input_embeds is None else input_embeds
        hidden = self.layers.step(
            x.contiguous(),
            positions,
            backend.req_to_token,
            forward_batch.seq_lens,
            forward_batch.req_pool_indices,
            forward_batch.out_cache_loc,
            self._slots,
            self._max_pos,
        )
        if want is not None:
            self._compare(rows, hidden, want, named)
        return LogitsProcessorOutput(next_token_logits=None, hidden_states=hidden)

    # ------------------------------------------------------------ check mode
    def _stock_hidden(self, *args, **kwargs):
        """SGLang's own forward of this step: its hidden states. Its failure is the
        step's: it reduces across the ranks, and a rank that went on without it
        would leave the others waiting in the next step's."""
        return self.stock(*args, **kwargs).hidden_states.clone()

    def _block_rows(self, rows: int, out_loc):
        """(The block's pool rows, what SGLang's own forward left in them: a (K, V) a
        layer), or None where a row is outside the pools or named twice (a capture's
        warm-up names one row for every row: either write of it may be the last).
        The rows then hold other bytes: the launches read the block's K / V from
        their inputs, not from here."""
        idx = out_loc.reshape(-1)[:rows]
        if self._pools is None or not _rows_of(idx, self._slots):
            return None
        return idx, _scrambled(self._pools, idx)

    def _base_candidates(self, got, want):
        """In how many rows the draft's most likely token is the same from the
        launches' hidden states and from SGLang's, by its base logits (SGLang's
        ``compute_base_logits``: the target's lm_head, before the Markov head's
        bias); None once a rank could not tell. Every rank calls it at every checked
        step: a rank may hold a shard of the vocabulary, so the ranks exchange each
        row's best (value, index) and keep the best of them, a token being (the rank
        that holds it, its index there)."""
        import torch.distributed as dist
        from sglang.srt.runtime_context import get_parallel

        if not self._tokens:
            return None
        rows, why = int(got.shape[0]), None
        mine = torch.full((rows, 4), float("nan"), dtype=torch.float64)
        try:
            cols = []
            for hidden in (got, want):
                logits = self.model.compute_base_logits(hidden)[0].float()
                vals, idx = logits.reshape(rows, -1).max(dim=-1)
                cols += [vals.double().cpu(), idx.double().cpu()]
            mine = torch.stack(cols, dim=-1).contiguous()
        except Exception as e:  # noqa: BLE001 (a check must not stop the server)
            why = f"{type(e).__name__}: {e}"
        # every rank reaches the exchange, a rank that failed with its NaN indices
        p = get_parallel()
        parts = [mine]
        if p.tp_size > 1:
            parts = [torch.empty_like(mine) for _ in range(p.tp_size)]
            dist.all_gather(parts, mine, group=p.tp_group.cpu_group)
        every = torch.stack(parts)
        if bool(torch.isnan(every[..., 1]).any() or torch.isnan(every[..., 3]).any()):
            self._tokens = False
            logger.warning(
                "monokernel check: MiniMax-M3.1 draft: the base candidates cannot be "
                "compared (%s); the check goes on without them",
                why or "another rank could not",
            )
            return None
        keys = []
        for v, i in ((0, 1), (2, 3)):
            best = torch.nan_to_num(every[..., v], nan=float("-inf")).argmax(0)
            keys.append((best << 32) + every[..., i].gather(0, best[None])[0].long())
        return int((keys[0] == keys[1]).sum())

    def _compare(self, rows: int, got, want, named=None) -> None:
        """Hold a routed step's hidden states to SGLang's own forward's, byte for
        byte: the count of values that differ, logged for the first steps of a width
        and then every 50th on rank 0, and as a warning on every rank for a step
        where any does. Such a step's line also says how far the states are and in
        how many rows the draft's base candidate is the same, and the norm of
        SGLang's states: zero for a step on zero embeddings (the warm-up of a graph
        capture), whose count holds nothing of the arithmetic to SGLang's. ``named``
        (``_block_rows``): the block's cache rows are counted the same way, and a row
        the launches left alone gets SGLang's bytes back. Hidden states of another
        shape than SGLang's make a step that differs, with no count of its values."""
        cache = cached = alone = 0
        if named is not None:
            cache, cached, _, alone = _rows_differing(self._pools, *named)
        seen = self._checked.setdefault(
            rows, {"n": 0, "diff": 0, "bad": 0, "rows": 0, "same": 0, "cache": 0}
        )
        seen["n"] += 1
        seen["cache"] += cache
        rank = getattr(self.layers, "rank", 0)
        g, w = got.detach().float(), want.float()
        if g.shape != w.shape:
            seen["bad"] += 1
            logger.warning(
                "monokernel check: MiniMax-M3.1 draft, %d rows: hidden states %s, "
                "SGLang's %s; cache rows: %d of %d values differ%s",
                rows,
                tuple(g.shape),
                tuple(w.shape),
                cache,
                cached,
                f", {alone} rows not written, SGLang's kept" if alone else "",
            )
            logger.error(
                "monokernel check violation: rank %d, draft step %d of %d rows: hidden "
                "states %s, SGLang's %s",
                rank,
                seen["n"],
                rows,
                tuple(g.shape),
                tuple(w.shape),
            )
            return
        same = self._base_candidates(got.detach(), want)
        diff = _differing(got.detach(), want)
        finite = torch.isfinite(g) & torch.isfinite(w)
        odd = int((torch.isfinite(g) != torch.isfinite(w)).sum())
        g0, w0 = torch.where(finite, g, 0).double(), torch.where(finite, w, 0).double()
        size = float(w0.norm())
        rel = float((g0 - w0).norm() / w0.norm().clamp_min(1e-30))
        by_row = torch.nn.functional.cosine_similarity(g0, w0, dim=-1)
        # a row that is zero on both sides is the same row, not one at a right angle
        empty = (g0.abs().sum(-1) == 0) & (w0.abs().sum(-1) == 0)
        by_row = torch.where(empty, torch.ones_like(by_row), by_row)
        cos, worst = float(by_row.min()), int(by_row.argmin())
        seen["diff"] += diff
        seen["bad"] += diff > 0
        if same is not None:
            seen["rows"] += rows
            seen["same"] += same
        bad = diff > 0 or cache > 0
        if bad or (rank == 0 and (seen["n"] <= 5 or seen["n"] % 50 == 0)):
            log = logger.warning if bad else logger.info
            log(
                "monokernel check: rank %d, draft step %d of %d rows against SGLang's "
                "own forward: %d of %d values differ (hidden states of norm %.4g "
                "differ by %.4f (relative), smallest row cosine %.6f (request %d, "
                "position %d), %d values finite in one only); so far %d values in %d "
                "of %d steps; base candidates the same in %s of %d rows, so far %d of "
                "%d; cache rows: %d of %d values differ%s, so far %d",
                rank,
                seen["n"],
                rows,
                diff,
                got.numel(),
                size,
                rel,
                cos,
                worst // QPR,
                worst % QPR,
                odd,
                seen["diff"],
                seen["bad"],
                seen["n"],
                "?" if same is None else same,
                rows,
                seen["same"],
                seen["rows"],
                cache,
                cached,
                f", {alone} rows not written, SGLang's kept" if alone else "",
                seen["cache"],
            )
        if bad:
            # the line the other models' checks log for a value out of its bound
            logger.error(
                "monokernel check violation: rank %d, draft step %d of %d rows: %d of "
                "%d hidden-state values and %d of %d cache-row values differ from "
                "SGLang's own forward, bound 0",
                rank,
                seen["n"],
                rows,
                diff,
                got.numel(),
                cache,
                cached,
            )

    def _refusal(self, backend, rows, positions, forward_batch, input_embeds):
        """Why this step is SGLang's, or None. The launches read the window's slots
        from req_to_token themselves: they are the backend's own window rail exactly
        where its target-verify update takes the one-launch metadata
        (``TritonAttnBackend._update_target_verify_buffers``), whose conditions
        these are."""
        from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
        from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind

        r = self.layers
        if rows not in r.widths:
            return f"{rows} rows"
        if input_embeds is not None and not (
            input_embeds.dtype == torch.bfloat16
            and tuple(input_embeds.shape) == (rows, HIDDEN)
        ):
            return f"input_embeds {input_embeds.dtype} {tuple(input_embeds.shape)}"
        if not backend._use_dflash_draft_verify or backend.verify_reads_window_kv_only:
            return "the backend's draft verify takes another path"
        if backend.runner_ids.reads_are_translated:
            return "the backend translates read ids"
        if isinstance(backend.token_to_kv_pool, BaseSWAKVPool) or backend.dcp_size != 1:
            return "a sliding-window pool or DCP"
        windows = dict(backend.window_lengths)
        if windows != {IdSpaceKind.FULL.value: WINDOW_LEFT}:
            return f"window rails {windows}"
        spec_info = forward_batch.spec_info
        if spec_info is not None and spec_info.custom_mask is not None:
            return "a custom mask"
        why = r.step_refusal(
            rows,
            positions,
            backend.req_to_token,
            forward_batch.seq_lens,
            forward_batch.req_pool_indices,
            forward_batch.out_cache_loc,
        )
        return self._bind(backend) if why is None else why

    def _bind(self, backend):
        """The launches' tables on this step's KV pools and rotary caches: None once
        they hold them, else why they cannot. SGLang allocates the pools after the
        build and may replace a rotary cache, so every eager step looks; a table is
        the host's to write, so a capture only reads."""
        r, layers = self.layers, self.model.layers
        pools, tables = [], []
        for i, layer in enumerate(layers):
            a = layer.decoder_layer.self_attn
            descale = _kv_descale(a.attn)
            if descale != (1.0, 1.0):
                return f"draft layer {i} reads its KV with scales {descale}"
            kv = backend.kv_layers.read(a.attn.layer_id)
            pools.append((kv.key(), kv.value()))
            tables.append(a.rotary_emb.cos_sin_cache)
        # the same tensors as bound: an address alone may be another tensor's by now
        fresh = all(
            (r.bound(1 + i, "k_cache"), r.held(1 + i, "k_cache")) == _at(k)
            and (r.bound(1 + i, "v_cache"), r.held(1 + i, "v_cache")) == _at(v)
            and (r.bound(i, "rope"), r.held(i, "rope")) == _at(tables[i])
            for i, (k, v) in enumerate(pools)
        )
        if fresh:
            return None
        if torch.cuda.is_current_stream_capturing():
            return "the KV pools or a rotary cache moved since the tables were bound"
        device = self.model.norm.weight.device
        for i, (k, v) in enumerate(pools):
            why = r.pool_refusal(k, v)
            if why is None and (k.device != device or v.device != device):
                why = f"a pool on {k.device}"
            if why is not None:
                return f"draft layer {i}: {why}"
            t = tables[i]
            if not (
                t.device == device and t.is_contiguous() and t.dtype == torch.float32
            ):
                return f"draft layer {i}: the rotary cache is {t.dtype} on {t.device}"
        self.bind(pools)
        return None

    def bind(self, pools=None) -> None:
        """Fill the launches' tables from SGLang's tensors: the weights at the build,
        and with ``pools`` ((K, V) of each layer) a step's caches too."""
        from sgl_amd_mono.minimax_m31.gfx942.stages.mlp import swiglu_table

        m, r = self.model, self.layers
        if self._sig is None:
            self._sig = swiglu_table(m.norm.weight.device)
        dls = [layer.decoder_layer for layer in m.layers]
        r.bind(0, _front(dls[0]))
        for i, dl in enumerate(dls):
            a, mlp = dl.self_attn, dl.mlp
            row = dict(
                wo=a.o_proj.weight,
                wos=a.o_proj.weight_scale_inv,
                norm_w=dl.post_attention_layernorm.weight,
                w_gu=mlp.gate_up_proj.weight,
                s_gu=mlp.gate_up_proj.weight_scale_inv,
                w_dn=mlp.down_proj.weight,
                s_dn=mlp.down_proj.weight_scale_inv,
                sig=self._sig,
            )
            row.update(
                _front(dls[i + 1]) if i + 1 < len(dls) else dict(norm2_w=m.norm.weight)
            )
            if pools is not None:
                row.update(k_cache=pools[i][0], v_cache=pools[i][1])
            r.bind(1 + i, row)
        if pools is not None:
            self._pools = list(pools)
            self._slots = min(int(k.shape[0]) for k, _ in pools)
        self._max_pos = min(
            int(dl.self_attn.rotary_emb.cos_sin_cache.shape[0]) for dl in dls
        )

    # ------------------------------------------------------------ the KV write
    def write_target_hidden_kv(self, orig, **kw):
        """``write_target_hidden_kv`` of a verify step's committed rows on the KV write
        launch; any other call, and every call once a rank's launch disagreed with
        SGLang's ops, is SGLang's (``orig``). In check mode an eager write is also
        held to SGLang's ops on the same call (``_kv_stock``, ``_kv_compare``)."""
        hidden, pool = kw.get("target_hidden"), kw.get("pool")
        loc2d, commit = kw.get("cache_loc_2d"), kw.get("commit_lens")
        positions = kw.get("positions")
        r = self.runner
        if (
            self._kv_ok is False
            or kw.get("ctx_kv") is not None
            or kw.get("target_hidden_is_projected")
            or loc2d is None
            or commit is None
            or hidden is None
            or hidden.shape[0] not in r._kv
            or tuple(loc2d.shape) != (hidden.shape[0] // 8, 8)
            or not _is(positions, torch.int64, hidden.shape[0])
            or not (loc2d.dtype == torch.int64 and loc2d.is_contiguous())
            or not _is(commit, torch.int32, loc2d.shape[0])
            or (self._kv_ok is None and torch.cuda.is_current_stream_capturing())
        ):
            return orig(**kw)
        m = self.model
        if self._kv_ok is None or pool is not self._kv_pool:
            self._kv_ok = self._kv_agrees(pool)
            self._kv_pool = pool
            if not self._kv_ok:
                return orig(**kw)
        table = m.layers[0].decoder_layer.self_attn.rotary_emb.cos_sin_cache
        x = m._fc_gatherer(m.fc(hidden)[0])
        if not _is(x, torch.bfloat16, hidden.shape[0], HIDDEN):
            x = x.to(torch.bfloat16).contiguous()
        named = None
        if self.check and not torch.cuda.is_current_stream_capturing():
            named = self._kv_stock(orig, kw, loc2d, commit)
        # SGLang replaces the cache when a position outgrows it: read it every call
        r.write_kv(
            x, m.hidden_norm.weight, table, positions, loc2d, commit, self._kv_slots
        )
        if named is not None:
            self._kv_compare(int(hidden.shape[0]), *named)

    def _kv_stock(self, orig, kw, loc2d, commit):
        """SGLang's own ops of a KV write the launch is about to do: (the pool rows
        the call commits, the bytes the ops left in them, a (K, V) a layer), or None
        with a warning for rows that cannot be compared. The rows are then filled
        with other bytes: a launch that leaves a row alone leaves those. A failure
        of SGLang's ops is the write's: they gather across the ranks, and a rank
        that went on without them would leave the others waiting in the next one's."""
        nth = torch.arange(loc2d.shape[1], device=loc2d.device)
        idx = loc2d[nth[None, :] < commit[:, None]]
        if not _rows_of(idx, self._kv_slots):
            logger.warning(
                "monokernel check: MiniMax-M3.1 draft KV write: a committed row is "
                "outside the pool's %d rows or named twice; this write is not "
                "compared",
                self._kv_slots,
            )
            return None
        orig(**kw)
        return idx, _scrambled([row[3:] for row in self._kv_rows], idx)

    def _kv_compare(self, rows: int, idx, want) -> None:
        """Hold the rows a KV write committed to the bytes SGLang's own ops left in
        them: the count of values that differ, logged for the first writes and then
        every 50th on rank 0, and as a warning on every rank for a write where any
        does; a row the launch left alone gets SGLang's bytes back. The line gives
        the rows' norm: zero for a write that committed nothing or all-zero hidden
        states, whose count holds nothing."""
        diff, total, square, alone = _rows_differing(
            [row[3:] for row in self._kv_rows], idx, want
        )
        seen = self._kv_checked
        seen["n"] += 1
        seen["diff"] += diff
        seen["bad"] += diff > 0
        rank = getattr(self.layers, "rank", 0)
        if diff or (rank == 0 and (seen["n"] <= 5 or seen["n"] % 50 == 0)):
            log = logger.warning if diff else logger.info
            log(
                "monokernel check: rank %d, draft KV write %d of %d rows, %d committed, "
                "against SGLang's own ops: %d of %d values differ (rows of norm %.4g)%s; "
                "so far %d values in %d of %d writes",
                rank,
                seen["n"],
                rows,
                int(idx.numel()),
                diff,
                total,
                square**0.5,
                f", {alone} rows not written, SGLang's kept" if alone else "",
                seen["diff"],
                seen["bad"],
                seen["n"],
            )
        if diff:
            # the line the other models' checks log for a value out of its bound
            logger.error(
                "monokernel check violation: rank %d, draft KV write %d of %d rows: %d "
                "of %d values of the committed rows differ from SGLang's own ops, "
                "bound 0",
                rank,
                seen["n"],
                rows,
                diff,
                total,
            )

    def _kv_agrees(self, pool) -> bool:
        """Whether the KV write launch writes this model's rows as SGLang's ops do,
        on every rank: both on random rows of every built width, into scratch pool
        rows. Binds the launch to ``pool`` when it does."""
        import torch.distributed as dist
        from sglang.srt.runtime_context import get_parallel

        try:
            rows, why = _layer_rows(self.model, pool)
            if why is None:
                why = self._kv_disagrees(rows)
        except Exception as e:  # noqa: BLE001 (a kernel that does not run)
            rows, why = None, f"{type(e).__name__}: {e}"
        ok = torch.tensor([int(why is None)], dtype=torch.int32)
        group = get_parallel().tp_group
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group.cpu_group)
        agreed = bool(ok.item())
        if why is None and not agreed:
            why = "another rank disagrees"
        logger.info(KV_LINE, KV_LAUNCH if agreed else KV_STOCK % why)
        self._kv_rows = rows if agreed else None
        if agreed:
            self.runner.bind_layers(rows)
            # every layer's pool holds the rows the launch may write
            self._kv_slots = min(int(row[3].shape[0]) for row in rows)
        return agreed

    def _kv_disagrees(self, rows) -> str | None:
        m, r = self.model, self.runner
        dev = m.hidden_norm.weight.device
        g = torch.Generator(device=dev).manual_seed(11)
        a0 = m.layers[0].decoder_layer.self_attn
        table = a0.rotary_emb.cos_sin_cache
        for n in sorted(r._kv):
            x = torch.randn(n, HIDDEN, generator=g, device=dev).mul_(3).bfloat16()
            pos = torch.randint(0, table.shape[0], (n,), generator=g, device=dev)
            commit = torch.randint(0, 9, (n // 8,), generator=g, device=dev).int()
            loc = torch.randperm(n, generator=g, device=dev).view(n // 8, 8)
            live = (torch.arange(8, device=dev)[None, :] < commit[:, None]).reshape(-1)
            got = [
                (
                    torch.zeros(n, 1, HEAD_DIM, dtype=torch.bfloat16, device=dev),
                    torch.zeros(n, 1, HEAD_DIM, dtype=torch.bfloat16, device=dev),
                )
                for _ in rows
            ]
            r.bind_layers(
                [(w, ws, kn, gk, gv) for (w, ws, kn, _, _), (gk, gv) in zip(rows, got)]
            )
            r.write_kv(x, m.hidden_norm.weight, table, pos, loc, commit, n)
            ctx = m.hidden_norm(x)
            for i, layer in enumerate(m.layers):
                a = layer.decoder_layer.self_attn
                k, v = a.kv_proj_only(ctx)
                k = a.apply_k_rope(pos, a.apply_k_norm(k))
                want_k = torch.zeros_like(got[i][0])
                want_v = torch.zeros_like(got[i][1])
                want_k[loc.reshape(-1)[live]] = k.reshape(n, 1, HEAD_DIM)[live]
                want_v[loc.reshape(-1)[live]] = v.reshape(n, 1, HEAD_DIM)[live]
                pairs = (("K", want_k, got[i][0]), ("V", want_v, got[i][1]))
                for name, w_, g_ in pairs:
                    bad = int((w_.view(torch.int16) != g_.view(torch.int16)).sum())
                    if bad:
                        return f"{n} rows, layer {i}: {bad} bf16 of {name} differ"
        return None


def _build(model, hf_config, ctx) -> _Draft:
    from sglang.srt.runtime_context import get_parallel

    from sgl_amd_mono.common.arch import ARCH, GFX942
    from sgl_amd_mono.minimax_m31.gfx942.draft_runner import (
        DraftLayerRunner,
        DraftRunner,
        peer_buffer,
    )

    assert GFX942, f"the MiniMax-M3.1 draft launches are built for gfx942, not {ARCH}"
    p = get_parallel()
    device = model.norm.weight.device
    widths = tuple(ctx.widths)
    # SGLang's own forward: the binding installs the routed one after the build
    stock = model.forward
    group = p.tp_group.cpu_group if p.tp_size > 1 else None
    peer = peer_buffer(p.tp_size, p.tp_rank, group, device)
    layers = DraftLayerRunner(
        p.tp_size,
        p.tp_rank,
        peer.local,
        peer.addresses,
        device,
        widths=widths,
        deadline_s=ctx.deadline_s,
        sym_bytes=peer.bytes.numel(),
    )
    layers.warm()
    runner = DraftRunner(device, widths, ctx.deadline_s)
    attns = [layer.decoder_layer.self_attn for layer in model.layers]
    runner.warm(
        [
            (a.qkv_proj.weight, a.qkv_proj.weight_scale_inv, a.k_norm.weight)
            for a in attns
        ],
        model.hidden_norm.weight,
    )
    built = _Draft(model, stock, layers, runner, held=(peer,))
    built.bind()
    # the DSpark worker calls the model's write_target_hidden_kv with keywords
    orig = model.write_target_hidden_kv
    model.write_target_hidden_kv = functools.partial(built.write_target_hidden_kv, orig)
    budgets = {**layers.budget, **runner.budget}
    logger.info(
        "monokernel: MiniMax-M3.1 DSpark draft attached: rank %d of %d, rows %s; "
        "budgets (LDS bytes, registers) %s",
        p.tp_rank,
        p.tp_size,
        list(widths),
        {name: (b["lds_bytes"], b["registers"]) for name, b in budgets.items()},
    )
    return built


# Every stage of a layer launch, the window attention among them, and the KV write
# are SGLang's bytes for the same inputs.
NUMERICS = Numerics(
    NumericsKind.BITWISE,
    {
        "window.attn_out.max_abs": 0.0,
        "layer.stages.max_abs": 0.0,
        "kv_write.pool.max_abs": 0.0,
    },
)

SPEC = MonoSpec(
    name="minimax_m31_dspark_draft_gfx942",
    devices={
        "gfx942": DeviceLimits(widths=WIDTHS, tp_sizes=(TP,), resident_blocks=BLOCKS)
    },
    features=frozenset({Feature.SPECULATIVE_DECODING}),
    # the launcher checks the target's requirements; the draft's backend is its own
    requires=Requirements(attention_backends=frozenset({"triton"})),
    numerics=NUMERICS,
    model_disable_reasons=_model_disable_reasons,
    build=_build,
    api_version=1,  # SGLang's MONOKERNEL_API_VERSION
    tokens_per_request=_tokens_per_request,
)
