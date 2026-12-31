# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
# Adapted from ROCm/aiter#6173 at 56d6390def (Apache-2.0):
# aiter/ops/flydsl/kernels/glm5_mono/glm/op.py
"""Host side of the GLM-5.3 launches: one runtime per (width, kind), shared by
every covered layer of that kind in a step, and one op per layer holding its
weights. The layer kinds are the MoE layers that run the indexer and those that
reuse the previous top-k, and the dense layers (from the step's tokens for the
first); the tail (final norm, LM head, logits) is one more runtime and op. The NextN
(MTP draft) layer runs the MoE kinds from its entry (``eh``), and the tail with its
own norm."""

from __future__ import annotations

from functools import partial
from typing import Optional

import msgspec
import torch

from sgl_amd_mono.common.cache import ensure_writable_flydsl_cache
from sgl_amd_mono.common.precompile import compile_only

from .config import GLM5_GLOBAL_HEADS, GLM5_GLOBAL_INTER, HIDDEN, KV_LORA, PE_DIM
from .layout import (
    EH_ARGS,
    HEAD_TILE,
    INDEX_DIM,
    l2_layout,
    layout,
    sparse_keys_per_task,
)

TOPK = 2048
# SGLang's DSA index cache: 64-token pages of FP8 keys (16 x 16 tiles), then one
# f32 scale per token
INDEX_PAGE_TOKENS = 64
INDEX_PAGE_BYTES = INDEX_PAGE_TOKENS * (INDEX_DIM + 4)
KV_ROW = KV_LORA + PE_DIM


class Glm53Build(msgspec.Struct, frozen=True):
    """One compiled launch: the row width, TP size, the kind's layers per step,
    whether it runs the indexer (scoring up to ``index_max_seq`` keys a row),
    whether SGLang's FP8 weights are in AITER's (16, 16) layout, whether the MLA
    cache holds E4M3 (``kv_fp8``), and the guard's test fault injection. ``dense``:
    a dense MLP of that many expert-shaped slices instead of the MoE; ``tokens``:
    the layer starts from the step's tokens and ``vocab_rows`` embedding rows a
    rank; ``eh``: the layer starts from the NextN entry, eh_proj(enorm(e) |
    hnorm(h)); ``head``: the tail, on ``vocab_rows`` LM-head rows a rank;
    ``mxfp4``: the MoE and dense MLPs are MXFP4, not block FP8; ``native_fp4``:
    their rows as MXFP8 on the FP4 MFMA in ATOM's layout (GLM-5.2's checkpoint),
    else the rows are MXFP4 too (``act_fp4``); ``mxfp8``: the experts are MXFP8 in AITER's
    layout and their rows MXFP8; ``window``: a second pass's layer, which
    also attends up to that many keys of its own bank (``Glm53Caches.prefix``);
    ``rope_rows``: ``launch`` gets the rows' own rotary factors, not the tables;
    ``shared_terms``: the MXFP4 tensors whose sum the shared expert's weights are,
    experts 256 on;
    ``share_reads``: at 4 rows, an expert's weights are read once for every row that
    picked it, as above 4. The kernel's options that leave every value as it is and make
    a launch faster at some widths (its docstring says how): ``lean``, ``l2_handoff``,
    ``l2_values``, ``predict``, ``down_ahead``, ``early_down``, ``two_shot``."""

    rows: int
    tp: int
    launches_per_step: int
    with_indexer: bool
    index_max_seq: int
    fp8_shuffled: bool
    kv_fp8: bool = False
    fault_site: int = 0
    fault_after: int = 0
    stop: bool = True
    dense: int = 0
    tokens: bool = False
    head: bool = False
    vocab_rows: int = 0
    eh: bool = False
    mxfp4: bool = False
    native_fp4: bool = False
    mxfp8: bool = False
    window: int = 0
    rope_rows: bool = False
    shared_terms: int = 1
    share_reads: bool = False
    l2_handoff: bool = False
    l2_values: bool = False
    early_down: int = 0
    down_ahead: int = 0
    lean: bool = False
    two_shot: bool = False
    predict: int = 0

    @property
    def native_mx(self) -> bool:
        """The experts' rows are MXFP8 (the kernel's ``native_fp4_mfma`` form)."""
        return self.mxfp8 or (self.mxfp4 and self.native_fp4)

    @property
    def heads(self) -> int:
        return GLM5_GLOBAL_HEADS // self.tp

    @property
    def inter(self) -> int:
        return GLM5_GLOBAL_INTER // self.tp

    @property
    def eh_tiles(self) -> int:
        """The NextN entry's 16-column tiles of x a rank computes."""
        return HIDDEN // self.tp // HEAD_TILE if self.eh else 0


class Glm53Weights(msgspec.Struct, frozen=True):
    """One layer's tensors as the kernel reads them. Every FP8 weight carries f32
    block scales, 128 x 128 (W_UK's 128 x 64). q_a | kv_a, q_b, o_proj, the indexer's wq_b and wk and
    the experts are SGLang's tensors (``Glm53Build.fp8_shuffled``); W_UK, W_UV,
    the router and the indexer's weights_proj are packed copies, the k LayerNorm
    weight and bias f32 copies. ``index``: an indexer layer's pointer table.
    ``dense``: a dense layer's MLP as that many expert-shaped slices (copies) in the
    expert tensors, its router tensors unread; a tokens layer's ``w_r`` is this
    rank's embedding rows. ``mxfp4``: the experts (or the dense slices) are MXFP4
    E2M1 bytes in AITER's (16, 16) layout with ``e8m0_shuffle`` E8M0 codes. ``mxfp8``: the
    experts are MXFP8, E4M3 with an E8M0 a 32 values, gate and up in turn by 16 rows as
    AITER takes them (its ``shuffle_weight_a16w4``)."""

    g_in: torch.Tensor
    g_q: torch.Tensor
    g_kv: torch.Tensor
    g_post: torch.Tensor
    w_qkv_a: torch.Tensor
    s_qkv_a: torch.Tensor
    w_q_b: torch.Tensor
    s_q_b: torch.Tensor
    w_uk: torch.Tensor
    s_uk: torch.Tensor
    w_uv: torch.Tensor
    s_uv: torch.Tensor
    w_o: torch.Tensor
    s_o: torch.Tensor
    w_r: torch.Tensor
    bias: torch.Tensor
    w_ug: torch.Tensor
    s_ug: torch.Tensor
    w_dn: torch.Tensor
    s_dn: torch.Tensor
    shuffled: bool
    index: Optional[torch.Tensor] = None
    keep: tuple = ()
    dense: int = 0
    mxfp4: bool = False
    mxfp8: bool = False


class Glm53Caches(msgspec.Struct, frozen=True):
    """One layer's SGLang caches: the MLA cache [slots, 576] (latent, then rope),
    bf16 or, as SGLang's HIP DSA backends keep it, E4M3 without scales, and, on a
    layer that runs the indexer, the uint8 index cache [pages, 64, 132]. ``prefix``, on a
    second pass's layer: the first pass's MLA cache, which the top-k's slots are of; ``kv``
    is then the second pass's own."""

    kv: torch.Tensor
    idx: Optional[torch.Tensor] = None
    prefix: Optional[torch.Tensor] = None


class Glm53EhWeights(msgspec.Struct, frozen=True):
    """The NextN entry's tensors, SGLang's in place: this rank's rows of eh_proj (bf16
    [HIDDEN / tp, 2 * HIDDEN], a row view), the enorm and hnorm weights and, for a
    launch from the tokens, this rank's embedding rows."""

    w_eh: torch.Tensor
    g_e: torch.Tensor
    g_h: torch.Tensor
    emb: Optional[torch.Tensor] = None


class Glm53Step(msgspec.Struct, frozen=True):
    """A step's rows for every launch of one width (the spec's ``_Built._step`` fills them):
    int64 positions and MLA slots (-1: a pad row), int32 ``indptr`` [W + 1] (row
    s attends keys indptr[s] ..< indptr[s + 1]), int32 request rows of
    ``page_table`` (SGLang's int32 64-token page table), and the int32 top-k
    buffer the indexer layers write and the others read. ``window``, on a second pass's
    step (whose ``slots`` are its own bank's): int32 [W, window + 1], a row's slots of that
    bank, its own row's included, then their count."""

    positions: torch.Tensor
    slots: torch.Tensor
    indptr: torch.Tensor
    req_ids: torch.Tensor
    page_table: torch.Tensor
    topk: torch.Tensor
    window: Optional[torch.Tensor] = None


class Glm53Epochs:
    """The guard blocks of several runtimes in one tensor, so that one launch
    advances all their step epochs (``advance``)."""

    def __init__(self, n: int, device: torch.device):
        from sgl_amd_mono.common import guard

        self.blocks = torch.zeros(
            n, guard.GUARD_WORDS, dtype=torch.int32, device=device
        )
        self.used = 0

    def take(self) -> torch.Tensor:
        block = self.blocks[self.used]
        self.used += 1
        return block

    def advance(self) -> None:
        self.blocks[: self.used, 0].add_(1)


class Glm53Runtime:
    """The compiled launch for one (width, kind) plus the state its layers share:
    scratch mailboxes, the symmetric peer buffer, and the guard block, whose word 0
    is the step epoch (``advance_step``, or the ``Glm53Epochs`` it is taken from)."""

    def __init__(
        self,
        key: Glm53Build,
        rank: int,
        group,
        device: torch.device,
        epochs: Optional[Glm53Epochs] = None,
    ):
        from sgl_amd_mono.common import guard
        from sgl_amd_mono.common.peer import PeerBuffer
        from sgl_amd_mono.common.precompile import run_compiled

        from .kernel import build_glm5_monokernel

        ensure_writable_flydsl_cache()
        self.key, self.width, self.rank = key, key.rows, rank
        self.kv_dtype = torch.float8_e4m3fn if key.kv_fp8 else torch.bfloat16
        self.sc, self.sy = layout(
            key.rows,
            key.heads,
            key.tp,
            TOPK + key.window,
            key.with_indexer,
            key.index_max_seq,
            inter=key.inter,
            output_heads=key.heads,
            tokens=key.tokens,
            head_vocab=key.vocab_rows * key.tp if key.head else 0,
            eh_tiles=key.eh_tiles,
            native_fp4_mfma=key.native_mx,
            act_fp4=key.mxfp4 and not key.native_fp4,
            predict=key.predict,
        )
        self.launch = build_glm5_monokernel(
            key.rows,
            key.heads,
            key.tp,
            TOPK,
            launches_per_step=key.launches_per_step,
            with_indexer=key.with_indexer,
            index_max_seq=key.index_max_seq,
            attention_weight="fp8_block128",
            kv_cache_layout="atom",
            kv_cache_dtype="fp8" if key.kv_fp8 else "bf16",
            inter=key.inter,
            output_heads=key.heads,
            uv_scale_rows=128,
            # the other layers read the top-k buffer, not the index cache
            index_paged=key.with_indexer,
            index_block_size=INDEX_PAGE_TOKENS,
            index_block_bytes=INDEX_PAGE_BYTES,
            index_shuffled=key.with_indexer,
            fp8_shuffled=key.fp8_shuffled,
            fault_site=key.fault_site,
            fault_after=key.fault_after,
            stop=key.stop,
            dense_experts=key.dense,
            tokens=key.tokens,
            vocab_rows=key.vocab_rows,
            tail=key.head,
            eh_entry=key.eh,
            expert_mxfp4=key.mxfp4 or key.mxfp8,
            atom_experts=key.native_mx,
            native_fp4_mfma=key.native_mx,
            native_fp8=key.mxfp8,
            act_fp4=key.mxfp4 and not key.native_fp4,
            window=key.window,
            rope_rows=key.rope_rows,
            shared_terms=key.shared_terms,
            share_reads=key.share_reads,
            l2_handoff=key.l2_handoff,
            l2_values=key.l2_values,
            early_down=key.early_down,
            down_ahead=key.down_ahead,
            lean=key.lean,
            two_shot=key.two_shot,
            predict=key.predict,
        )
        self.dispatch = partial(run_compiled, self.launch)
        self.peer = PeerBuffer(self.sy["_bytes"], group, rank, key.tp, device)
        self.peer.bytes.zero_()
        # the hand-off mailboxes, uncached as the peer buffer is: a line is read at its
        # home memory, not through the producer's L2. The tail has none, and its
        # buffer still needs an address (an uncached allocation of 0 bytes has none)
        self._scratch = PeerBuffer(max(self.sc["_bytes"], 256), group, rank, 1, device)
        self.scratch = self._scratch.bytes
        # every rank's peer buffer, then the cached hand-off memory
        self.peers = self.peer.addresses
        if key.l2_handoff or key.lean or key.l2_values:
            keys = sparse_keys_per_task(key.rows, key.heads)
            splits = (TOPK + key.window) // keys if key.lean else 0
            part = l2_layout(key.rows, key.heads, key.inter, splits)["_bytes"]
            self.l2 = torch.zeros(part, dtype=torch.uint8, device=device)
            self.peers = torch.cat(
                (self.peers, self.peers.new_tensor([self.l2.data_ptr()]))
            )
        self.epoch = (
            torch.zeros(guard.GUARD_WORDS, dtype=torch.int32, device=device)
            if epochs is None
            else epochs.take()
        )
        # two outputs, by layer parity: a layer never writes what it reads; the
        # tail's: the gathered f32 logits and the final norm's rows
        if key.head:
            vocab = key.vocab_rows * key.tp
            self.outs = [
                torch.empty(key.rows, vocab, dtype=torch.float32, device=device),
                torch.empty(key.rows, HIDDEN, dtype=torch.bfloat16, device=device),
            ]
        else:
            self.outs = [
                torch.empty(key.rows, HIDDEN, dtype=torch.bfloat16, device=device)
                for _ in range(2)
            ]

    def set_deadline(self, seconds: float) -> None:
        """Every wait's deadline (below the server's watchdog timeout)."""
        from sgl_amd_mono.common import guard

        ticks = guard.deadline_ticks(seconds)
        lo = ticks & 0xFFFFFFFF
        self.epoch[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
        self.epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32

    def precompile(self) -> None:
        compile_only(self.launch)

    def advance_step(self) -> None:
        self.epoch[:1].add_(1)

    def close(self) -> None:
        self.scratch = None
        self._scratch.close()
        self.peer.close()


def _check(name: str, t: torch.Tensor, shape: tuple, dtype: torch.dtype) -> None:
    if tuple(t.shape) != shape or t.dtype != dtype or not t.is_contiguous():
        raise ValueError(
            f"GLM-5.3 monokernel needs {name} as contiguous {dtype} {shape}, "
            f"got {t.dtype} {tuple(t.shape)}"
        )


class Glm53LayerOp:
    """One covered layer: its weights and its ordinal among its kind's layers; on an
    ``eh`` runtime also the NextN entry's weights."""

    def __init__(
        self,
        runtime: Glm53Runtime,
        weights: Glm53Weights,
        layer: int,
        eh: Optional[Glm53EhWeights] = None,
    ):
        key = runtime.key
        if (weights.index is not None) != key.with_indexer:
            raise ValueError("an indexer runtime needs indexer weights, and only it")
        if weights.dense != key.dense:
            raise ValueError(
                f"weights of {weights.dense} dense slices on a runtime of {key.dense}"
            )
        if weights.mxfp4 != key.mxfp4:
            raise ValueError(
                f"weights with mxfp4={weights.mxfp4} on a runtime with mxfp4={key.mxfp4}"
            )
        if weights.shuffled != key.fp8_shuffled:
            raise ValueError(
                f"weights with shuffled={weights.shuffled} on a runtime with "
                f"fp8_shuffled={key.fp8_shuffled}"
            )
        if weights.mxfp8 != key.mxfp8:
            raise ValueError(
                f"weights with mxfp8={weights.mxfp8} on a runtime with mxfp8={key.mxfp8}"
            )
        if (eh is not None) != key.eh:
            raise ValueError(
                "a NextN entry runtime needs the entry's weights, and only it"
            )
        self.rt, self.w, self.layer = runtime, weights, layer
        # the pointer table: an indexer layer's; a NextN layer's own copy with the
        # entry's tensors at EH_ARGS
        self.index = weights.index
        if eh is not None:
            rows = HIDDEN // key.tp
            _check("eh_proj rows", eh.w_eh, (rows, 2 * HIDDEN), torch.bfloat16)
            _check("enorm", eh.g_e, (HIDDEN,), torch.bfloat16)
            _check("hnorm", eh.g_h, (HIDDEN,), torch.bfloat16)
            if key.tokens:
                _check("embedding", eh.emb, (key.vocab_rows, HIDDEN), torch.bfloat16)
            device = weights.g_in.device
            self.index = torch.zeros(max(EH_ARGS) + 1, dtype=torch.int64, device=device)
            if weights.index is not None:
                self.index[: weights.index.numel()] = weights.index
            for i, t in zip(EH_ARGS, (eh.w_eh, eh.g_e, eh.g_h, eh.emb)):
                if t is not None:
                    self.index[i] = t.data_ptr()

    def launch(
        self,
        h: torch.Tensor,
        caches: Glm53Caches,
        cos: torch.Tensor,
        sin: torch.Tensor,
        step: Glm53Step,
        h_prev: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """The previous layer's hidden stream ``h`` [W, HIDDEN] in (a tokens layer:
        the step's token ids, int32 [W], -1 a pad row; a NextN layer: the e rows ``h``,
        or the token ids, and the h rows ``h_prev``, bf16 [rows <= W, HIDDEN], whose
        pad rows are not read); this layer's out (its input plus its attention and
        MLP)."""
        x_out = self.rt.outs[self.layer % 2]
        self.rt.dispatch(
            *self.arguments(h, caches, cos, sin, step, h_prev, x_out),
            torch.cuda.current_stream(),
        )
        return x_out

    def arguments(self, h, caches, cos, sin, step, h_prev, x_out) -> tuple:
        """The launch's arguments but its stream, checked."""
        rt, w, W = self.rt, self.w, self.rt.width
        if rt.key.tokens:
            _check("token ids", h, (W,), torch.int32)
        elif not rt.key.eh:
            _check("h", h, (W, HIDDEN), torch.bfloat16)
        if rt.key.eh:
            n = h_prev.shape[0] if h_prev is not None and h_prev.dim() == 2 else 0
            if not 1 <= n <= W:
                raise ValueError(f"needs 1 to {W} h rows, got {n}")
            _check("h rows", h_prev, (n, HIDDEN), torch.bfloat16)
            if not rt.key.tokens:
                _check("e rows", h, (n, HIDDEN), torch.bfloat16)
        _check("positions", step.positions, (W,), torch.int64)
        _check("slots", step.slots, (W,), torch.int64)
        _check("indptr", step.indptr, (W + 1,), torch.int32)
        _check("req_ids", step.req_ids, (W,), torch.int32)
        if step.topk.dtype != torch.int32 or step.topk.numel() < W * TOPK:
            raise ValueError("needs an int32 top-k buffer of W x 2048 entries")
        pt = step.page_table
        if pt.dtype != torch.int32 or pt.dim() != 2 or pt.stride(1) != 1:
            raise ValueError("needs an int32 page table with contiguous rows")
        kv, idx = caches.kv, caches.idx
        if kv.dtype != rt.kv_dtype or kv.dim() != 2 or kv.stride() != (KV_ROW, 1):
            raise ValueError(f"needs the MLA cache as {rt.kv_dtype} [slots, {KV_ROW}]")
        if rt.key.with_indexer and (
            idx is None
            or idx.dtype != torch.uint8
            or tuple(idx.shape[1:]) != (INDEX_PAGE_TOKENS, INDEX_DIM + 4)
            or not idx.is_contiguous()
        ):
            raise ValueError(
                f"needs the index cache as uint8 [pages, {INDEX_PAGE_TOKENS}, "
                f"{INDEX_DIM + 4}]"
            )
        prefix, keys = kv, step.topk
        if rt.key.window:
            prefix, keys = caches.prefix, step.window
            if (
                prefix is None
                or prefix.dtype != rt.kv_dtype
                or prefix.dim() != 2
                or prefix.stride() != (KV_ROW, 1)
            ):
                raise ValueError(
                    f"needs the first pass's MLA cache as {rt.kv_dtype} [slots, {KV_ROW}]"
                )
            _check("window", keys, (W, rt.key.window + 1), torch.int32)
        if rt.key.rope_rows:
            _check("cos rows", cos, (W, PE_DIM // 2), torch.bfloat16)
            _check("sin rows", sin, (W, PE_DIM // 2), torch.bfloat16)
        p = lambda t: t.data_ptr()  # noqa: E731
        return (
            p(h),
            p(x_out),
            # a NextN layer reads its h rows where the others read nothing
            p(h_prev) if rt.key.eh else p(step.positions),
            p(step.positions),
            p(step.slots),
            p(step.indptr),
            p(kv),
            p(prefix),
            p(idx) if rt.key.with_indexer else p(step.topk),
            p(cos),
            p(sin),
            p(w.g_in),
            p(w.g_q),
            p(w.g_kv),
            p(w.g_post),
            p(w.w_qkv_a),
            p(w.s_qkv_a),
            p(w.w_q_b),
            p(w.s_q_b),
            p(w.w_uk),
            p(w.s_uk),
            p(w.w_uv),
            p(w.s_uv),
            p(w.w_o),
            p(w.s_o),
            p(w.w_r),
            p(w.bias),
            p(w.w_ug),
            p(w.s_ug),
            p(w.w_dn),
            p(w.s_dn),
            p(rt.scratch),
            rt.peer.local,
            p(rt.peers),
            p(self.index) if self.index is not None else 0,
            p(rt.epoch),
            p(pt),
            p(step.req_ids),
            p(keys),
            rt.rank,
            self.layer,
            pt.stride(0),
        )


class Glm53HeadWeights(msgspec.Struct, frozen=True):
    """The tail's tensors, SGLang's in place: the final norm's weight and this
    rank's rows of the LM head (bf16 [vocab_rows, HIDDEN])."""

    g_norm: torch.Tensor
    w_head: torch.Tensor


class Glm53HeadOp:
    """The tail on its runtime (``Glm53Build.head``)."""

    def __init__(self, runtime: Glm53Runtime, weights: Glm53HeadWeights):
        key = runtime.key
        if not key.head:
            raise ValueError("a tail op needs a head runtime")
        _check("final norm", weights.g_norm, (HIDDEN,), torch.bfloat16)
        _check("LM head", weights.w_head, (key.vocab_rows, HIDDEN), torch.bfloat16)
        self.rt, self.w = runtime, weights

    def launch(self, x: torch.Tensor):
        """The last layer's rows ``x`` [W, HIDDEN] in; the gathered logits (f32 [W,
        vocab]) and the final norm's rows (bf16 [W, HIDDEN]) out."""
        rt, w, W = self.rt, self.w, self.rt.width
        _check("x", x, (W, HIDDEN), torch.bfloat16)
        logits, normed = rt.outs
        p = lambda t: t.data_ptr()  # noqa: E731
        z = p(x)  # the arguments the tail does not read
        rt.dispatch(
            p(x),
            p(logits),
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            p(w.g_norm),
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            p(normed),
            z,
            p(w.w_head),
            z,
            z,
            z,
            z,
            z,
            p(rt.scratch),
            rt.peer.local,
            p(rt.peers),
            0,
            p(rt.epoch),
            z,
            z,
            z,
            rt.rank,
            0,
            0,
            torch.cuda.current_stream(),
        )
        return logits, normed
