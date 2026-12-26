# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vllm-project/vllm at ca328e297b (Apache-2.0):
# vllm/models/glm5next/amd/ops/mono/ffn/op.py
# Adapted from sgl-project/sgl-amd-mono#268 at 53ef802e1f (Apache-2.0):
# sgl_amd_mono/glm53_flash/gfx950/runner.py (the experts' FP8 flag on a runtime)
"""Host side of the GLM-5.3-Flash layer launch on gfx942: one runtime per (width,
kind), shared by every covered layer of that kind in a step, and one op per layer
holding its weights; the tail launch's op.

What the kernel side decides, and this module only reads: the launcher's argument
order (``FlashLayerOp.launch``, ``FlashHeadOp.launch``), the scratch and peer-buffer
sizes (``build_flash_kernel``'s ``SC`` and ``SY``), the step-input table
(``layout.STEP_TAB``) and the build key (``kernel.FlashBuild``)."""

from __future__ import annotations

import os
from functools import partial
from pathlib import Path
from typing import Optional, Union

import msgspec
import torch

from sgl_amd_mono.common.precompile import compile_only

from .config import HC_MULT, HIDDEN, VOCAB
from .layout import ROW_WORDS, STEP_TAB


class FlashFfnWeights(msgspec.Struct, frozen=True):
    """One layer's MoE-side tensors as the kernel reads them, under expert parallel
    across the TP group: this card's ``experts`` whole routed experts (the global ids
    from ``first_expert``; a routed slot of another id is another card's), and
    ``*_sh_*``, its TP slice of the shared expert, a module apart from them. Every
    FP8 tensor is E4M3FNUZ in AITER's (16, 16) shuffle, gate rows, then up rows; its
    scales are f32 128 x 128 blocks, row-major, as SGLang doubled them."""

    w_r: torch.Tensor  # router [288, HIDDEN] bf16, packed in 16 x 64 MFMA tiles
    bias: torch.Tensor  # [288] f32
    w_ug: torch.Tensor  # routed gate | up [experts, 2 * inter, HIDDEN]
    s_ug: torch.Tensor  # [experts, 2 * inter / 128, HIDDEN / 128]
    w_dn: torch.Tensor  # routed down [experts, HIDDEN, inter]
    s_dn: torch.Tensor  # [experts, HIDDEN / 128, inter / 128]
    w_sh_ug: torch.Tensor  # shared gate | up [2 * shared_inter, HIDDEN]
    s_sh_ug: torch.Tensor
    w_sh_dn: torch.Tensor  # shared down [HIDDEN, shared_inter]
    s_sh_dn: torch.Tensor
    hc_fn: torch.Tensor  # [24, 4 * HIDDEN] f32: the FFN mHC
    hc_scale: torch.Tensor  # [3] f32
    hc_base: torch.Tensor  # [24] f32
    g_norm: torch.Tensor  # [HIDDEN] bf16: post_attention_layernorm
    # the shape ``weights.layer_weights`` bound, which the op checks against its
    # runtime's build key (0, as a kernel test's hand-built weights leave them: not
    # checked)
    experts: int = 0  # routed experts this card holds
    first_expert: int = 0  # the global id of its first: rank * experts
    inter: int = 0  # a routed expert's intermediate width (whole: 2048)
    shared_inter: int = 0  # the shared expert's on this card (2048 / TP)
    fp8: bool = True


class FlashDenseWeights(msgspec.Struct, frozen=True):
    """One dense layer's FFN tensors: the merged gate | up [2 I, HIDDEN] and down
    [HIDDEN, I], FP8 E4M3FNUZ with f32 128 x 128 block scales, row-major or in AITER's
    (16, 16) preshuffled layout (``shuffled``); the FFN mHC and its norm weight."""

    w_ug: torch.Tensor
    s_ug: torch.Tensor
    w_dn: torch.Tensor
    s_dn: torch.Tensor
    hc_fn: torch.Tensor
    hc_scale: torch.Tensor
    hc_base: torch.Tensor
    g_norm: torch.Tensor
    shuffled: bool = False


class FlashHeadWeights(msgspec.Struct, frozen=True):
    """The model's tail: the final RMSNorm weight [HIDDEN] bf16 and this rank's rows
    of the vocab-parallel LM head [VOCAB / TP, HIDDEN] bf16, row-major."""

    g_norm: torch.Tensor
    w_head: torch.Tensor


class FlashEmbedding(msgspec.Struct, frozen=True):
    """This rank's rows of the vocab-parallel input embedding [rows, HIDDEN] bf16,
    vocabulary ids ``start`` .. ``end``."""

    weight: torch.Tensor
    start: int
    end: int


class FlashKdaWeights(msgspec.Struct, frozen=True):
    """One KDA layer's attention-side tensors, every projection row-major bf16:
    ``w_in`` [3P + H + 2 * 128, HIDDEN] (q | k | v | beta | f_a | g_a), ``w_fb`` and
    ``w_gb`` [P, 128], ``w_o`` [HIDDEN, P]; ``conv_w`` [3P, 4], ``a_log`` [H],
    ``dt_bias`` [P] and ``w_on`` [128] f32."""

    hc_fn: torch.Tensor
    hc_scale: torch.Tensor
    hc_base: torch.Tensor
    g_norm: torch.Tensor
    w_in: torch.Tensor
    w_fb: torch.Tensor
    w_gb: torch.Tensor
    conv_w: torch.Tensor
    a_log: torch.Tensor
    dt_bias: torch.Tensor
    w_on: torch.Tensor
    w_o: torch.Tensor


class FlashKdaState(msgspec.Struct, frozen=True):
    """One KDA layer's decode state: bf16 conv state [slots, 3, 3P] and f32 (bf16
    with ``FlashBuild.state_bf16``) recurrent state [slots, H, 128 (v), 128 (k)],
    slot strides in elements. A verify launch also writes SGLang's verify scratch:
    the recurrent state [rows, steps, H, 128, 128], in the recurrent state's dtype,
    and the bf16 conv window [rows, steps, 3, 3P] after each draft token (a scratch
    row a request, its batch position)."""

    conv_state: torch.Tensor
    rec_state: torch.Tensor
    inter_rec: Optional[torch.Tensor] = None
    inter_conv: Optional[torch.Tensor] = None


# the KDA launch arguments: the attention-side mHC and KDA weights, the state
# and its indices and strides, the verify scratch and its strides
KDA_ARGS = 21


def ensure_writable_flydsl_cache() -> None:
    """Point FlyDSL at a writable cache (aiter sets a read-only one)."""
    cur = os.environ.get("FLYDSL_RUNTIME_CACHE_DIR")
    if cur and os.access(cur, os.W_OK):
        return
    path = Path.home() / ".flydsl" / "cache"
    path.mkdir(parents=True, exist_ok=True)
    os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = str(path)


class FlashRuntime:
    """The compiled launch for one (width, kind) plus the state its layers share:
    scratch mailboxes, the symmetric peer buffer, and the guard block, whose word 0
    is the step epoch (``advance_step``)."""

    def __init__(self, key, rank: int, group, device: torch.device):
        from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

        from sgl_amd_mono.common import guard
        from sgl_amd_mono.common.peer import PeerBuffer

        from .kernel import build_flash_kernel

        ensure_writable_flydsl_cache()
        self.key, self.width, self.rank = key, key.rows, rank
        # (kernel side) the launcher and its layouts: ``sc`` and ``sy`` size the
        # scratch and the peer buffer below. A launch that does not fit gfx942's
        # LDS or registers is refused here, at build
        self.launch, self.sc, self.sy = build_flash_kernel(key)
        self.dispatch = partial(_run_compiled, self.launch)
        self.peer = PeerBuffer(self.sy["_bytes"], group, rank, key.tp, device)
        self.peer.bytes.zero_()
        # the hand-off mailboxes, uncached as the peer buffer is: a line is read at its
        # home memory, not through the producer's L2
        self._scratch = PeerBuffer(self.sc["_bytes"], group, rank, 1, device)
        self.scratch = self._scratch.bytes
        self.epoch = torch.zeros(guard.GUARD_WORDS, dtype=torch.int32, device=device)
        # the tail's gathered logits; a layer's two output sets, by layer parity: a
        # layer never writes what it reads
        w = key.rows
        self.logits = (
            torch.empty(w, VOCAB, dtype=torch.float32, device=device)
            if key.head
            else None
        )
        self.outs = []
        if not key.head:
            self.outs = [
                (
                    torch.empty(w, HIDDEN, dtype=torch.bfloat16, device=device),
                    torch.empty(
                        w, HC_MULT, HIDDEN, dtype=torch.bfloat16, device=device
                    ),
                    torch.empty(w, HC_MULT, 1, dtype=torch.float32, device=device),
                    torch.empty(
                        w, HC_MULT, HC_MULT, dtype=torch.float32, device=device
                    ),
                )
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
        """Compile the launch (at build), and refuse one that would not stay resident
        on gfx942's compute units: its registers and stack are known only once it
        is compiled (the builder refuses its LDS)."""
        from .kernel import assert_resident

        compile_only(self.launch)
        assert_resident(self.launch)

    def advance_step(self) -> None:
        self.epoch[:1].add_(1)

    def close(self) -> None:
        self.scratch = None
        self._scratch.close()
        self.peer.close()


def _check(name: str, t: torch.Tensor, shape: tuple, dtype: torch.dtype) -> None:
    if tuple(t.shape) != shape or t.dtype != dtype or not t.is_contiguous():
        raise ValueError(
            f"GLM-5.3-Flash monokernel needs {name} as contiguous {dtype} {shape}, "
            f"got {t.dtype} {tuple(t.shape)}"
        )


class FlashLayerOp:
    """One covered layer: its weights and its ordinal among its kind's layers. A
    dense layer takes ``FlashDenseWeights``; the step's first launch (a ``tokens``
    runtime) also this rank's embedding rows."""

    def __init__(
        self,
        runtime: FlashRuntime,
        weights: Union[FlashFfnWeights, FlashDenseWeights],
        layer: int,
        kda: Optional[FlashKdaWeights] = None,
        dsa=None,
        embedding: Optional[FlashEmbedding] = None,
    ):
        if (kda is None) == runtime.key.kda:
            raise ValueError("a KDA runtime needs KDA weights, and only it")
        if dsa is not None or runtime.key.dsa:
            # (the shared spec passes ``dsa`` to every ISA's op; here it is None)
            raise ValueError(
                "gfx942 has no sparse-attention launch: SGLang's own layer runs "
                "those layers"
            )
        key = runtime.key
        if isinstance(weights, FlashDenseWeights) != key.dense:
            raise ValueError("a dense runtime needs dense FFN weights, and only it")
        if key.dense and weights.shuffled != key.dense_shuffled:
            raise ValueError(
                f"dense weights (shuffled {weights.shuffled}) on another runtime"
            )
        if isinstance(weights, FlashFfnWeights):
            if weights.fp8 != key.expert_fp8:
                raise ValueError(f"experts (fp8 {weights.fp8}) on another runtime")
            # the launch indexes the routed tensors by a slot's id less the card's
            # first, which it takes as rank * experts
            held = (weights.experts, weights.inter, weights.shared_inter)
            built = (key.experts, key.inter, key.shared_inter)
            if weights.experts and (
                held != built or weights.first_expert != runtime.rank * key.experts
            ):
                raise ValueError(
                    f"experts (count, width, shared width) {held} from global id "
                    f"{weights.first_expert} on a runtime built for {built} from "
                    f"{runtime.rank * key.experts}"
                )
        if (embedding is None) == key.tokens:
            raise ValueError(
                "a launch from the tokens needs the embedding, and only it"
            )
        self.rt, self.w, self.layer, self.kda = runtime, weights, layer, kda
        # a launch from the tokens: its step-input table (``STEP_TAB`` order) per row
        # count, each graph's own; SGLang keeps the step's inputs in buffers of
        # fixed address per batch size
        self.embedding = embedding
        # step-input tables by content: graphs read the ones made by the eager step
        # before their capture, and an eager step never rewrites those
        self.step_tabs: dict[tuple, torch.Tensor] = {}
        self.captured: set[tuple] = set()

    def _step_table(self, step: dict) -> torch.Tensor:
        """The step-input table of ``step``: its token ids, positions, MLA slots and
        request rows (int32 or int64 [S], S at most the width) and the KDA slot table
        (int32 [width]) and row table (int32 [width, ROW_WORDS]) to write."""
        e, w = self.embedding, self.rt.width
        n = step["ids"].shape[0]
        if not 1 <= n <= w:
            raise ValueError(f"a launch of width {w} takes 1 to {w} rows, got {n}")
        values = {
            "emb": e.weight.data_ptr(),
            "vocab_lo": e.start,
            "vocab_hi": e.end,
            "n_rows": n,
        }
        for name, words in (
            ("ids", "ids_words"),
            ("positions", "positions_words"),
            ("out_cache_loc", "loc_words"),
            ("req_pool_indices", "rpi_words"),
        ):
            t = step[name]
            if (
                t.dtype not in (torch.int32, torch.int64)
                or tuple(t.shape) != (n,)
                or t.stride(0) != 1
            ):
                raise ValueError(
                    f"GLM-5.3-Flash monokernel needs {name} as int32 or int64 "
                    f"[{n}], got {t.dtype} {tuple(t.shape)}"
                )
            values[name], values[words] = t.data_ptr(), t.element_size() // 4
        _check("slots", step["slots"], (w,), torch.int32)
        _check("rows", step["rows"], (w, ROW_WORDS), torch.int32)
        values["slots"] = step["slots"].data_ptr()
        values["rows"] = step["rows"].data_ptr()
        host = tuple(values[name] for name in STEP_TAB)
        tab = self.step_tabs.get(host)
        if torch.cuda.is_current_stream_capturing():
            if tab is None:
                raise RuntimeError(
                    "a graph captured a step whose inputs no eager step used first"
                )
            self.captured.add(host)
            return tab
        if tab is None:
            rows = STEP_TAB.index("n_rows")
            for old in [h for h in self.step_tabs if h[rows] == n]:
                if old not in self.captured:
                    del self.step_tabs[old]
            tab = torch.tensor(host, dtype=torch.int64, device=e.weight.device)
            self.step_tabs[host] = tab
        return tab

    def launch(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        state: Optional[FlashKdaState] = None,
        state_idx: Optional[torch.Tensor] = None,
        step: Optional[dict] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The previous layer's (x [S, HIDDEN], residual [S, HC, HIDDEN], post
        [S, HC, 1], comb [S, HC, HC]), with its FFN post still owed. A KDA op takes
        its layer's state and ``state_idx`` int32 [S] (not positive: padding). The
        step's first launch (from the tokens) reads ``step`` (``_step_table``)
        instead of x, and ``state_idx`` is SGLang's KDA slot indices of the step's
        rows (int32, at most the width). Returns the layer's (x, residual, post,
        comb), its own FFN post owed."""
        rt, w, S = self.rt, self.w, self.rt.width
        _check("x", x, (S, HIDDEN), torch.bfloat16)
        _check("residual", residual, (S, HC_MULT, HIDDEN), torch.bfloat16)
        _check("post", post, (S, HC_MULT, 1), torch.float32)
        _check("comb", comb, (S, HC_MULT, HC_MULT), torch.float32)
        x_out, res_out, post_out, comb_out = rt.outs[self.layer % 2]
        p = lambda t: t.data_ptr()  # noqa: E731
        kda_args = [0] * KDA_ARGS
        # the launcher's four table arguments: the launch from the tokens passes its
        # step-input table in the first, no other launch here uses them
        table_args = [0, 0, 0, 0]
        if self.kda is not None:
            if state is None or state_idx is None:
                raise ValueError("a KDA launch needs its state and state indices")
            n = step["ids"].shape[0] if self.embedding is not None else S
            _check("state_idx", state_idx, (n,), torch.int32)
            k = self.kda
            rec_dtype = torch.bfloat16 if self.rt.key.state_bf16 else torch.float32
            if state.rec_state.dtype != rec_dtype:
                raise ValueError(
                    f"this launch was built for a {rec_dtype} KDA state, got "
                    f"{state.rec_state.dtype}"
                )
            inter = [0, 0, 0, 0]
            if self.rt.key.verify > 1:
                ir, ic = state.inter_rec, state.inter_conv
                if ir is None or ic is None:
                    raise ValueError("a verify launch needs the verify scratch")
                if ir.dtype != rec_dtype:
                    raise ValueError(
                        f"this launch was built for a {rec_dtype} verify scratch, "
                        f"got {ir.dtype}"
                    )
                inter = [p(ir), p(ic), ir.stride(0), ic.stride(0)]
            kda_args = [
                *map(p, (k.hc_fn, k.hc_scale, k.hc_base, k.g_norm, k.w_in, k.w_fb)),
                *map(p, (k.w_gb, k.conv_w, k.a_log, k.dt_bias, k.w_on, k.w_o)),
                p(state.conv_state),
                p(state.rec_state),
                p(state_idx),
                state.conv_state.stride(0),
                state.rec_state.stride(0),
                *inter,
            ]
        if self.embedding is not None:
            table_args = [p(self._step_table(step)), 0, 0, 0]
        # (kernel side) the launcher's arguments, in its order: the layer's input and
        # FFN mHC, the outputs, 10 FFN, KDA_ARGS attention and 4 table arguments,
        # then the scratch, the peer buffer, the guard block, the rank and the layer
        if self.rt.key.dense:
            ffn_args = [0, 0, *map(p, (w.w_ug, w.s_ug, w.w_dn, w.s_dn)), 0, 0, 0, 0]
        else:
            ffn_args = [
                *map(p, (w.w_r, w.bias, w.w_ug, w.s_ug, w.w_dn, w.s_dn)),
                *map(p, (w.w_sh_ug, w.s_sh_ug, w.w_sh_dn, w.s_sh_dn)),
            ]
        rt.dispatch(
            p(x),
            p(residual),
            p(post),
            p(comb),
            p(w.hc_fn),
            p(w.hc_scale),
            p(w.hc_base),
            p(w.g_norm),
            p(res_out),
            p(post_out),
            p(comb_out),
            p(x_out),
            *ffn_args,
            *kda_args,
            *table_args,
            p(rt.scratch),
            rt.peer.local,
            p(rt.peer.addresses),
            p(rt.epoch),
            rt.rank,
            self.layer,
            torch.cuda.current_stream(),
        )
        return x_out, res_out, post_out, comb_out


class FlashHeadOp:
    """The tail launch: the terminal layer's pending mHC post, the mean of the four
    streams, the final norm, the LM head and the logits' all-gather; ``layer`` is its
    ordinal among the runtime's launches a step."""

    def __init__(
        self, runtime: FlashRuntime, weights: FlashHeadWeights, layer: int = 0
    ):
        if not runtime.key.head:
            raise ValueError("the tail needs a head runtime")
        self.rt, self.w, self.layer = runtime, weights, layer

    def launch(self, x, residual, post, comb) -> torch.Tensor:
        """The terminal layer's (x, residual, post, comb); returns the gathered f32
        logits [S, VOCAB] (the runtime's buffer)."""
        rt, w, S = self.rt, self.w, self.rt.width
        _check("x", x, (S, HIDDEN), torch.bfloat16)
        _check("residual", residual, (S, HC_MULT, HIDDEN), torch.bfloat16)
        _check("post", post, (S, HC_MULT, 1), torch.float32)
        _check("comb", comb, (S, HC_MULT, HC_MULT), torch.float32)
        p = lambda t: t.data_ptr()  # noqa: E731
        # (kernel side) the layer launcher's argument list, the tail's in their places
        rt.dispatch(
            p(x),
            p(residual),
            p(post),
            p(comb),
            0,
            0,
            0,
            p(w.g_norm),
            0,
            0,
            0,
            p(rt.logits),
            p(w.w_head),
            *[0] * 9,
            *[0] * KDA_ARGS,
            *[0] * 4,
            p(rt.scratch),
            rt.peer.local,
            p(rt.peer.addresses),
            p(rt.epoch),
            rt.rank,
            self.layer,
            torch.cuda.current_stream(),
        )
        return rt.logits
