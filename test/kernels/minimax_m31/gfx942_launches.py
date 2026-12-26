# SPDX-License-Identifier: Apache-2.0
"""The launches of the MiniMax-M3.1-Flash gfx942 (MI300X) forward as candidates of
the check at one rank and at four (``gfx942_four.py --candidate <this file>:<name>``):
this rank's part of a segment through the forward's own adapter classes
(``sgl_amd_mono/minimax_m31/gfx942/forward.py``), built as ``forward.build`` builds
them and called as its step calls them.

  layer        one MoE layer as four launches (``FrontLaunch``, ``SelectLaunch``,
               ``CoreLaunch``, ``FfnLaunch``), held to SGLang's own ops. Check mode
               builds these four in a server and holds the whole-layer launch to
               them.
  span_four    a span as four launches: a layer's core and FFN (with ``--dense`` a
               dense layer's), then the next layer's front and select.
  span_whole   the span as ONE launch (``WholeLaunch``); ``--against span_four``.
  last_four    the last layer's core and FFN launches, then SGLang's final norm.
  last         the last layer's launch with the model's norm (``WholeLaunch.last``);
               ``--against last_four``.
  entry_four   SGLang's embedding lookup and its all-reduce, then the first layer's
               front and select launches.
  entry        the step's entry launch (``WholeLaunch.first``); ``--against
               entry_four``.
  layer_wrong, span_whole_wrong, last_wrong, entry_wrong
               the same, showing the check one thing wrong on purpose (zeros for the
               shared expert or a dense layer's MLP; embeddings one bit off): the
               check must reject them (``--expect-reject '|out'``, the entry's
               ``'|res_new'``).

``span_whole``, ``last`` and ``entry`` build the whole-layer launch as a serving
process builds it: alone, with the step's two ends as launches, over a view of the
layers the segment has. What a launch that is built there and never run would read is
zeros of the bytes it reads (the runners hold every table to them). A MoE span's
launch then checks itself as at a server's load, before any step
(``WholeLaunch.selfcheck``, the ranks' at once): a reason against it ends the run.

The adapters get what a server gives them: a ``weights.Model`` view of the check's
weights, read in place, SGLang's TP group, and the step's caches and
position-to-slot table through the forward context's attention backend. A run's
caches are its own copies, so the launches bind them anew every step. A whole-layer
launch reads its q, its blocks and the residual in the buffers its table names (in a
server the launch before it wrote them): the step's are copied there first.

Returned for the check, by a segment's names: attn (the core's rows), out and
res_out (the FFN half's), from its scratch xn and, of a MoE layer, logits, ids,
weights and routed, and shared (SGLang's MLP on the launch's normed rows; partial of
a dense layer); res_new, q, idx_q and topk_idx (the front's and the select's); of
the last layer hidden. A whole-layer launch's are its buffers and copies of its
scratch.

With ``--tp 1`` the launches that wait on other ranks are built over their one-rank
keys. ``--fault RANK:SITE:AFTER`` is ``span_whole``'s, ``last``'s and ``entry``'s:
the launch under test is built with that wait stalled (``fault_sites`` names a
launch's waits on the other ranks) and, unless ``--stop 1`` asks for the served
launch, as the launch whose failed wait leaves its error word and runs on; it does
not check itself at load, where its probe launches would count as launches of its
kind. The candidates of four launches build the served launches only and refuse
``--fault``."""

import os
import time
from contextlib import nullcontext
from types import SimpleNamespace

import torch

# the layers' indices in the views where the weights are random
MOE_LAYER, DENSE_LAYER, LAST_LAYER, ENTRY_LAYER = 3, 0, 59, 0
# a rank's shard of the vocabulary (a window with padding rows) for an entry launch
# that is built and never run
UNRUN_SHARD = dict(
    vocab=2048,
    org_start=0,
    org_end=2000,
    org_padding=16,
    added_start=9000,
    added_end=9000,
)
# rank:site:after, which a runner reads when it is made
INJECT = "SGLANG_AMD_MONO_FAULT_INJECT"


def layer(ctx):
    return Layer(ctx)


def layer_wrong(ctx):
    return Layer(ctx, wrong=True)


def span_four(ctx):
    return SpanFour(ctx)


def span_whole(ctx):
    return SpanWhole(ctx)


def span_whole_wrong(ctx):
    return SpanWhole(ctx, wrong=True)


def last_four(ctx):
    return LastFour(ctx)


def last(ctx):
    return Last(ctx)


def last_wrong(ctx):
    return Last(ctx, wrong=True)


def entry_four(ctx):
    return EntryFour(ctx)


def entry(ctx):
    return Entry(ctx)


def entry_wrong(ctx):
    return Entry(ctx, wrong=True)


def fault_sites(name: str, dense: bool = False) -> tuple:
    """The waits on the other ranks of the launch the candidate ``name`` tests
    (``span_whole``, with ``dense`` a dense layer's; ``last``; ``entry``), in the
    order the launch meets them, as ``--fault RANK:SITE:AFTER`` numbers them
    (``whole_runner.cross_card_waits`` of the launch's key). A rank stalled at a
    launch's first stops the others in that launch; at a layer's last they finish
    the launch and stop at their next."""
    from sgl_amd_mono.minimax_m31.gfx942 import forward as F
    from sgl_amd_mono.minimax_m31.gfx942 import whole_layer as wl
    from sgl_amd_mono.minimax_m31.gfx942.whole_runner import cross_card_waits

    rows = F.VERIFY_ROWS
    if name == "entry":
        return cross_card_waits(wl.EntryBuild(rows=rows, **UNRUN_SHARD))
    builds = {
        "span_whole": F.WholeLaunch.DENSE_BUILD if dense else F.WholeLaunch.BUILD,
        "last": F.WholeLaunch.FINAL_BUILD,
    }
    if name not in builds:
        raise ValueError(f"{name}: no launch with a wait on the other ranks")
    return cross_card_waits(wl.WholeBuild(rows=rows, **builds[name]))


class _Served:
    """What a server gives the forward's adapters, as one candidate holds it:
    SGLang's TP group and the forward context's attention backend (the step's caches
    by layer and its position-to-slot table). The adapters read both in module
    globals of SGLang's, and two candidates can live in one process (``--against``):
    each puts its own in place when it is built and at the start of every step."""

    NAMES: tuple = ()  # the launches it built: its line's, and its error words'
    HOW = ""
    FAULT = False  # whether it takes the check's --fault

    def __init__(self, ctx, wrong: bool = False):
        import gfx942_stock as S  # (beside this file, as the check program reads it)
        import sglang.srt.distributed as sgl_dist
        import sglang.srt.model_executor.forward_context as forward_context

        from sgl_amd_mono.minimax_m31.gfx942 import forward as F
        from sgl_amd_mono.minimax_m31.gfx942 import layout
        from sgl_amd_mono.minimax_m31.gfx942 import weights as W

        if ctx.fault and not self.FAULT:
            raise SystemExit(
                f"{type(self).__name__} takes no --fault: its launches are the served "
                "ones, each a launch of its own"
            )
        self.ctx, self.S, self.F, self.lo, self.W = ctx, S, F, layout, W
        self.wrong, self.fault = wrong, ctx.fault or ""
        self.tp = int(ctx.tp)  # the ranks of the check's run
        self.dense = bool(getattr(ctx.weights, "dense", False))
        self.widths, self.copies = tuple(ctx.widths), {}
        self.now = None  # the step in hand
        self._began = time.time()
        self._cos_sin = None
        rank, me = ctx.rank, self
        self._group = lambda: SimpleNamespace(rank_in_group=rank, cpu_group=ctx.group)

        class Pool:
            main_pool = SimpleNamespace(kv_cache_layout="nhd")
            layer_router = SimpleNamespace(
                read=lambda layer_id: SimpleNamespace(
                    kv=lambda: me._pools(layer_id)[:2]
                )
            )

            @staticmethod
            def get_index_k_buffer(layer_id):
                return me._pools(layer_id)[2]

        class Sparse:
            kv_pool = Pool()

            @property
            def req_to_token(self):
                return me.now.step.req_to_token

        backend = SimpleNamespace(sparse=Sparse())
        self._context = lambda: SimpleNamespace(attn_backend=backend)
        self._modules = (sgl_dist, forward_context)
        self._serve()

    def _serve(self) -> None:
        """This candidate's TP group and forward context in the two module globals
        the adapters read."""
        sgl_dist, forward_context = self._modules
        sgl_dist.get_tp_group = self._group
        forward_context.get_forward_context = self._context

    def _pools(self, layer_id: int) -> tuple:
        """The step's K, V and index-K caches of a layer of the view."""
        p = self.now.pools
        return p["k"], p["v"], p.get("idx_k", p["k"])

    def _begin(self, i):
        """A step's start: the step in hand, this candidate's globals, and what the
        adapters read of SGLang's batch."""
        self.now = i
        self._serve()
        st = i.step
        return SimpleNamespace(
            out_cache_loc=st.out_cache_loc,
            seq_lens=st.seq_lens,
            req_pool_indices=st.req_pool_indices,
            # (no launch writes the batch's residual stream: it stays as it is)
            residual_stream="the step's",
            input_embeds=None,
        )

    # ------------------------------------------------- the view of the check's weights
    def _index(self, random: int) -> int:
        """The layer's index in the view: the checkpoint's layer, or ``random`` where
        the weights are random."""
        args = self.ctx.args
        return int(args.layer) if args.weights == "real" else random

    def _module(self, layer_id: int, **more):
        attn = SimpleNamespace(layer_id=layer_id)
        return SimpleNamespace(self_attn=SimpleNamespace(attn=attn), **more)

    def _fp8(self, lin):
        return self.W.Fp8Linear(weight=lin.weight, scale=lin.scale)

    def _attention(self, o):
        """A layer's attention weights: the check's front weights, SGLang's f32 RoPE
        table as its module holds it (one tensor for every layer of the view, as the
        launches read one table) and ``o`` for o_proj."""
        S, W, w = self.S, self.W, self.ctx.weights
        if self._cos_sin is None:
            module, self._rope_bf16 = S.rope_table(w.rope.shape[0], self.ctx.device)
            table = module.cos_sin_cache.to(self.ctx.device, torch.float32)
            self._cos_sin = table.contiguous()
        return W.Attention(
            norm=w.norm_in,
            qkv=self._fp8(w.qkv),
            q_norm=w.qk_norms.q,
            k_norm=w.qk_norms.k,
            index_q_norm=w.qk_norms.idx_q,
            index_k_norm=w.qk_norms.idx_k,
            cos_sin=self._cos_sin,
            o=o,
        )

    def _no_front(self, o):
        """The attention weights of a layer whose front no launch here runs: zeros of
        a front's sizes, and ``o`` for o_proj."""
        W, dev = self.W, self.ctx.device
        bf16 = dict(dtype=torch.bfloat16, device=dev)
        head = lambda: torch.zeros(W.KV_ROWS, **bf16)  # noqa: E731
        scale = (W.QKV_ROWS // 128, W.HIDDEN // 128)
        return W.Attention(
            norm=torch.zeros(W.HIDDEN, **bf16),
            qkv=W.Fp8Linear(
                weight=torch.zeros(W.QKV_ROWS, W.HIDDEN, dtype=torch.uint8, device=dev),
                scale=torch.zeros(*scale, dtype=torch.float32, device=dev),
            ),
            q_norm=head(),
            k_norm=head(),
            index_q_norm=head(),
            index_k_norm=head(),
            cos_sin=torch.zeros(8, W.ROTARY_DIM, dtype=torch.float32, device=dev),
            o=o,
        )

    def _ffn(self):
        """The check's FFN half: a MoE layer's, or with ``--dense`` a dense one's."""
        W, w = self.W, self.ctx.weights
        if self.dense:
            return W.Dense(
                norm=w.norm_w, gate_up=self._fp8(w.dgu), down=self._fp8(w.ddn)
            )
        return W.Moe(
            norm=w.norm_w,
            router=w.gate,
            router_bias=w.bias,
            shared_gate_up=self._fp8(w.sgu),
            shared_down=self._fp8(w.sdn),
            # the routed experts through the view's own reader of SGLang's method
            experts=W._routed(
                "the check's routed experts", SimpleNamespace(scheme=w.method)
            ),
        )

    def _unrun_moe(self) -> tuple:
        """(a MoE layer's FFN half, an o_proj) of zeros, of the bytes the last layer's
        launch reads of every weight: for a layer whose launch is built here and
        never run."""
        from sgl_amd_mono.minimax_m31.gfx942 import whole_layer as wl

        W, need = self.W, {}
        for rows in self.widths:
            key = wl.WholeBuild(rows=rows, tp=self.tp, **self.F.WholeLaunch.FINAL_BUILD)
            for name, n in wl.launch_bytes(key, 1, 8, 1, 1).items():
                need[name] = max(need.get(name, 0), n)

        def zeros(name):
            n = max(int(need[name]), 8)
            return torch.zeros(n, dtype=torch.uint8, device=self.ctx.device)

        ffn = W.Moe(
            norm=zeros("norm_w"),
            router=zeros("router_w"),
            router_bias=zeros("router_b"),
            shared_gate_up=W.Fp8Linear(weight=zeros("wsu"), scale=zeros("wsus")),
            shared_down=W.Fp8Linear(weight=zeros("wsd"), scale=zeros("wsds")),
            experts=W.RoutedExperts(
                w13=zeros("w13"), s13=zeros("s13"), w2=zeros("w2"), s2=zeros("s2")
            ),
        )
        return ffn, W.Fp8Linear(weight=zeros("wo"), scale=zeros("wos"))

    # ----------------------------------------------- the runners at the check's TP
    def _layer_make(self) -> dict:
        """The forward builds the served four-rank layer launch: at another TP size
        the same adapter over the keys of ``tp`` ranks."""
        ctx, lo, tp = self.ctx, self.lo, self.tp
        if tp == 4:
            return {}

        def runner_of(build, widths, deadline_s, device):
            from sgl_amd_mono.common.peer import PeerBuffer
            from sgl_amd_mono.minimax_m31.gfx942.runner import LayerRunner

            peer = PeerBuffer(lo.peer_bytes(tp), ctx.group, ctx.rank, tp, device)
            runner = LayerRunner(
                tp,
                ctx.rank,
                peer.local,
                peer.addresses,
                device,
                tuple(widths),
                sym_bytes=peer.bytes.numel(),
                **build,
            )
            runner.set_deadline(deadline_s)
            return runner, peer

        return {"make": runner_of}

    def _whole_make(self, tested) -> dict:
        """As ``_layer_make`` for the whole-layer launches. ``tested(build)``:
        whether a build is the launch under test: ``--fault``'s stalled wait is that
        launch's alone (the variable is set while its runner is made and at no other
        time), and with ``--fault`` the launches are the ones whose failed wait
        leaves its error word and runs on, unless ``--stop 1`` asks for the served
        ones."""
        ctx, lo, tp = self.ctx, self.lo, self.tp
        stop = bool(ctx.stop) if self.fault else True
        assert not os.environ.get(INJECT), f"{INJECT} is set before the launch is built"
        self.HOW = "ONE launch" + (
            ""
            if not self.fault
            else f", its wait stalled as --fault {self.fault} says"
            + ("" if stop else " (a failed wait leaves its error word and runs on)")
        )
        if tp == 4 and not self.fault:
            return {}

        def runner_of(build, widths, deadline_s, device):
            from sgl_amd_mono.common.peer import PeerBuffer
            from sgl_amd_mono.minimax_m31.gfx942.whole_runner import (
                EntryRunner,
                WholeRunner,
            )

            peer = PeerBuffer(lo.peer_bytes(tp), ctx.group, ctx.rank, tp, device)
            # as forward._whole_runner: a build that names the rank's shard of the
            # vocabulary is the entry launch's
            kind = EntryRunner if "vocab" in build else WholeRunner
            inject = bool(self.fault) and tested(build)
            if inject:
                os.environ[INJECT] = self.fault
            try:
                runner = kind(
                    tp,
                    ctx.rank,
                    peer.local,
                    peer.addresses,
                    device,
                    tuple(widths),
                    sym_bytes=peer.bytes.numel(),
                    stop=stop,
                    **build,
                )
            finally:
                if inject:
                    del os.environ[INJECT]
            runner.set_deadline(deadline_s)
            units = torch.cuda.get_device_properties(device).multi_processor_count
            runner.warm(units)
            return runner, peer

        return {"make": runner_of}

    def _four(self, view, names) -> None:
        """The named segments' launches over ``view``, in the forward's order: every
        rank builds them at the same point."""
        F, ctx = self.F, self.ctx
        make = {
            "front": lambda: F.FrontLaunch(
                view, self.widths, ctx.deadline, self.copies
            ),
            "select": lambda: F.SelectLaunch(
                view, self.widths, ctx.deadline, self.copies
            ),
            "core": lambda: F.CoreLaunch(view, self.widths, ctx.deadline, self.copies),
            "ffn": lambda: F.FfnLaunch(
                view,
                self.widths,
                ctx.deadline,
                self.copies,
                dense=self.dense,
                **self._layer_make(),
            ),
        }
        for name in F.SEGMENTS:
            if name in names:
                setattr(self, name, make[name]())
        if "front" in names:
            # the front's RoPE copy is SGLang's bf16 table
            assert torch.equal(
                self.copies["rope_bf16", 0].view(torch.int16),
                self._rope_bf16.view(torch.int16),
            )
        torch.cuda.synchronize()

    def _said(self, what: str) -> None:
        if self.ctx.rank == 0:
            built = "; ".join(
                f"{name}: {getattr(self, name).describe()}" for name in self.NAMES
            )
            print(
                f"LAUNCHES {what} at TP{self.tp}, {self.HOW}: built widths "
                f"{list(self.widths)} in {time.time() - self._began:.1f} s; {built}",
                flush=True,
            )

    # ----------------------------------------------------------- what a step returns
    def _ffn_records(self, rows: int, region) -> dict:
        """What a launch left on its scratch of the FFN half (``region(name)``: a copy
        of the region, after the launch in stream order), and SGLang's MLP on the
        launch's normed rows: the shared expert (a dense layer's MLP) is a stage of
        the launch and leaves no output of its own, and the check holds the launch's
        output to this."""
        from sgl_amd_mono.common.plan import PAIR_BYTES

        S, lo, w = self.S, self.lo, self.ctx.weights
        xn = region("xn")[: rows * lo.HIDDEN * 2]
        xn = xn.view(torch.bfloat16).view(rows, lo.HIDDEN)
        if self.dense:
            partial = S.mlp(w.dgu, w.ddn, xn)
            return {
                "xn": xn,
                "partial": torch.zeros_like(partial) if self.wrong else partial,
            }
        # the experts the launch routed its rows to and their weights, as
        # forward.FfnLaunch.picked reads them: a tagged pair is the value's word, then
        # its tag's
        pairs = region("route")[: rows * 2 * lo.TOPK * PAIR_BYTES]
        words = pairs.view(torch.int32).view(rows, 2 * lo.TOPK, 2)[:, :, 0]
        ids = words[:, : lo.TOPK]
        weights = words[:, lo.TOPK :].contiguous().view(torch.float32)
        # the scores the launch ranked
        logits = region("logits").view(torch.float32).view(rows, lo.EXPERTS)
        # a row's four products in rank order, rounded once
        y = region("y").view(torch.float32).view(rows, lo.TOPK, lo.HIDDEN)
        routed = y[:, 0]
        for k in range(1, lo.TOPK):
            routed = routed + y[:, k]
        shared = S.mlp(w.sgu, w.sdn, xn)
        return {
            "xn": xn,
            "logits": logits,
            "ids": ids.clone(),
            "weights": weights.clone(),
            "routed": routed.bfloat16(),
            "shared": torch.zeros_like(shared) if self.wrong else shared,
        }

    def _whole_records(self, rows: int) -> dict:
        """A whole-layer launch's attention rows, the residual after its attention
        and its FFN half's output and records, from the scratch of the width's
        latest launch."""
        lo, bf16 = self.lo, torch.bfloat16

        def region(name):  # a copy on the card, after the launch in stream order
            return self.whole.region(rows, name).clone()

        return {
            "attn": region("core").view(bf16).view(rows, lo.ATTN_K),
            "res_out": region("resm").view(bf16).view(rows, lo.HIDDEN),
            "out": region("fo").view(bf16).view(rows, lo.HIDDEN),
            **self._ffn_records(rows, region),
        }

    def _held(self, table, i):
        """The step's q, blocks and residual in the buffers a whole-layer launch's
        table names: in a server the launch before it wrote them there."""
        held = table.tensors
        held["q"].copy_(i.q)
        held["topk"].copy_(i.topk)
        held["res_in"].copy_(i.residual)
        return held

    def errors(self) -> dict:
        if self.fault:
            # the check reads the stalled launch's own words (deadline, peer, fault)
            return self.whole.errors()
        words = {}
        for name in self.NAMES:
            launch = getattr(self, name)
            words.update({f"{name}.{k}": v for k, v in launch.errors().items()})
        return words

    def capture(self):
        # the reference's all-reduce is captured in AITER's own context
        stock = self.ctx.stock
        return (
            stock.capture() if getattr(stock, "ca", None) is not None else nullcontext()
        )

    def close(self) -> None:
        pairs = []
        ffn = getattr(self, "ffn", None)
        if ffn is not None:
            pairs += [(ffn.runner, ffn.peer), (ffn.dense, ffn.dense_peer)]
        whole = getattr(self, "whole", None)
        if whole is not None:
            pairs += [
                (whole.runner, whole.peer),
                (whole.dense, whole.dense_peer),
                (whole.first_runner, whole.first_peer),
                (whole.final, whole.final_peer),
            ]
        for runner, peer in pairs:
            if runner is not None:
                runner.close()
                peer.close()


class Layer(_Served):
    """One MoE layer as the four segments' launches, held to SGLang's own ops."""

    NAMES = ("front", "select", "core", "ffn")
    HOW = "the four launches one after another"

    def __init__(self, ctx, wrong=False):
        super().__init__(ctx, wrong)
        W, w = self.W, ctx.weights
        index = self._index(MOE_LAYER)
        self.layer = W.Layer(
            index=index,
            module=self._module(index),
            attention=self._attention(self._fp8(w.oproj)),
            ffn=self._ffn(),
        )
        view = W.Model(
            layers=(self.layer,), embedding=w.norm_w, final_norm=None, lm_head=None
        )
        self._four(view, self.NAMES)
        self._said(f"layer {index} (MoE)")

    def step(self, i) -> dict:
        batch, st, rows = self._begin(i), i.step, i.value.shape[0]
        # this run's own caches: bound anew, through the checks a server's first step
        # goes through
        for launch in (self.front, self.select, self.core):
            launch._caches.clear()
        res_new, q, idx_q = self.front(
            self.layer, i.value, i.residual, st.positions, batch
        )
        blocks = self.select(self.layer, idx_q, None, batch)
        attn = self.core(self.layer, q, blocks, None, batch)
        out, res_out = self.ffn(self.layer, attn, res_new, batch)
        assert batch.residual_stream == "the step's"
        runner = self.ffn.runner
        return {
            "res_new": res_new,
            "q": q,
            "idx_q": idx_q,
            "topk_idx": blocks,
            "attn": attn,
            "out": out,
            "res_out": res_out,
            **self._ffn_records(rows, lambda name: runner.region(rows, name).clone()),
        }


class _Span(_Served):
    """A span's view: the layer (its o_proj and FFN half) and the next (its front,
    whose weights are the check's)."""

    def _view(self, before: bool, ends: bool):
        """``before``: with a layer before the span's, of the same weights, where
        there is one: a whole-layer launch then reads what the launch before it
        wrote, as in a server (the first layer's reads what the entry launch wrote).
        ``ends``: for a launch built with the step's two ends: a shard of zeros, a
        norm of zeros, and after a dense layer a MoE layer of zeros (the last
        layer's launch, never run here, is a MoE layer's)."""
        W, w, dev = self.W, self.ctx.weights, self.ctx.device
        index = self._index(DENSE_LAYER if self.dense else MOE_LAYER)
        # the front's weights are the next layer's; the layer's own front is not a
        # span's
        attention = self._attention(self._fp8(w.oproj))
        ffn = self._ffn()
        # the model's own scores of a step's normed rows, which a launch that checks
        # itself at load holds its router's to
        mlp = SimpleNamespace(
            _compute_router_logits=lambda x: self.S.router_logits(x, w.gate)
        )

        def made(at, ffn=ffn, attention=attention):
            module = self._module(at, mlp=mlp)
            return W.Layer(index=at, module=module, attention=attention, ffn=ffn)

        self.layer, self.after = made(index), made(index + 1)
        if ends and self.dense:
            zero_ffn, _ = self._unrun_moe()
            self.after = made(index + 1, ffn=zero_ffn)
        layers = (self.layer, self.after)
        if before and index > 0:
            layers = (made(index - 1), *layers)
        assert self.layer.is_moe != self.dense
        bf16 = dict(dtype=torch.bfloat16, device=dev)
        return W.Model(
            layers=layers,
            embedding=(
                torch.zeros(UNRUN_SHARD["vocab"], W.HIDDEN, **bf16)
                if ends
                else w.norm_w
            ),
            final_norm=torch.zeros(W.HIDDEN, **bf16) if ends else None,
            lm_head=None,
        )

    def _pools(self, layer_id: int) -> tuple:
        p = self.now.pools
        if layer_id == self.layer.index:
            # the layer's K and V, read (its own index keys are not a span's: its
            # selection was the launch before's)
            return p["k"], p["v"], p["k"]
        # the next layer's K, V and index K: the step's rows written
        return p["k2"], p["v2"], p["idx_k2"]

    def _what(self) -> str:
        kind = "dense" if self.dense else "MoE"
        return (
            f"span, layer {self.layer.index} ({kind}) to layer "
            f"{self.after.index}'s select"
        )


class SpanFour(_Span):
    """The span as the four segments' launches one after another."""

    NAMES = ("core", "ffn", "front", "select")
    HOW = "the four launches one after another"

    def __init__(self, ctx, wrong=False):
        super().__init__(ctx, wrong)
        self._four(self._view(before=False, ends=False), self.NAMES)
        assert self.ffn.covers(self.layer, self.widths[0])
        self._said(self._what())

    def step(self, i) -> dict:
        batch, st, rows = self._begin(i), i.step, i.q.shape[0]
        for launch in (self.core, self.front, self.select):
            launch._caches.clear()  # this run's own caches: bound anew
        attn = self.core(self.layer, i.q, i.topk, None, batch)
        out, res_out = self.ffn(self.layer, attn, i.residual, batch)
        assert batch.residual_stream == "the step's"
        runner = self.ffn.dense if self.dense else self.ffn.runner
        ffn = self._ffn_records(rows, lambda name: runner.region(rows, name).clone())
        # the next layer's front on the FFN launch's own buffers, as the forward hands
        # them on
        res_new, q, idx_q = self.front(self.after, out, res_out, st.positions, batch)
        blocks = self.select(self.after, idx_q, None, batch)
        return {
            "attn": attn,
            "out": out,
            "res_out": res_out,
            **ffn,
            "res_new": res_new,
            "q": q,
            "idx_q": idx_q,
            "topk_idx": blocks,
        }


class SpanWhole(_Span):
    """The span as the whole-layer launch, built alone with the step's two ends."""

    NAMES = ("whole",)
    FAULT = True

    def __init__(self, ctx, wrong=False):
        super().__init__(ctx, wrong)
        view = self._view(before=True, ends=True)

        def tested(build) -> bool:
            # the span's launch: not the step's ends', and the layer's kind (a dense
            # span's adapter also builds the MoE layers' runner)
            is_end = "vocab" in build or build.get("tail") == "final"
            return not is_end and bool(build.get("dense", False)) == self.dense

        self.whole = self.F.WholeLaunch(
            view,
            self.widths,
            ctx.deadline,
            self.copies,
            ends=dict(UNRUN_SHARD),
            **self._whole_make(tested),
        )
        covered = [self.whole.covers(x, self.widths[0]) for x in view.layers]
        assert covered == [True] * (len(view.layers) - 1) + [False], covered
        torch.cuda.synchronize()
        if not self.fault:
            self._selfcheck()
        self._said(self._what())

    def _selfcheck(self) -> None:
        """As ``forward.build``, before any step: the launch holds probe steps to
        SGLang's own ops, every rank's at once (a rank's probe launches wait on the
        other ranks': the ranks meet first)."""
        if self.ctx.group is not None:
            import torch.distributed as dist

            torch.cuda.synchronize()
            dist.barrier(group=self.ctx.group)
        reasons = self.whole.selfcheck()
        if reasons:
            raise SystemExit(
                f"rank {self.ctx.rank}: the launch is not SGLang's own ops on its "
                f"probe steps: {'; '.join(reasons)}"
            )

    def step(self, i) -> dict:
        batch, st, rows = self._begin(i), i.step, i.q.shape[0]
        self.whole._caches.clear()  # this run's own caches: bound anew
        held = self._held(self.whole._tables[self.layer.index, rows], i)
        q, blocks, res_new, none = self.whole(
            self.layer,
            self.after,
            held["q"],
            held["topk"],
            None,
            held["res_in"],
            st.positions,
            batch,
        )
        assert none is None and batch.residual_stream == "the step's"
        idx_q = self.whole.region(rows, "iqn").clone()
        return {
            **self._whole_records(rows),
            "res_new": res_new,
            "q": q,
            "idx_q": idx_q.view(torch.bfloat16).view(rows, -1),
            "topk_idx": blocks,
        }


class _Last(_Served):
    """The last layer's view: its o_proj and FFN half and the model's norm. Its
    front is not a last layer's launch's: zeros of a front's sizes."""

    def _view(self):
        W, w = self.W, self.ctx.weights
        index = self._index(LAST_LAYER)
        self.layer = W.Layer(
            index=index,
            module=self._module(index),
            attention=self._no_front(self._fp8(w.oproj)),
            ffn=self._ffn(),
        )
        bf16 = dict(dtype=torch.bfloat16, device=self.ctx.device)
        return W.Model(
            layers=(self.layer,),
            # (rows of zeros for the shard of an entry launch that is never run)
            embedding=torch.zeros(UNRUN_SHARD["vocab"], W.HIDDEN, **bf16),
            final_norm=w.norm_final,
            lm_head=None,
        )

    def _what(self) -> str:
        return f"last layer {self.layer.index} (MoE) with the model's norm"


class LastFour(_Last):
    """The last layer's core and FFN launches, then SGLang's final norm."""

    NAMES = ("core", "ffn")
    HOW = "the launches one after another, then SGLang's final norm"

    def __init__(self, ctx, wrong=False):
        super().__init__(ctx, wrong)
        self.norm_final = self.S.gemma_norm(ctx.weights.norm_final)
        self._four(self._view(), self.NAMES)
        assert self.ffn.covers(self.layer, self.widths[0])
        self._said(self._what())

    def step(self, i) -> dict:
        batch, rows = self._begin(i), i.q.shape[0]
        self.core._caches.clear()  # this run's own caches: bound anew
        attn = self.core(self.layer, i.q, i.topk, None, batch)
        out, res_out = self.ffn(self.layer, attn, i.residual, batch)
        assert batch.residual_stream == "the step's"
        runner = self.ffn.runner
        ffn = self._ffn_records(rows, lambda name: runner.region(rows, name).clone())
        # SGLang's final norm on the pair
        hidden, res_new = self.S.add_norm(self.norm_final, out.clone(), res_out.clone())
        return {
            "attn": attn,
            "out": out,
            "res_out": res_out,
            **ffn,
            "res_new": res_new,
            "hidden": hidden,
        }


class Last(_Last):
    """The last layer's launch with the model's norm as its tail, built alone with
    the step's two ends."""

    NAMES = ("whole",)
    FAULT = True

    def __init__(self, ctx, wrong=False):
        super().__init__(ctx, wrong)
        self.whole = self.F.WholeLaunch(
            self._view(),
            self.widths,
            ctx.deadline,
            self.copies,
            ends=dict(UNRUN_SHARD),
            **self._whole_make(lambda build: build.get("tail") == "final"),
        )
        assert self.whole.ends and not self.whole.covers(self.layer, self.widths[0])
        torch.cuda.synchronize()
        self._said(self._what())

    def step(self, i) -> dict:
        batch, rows = self._begin(i), i.q.shape[0]
        self.whole._caches.clear()  # this run's own caches: bound anew
        held = self._held(self.whole._final_tables[rows], i)
        hidden, res_new = self.whole.last(
            self.layer, held["q"], held["topk"], None, held["res_in"], batch
        )
        assert batch.residual_stream == "the step's"
        return {**self._whole_records(rows), "res_new": res_new, "hidden": hidden}


class _Entry(_Served):
    """The entry's view: this rank's shard of the embeddings and the first layer's
    front."""

    def _view(self, ends: bool):
        """``ends``: for a launch built with the step's two ends: the layer is also
        the last, whose launch (never run here) reads a MoE layer of zeros and a norm
        of zeros."""
        W, w = self.W, self.ctx.weights
        ffn, o = self._unrun_moe() if ends else (None, self._fp8(w.qkv))
        # (o_proj is not the entry's: a front reads none)
        self.layer = W.Layer(
            index=ENTRY_LAYER,
            module=self._module(ENTRY_LAYER),
            attention=self._attention(o),
            ffn=ffn,
        )
        bf16 = dict(dtype=torch.bfloat16, device=self.ctx.device)
        return W.Model(
            layers=(self.layer,),
            embedding=w.embed,
            final_norm=torch.zeros(W.HIDDEN, **bf16) if ends else None,
            lm_head=None,
        )

    def _what(self) -> str:
        return (
            f"entry (the embeddings of {self.ctx.weights.embed.shape[0]} rows a rank, "
            f"layer {ENTRY_LAYER}'s front and select)"
        )


class EntryFour(_Entry):
    """SGLang's embedding lookup and all-reduce, then the first layer's front and
    select launches."""

    NAMES = ("front", "select")
    HOW = "SGLang's lookup and all-reduce, then the two launches one after another"

    def __init__(self, ctx, wrong=False):
        super().__init__(ctx, wrong)
        self._four(self._view(ends=False), self.NAMES)
        self._said(self._what())

    def _embedding(self, ids):
        """SGLang's rows of the rank's shard for the step's tokens
        (``VocabParallelEmbedding._embed_local_shard``: under TP its fused kernel,
        zeros for a token of another rank's shard; on one rank the plain lookup),
        summed over the ranks by the check's all-reduce."""
        w = self.ctx.weights
        if self.tp == 1:
            return torch.nn.functional.embedding(ids.long(), w.embed)
        from sglang.kernels.ops.embeddings.vocab_parallel_embedding import (
            vocab_parallel_embedding,
        )

        shard = w.shard
        part = vocab_parallel_embedding(
            ids.contiguous(),
            w.embed,
            shard.org_vocab_start_index,
            shard.org_vocab_end_index,
            shard.num_org_vocab_padding,
            shard.added_vocab_start_index,
            shard.added_vocab_end_index,
        )
        return self.ctx.stock.reduce(part)

    def step(self, i) -> dict:
        batch, st = self._begin(i), i.step
        for launch in (self.front, self.select):
            launch._caches.clear()  # this run's own caches: bound anew
        # the first layer's front adds the embeddings to nothing and hands them on as
        # its residual
        res_new, q, idx_q = self.front(
            self.layer, self._embedding(i.input_ids), None, st.positions, batch
        )
        blocks = self.select(self.layer, idx_q, None, batch)
        return {"res_new": res_new, "q": q, "idx_q": idx_q, "topk_idx": blocks}


class Entry(_Entry):
    """The step's entry launch, built alone with the step's two ends."""

    NAMES = ("whole",)
    FAULT = True

    def __init__(self, ctx, wrong=False):
        super().__init__(ctx, wrong)
        s = ctx.weights.shard
        shard = dict(
            vocab=ctx.weights.embed.shape[0],
            org_start=s.org_vocab_start_index,
            org_end=s.org_vocab_end_index,
            org_padding=s.num_org_vocab_padding,
            added_start=s.added_vocab_start_index,
            added_end=s.added_vocab_end_index,
        )
        self.whole = self.F.WholeLaunch(
            self._view(ends=True),
            self.widths,
            ctx.deadline,
            self.copies,
            ends=shard,
            **self._whole_make(lambda build: "vocab" in build),
        )
        assert self.whole.ends and not self.whole.covers(self.layer, self.widths[0])
        torch.cuda.synchronize()
        self._said(self._what())

    def step(self, i) -> dict:
        batch, st, rows = self._begin(i), i.step, i.input_ids.shape[0]
        self.whole._caches.clear()  # this run's own caches: bound anew
        q, blocks, res_new, none = self.whole.first(
            self.layer, i.input_ids, st.positions, batch
        )
        assert none is None and batch.residual_stream == "the step's"
        idx_q = self.whole.region(rows, "iqn").clone()
        if self.wrong:
            res_new = res_new.clone()
            res_new.view(torch.int16)[0, 0] ^= 1  # one bit of one value
        return {
            "res_new": res_new,
            "q": q,
            "idx_q": idx_q.view(torch.bfloat16).view(rows, -1),
            "topk_idx": blocks,
        }
