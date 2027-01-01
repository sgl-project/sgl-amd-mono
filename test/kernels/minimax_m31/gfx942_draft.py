# SPDX-License-Identifier: Apache-2.0
"""The DSpark draft's gfx942 (MI300X) launches against SGLang's own ops on the same
inputs, under torchrun at TP4, one check a run:

    python -m torch.distributed.run --nproc-per-node=4 \\
        test/kernels/minimax_m31/gfx942_draft.py --check stages --rows 14

A rank holds its TP shard of the draft's five layers in SGLang's gfx942 layouts (block
FP8 linears built by SGLang's loader path, ``gfx942_stock``), its own KV pool a layer
and its own q / k / v of the block; the residual, the norm weights, the rotary cache
and the step's metadata are the same on every rank, as in a server. ``--weights
real`` reads the checkpoint's draft layers (``gfx942_stock.MODEL``), otherwise they are
random; the inputs are random either way.

Checks (``--check``); every comparison is by bytes (``gfx942_judge.Bytes``; where the
residual after attention is a NaN, a NaN of any bits: the launch hands that residual
on as f32 sums, and its bf16 copy to no one):

  stages   layer ``--layer``'s launch (layers 0 to 3 end in the next layer's q / k / v,
           layer 4 in the final norm): each stage against SGLang's op on the launch's
           own input of that stage. The attention output against ``extend_attention_
           fwd``; the residual after attention; the normed rows as their FP8 linear
           quantizes them; SwiGLU's rows; the residual out; the next layer's
           quantized rows, its q / k / v projection and normed, rotated q and k, or
           the final norm's rows; the block's K / V rows in the pool, and every other
           pool row untouched
  entry    the step's first launch against SGLang's input norm of the embeddings,
           layer 0's projection and q / k norm
  twice    the same step twice: the same bytes
  rows     a request alone against the same request among others, in another place
           of the step and another region of the pool: the same bytes for its rows
  pad      a step whose last request is a graph's padding (a prefix of the fill
           length, the table's row 0, pool row 0 for each of its rows, zeros for its
           inputs): the other requests' rows are the bytes of the step without it,
           and no pool row but theirs and row 0 changed
  replay   a HIP graph of a launch a width (7 rows and ``--rows``), replayed in turn
           on another step's values in the same buffers, against the eager launch on
           those values
  special  (two requests) one request with a value that is not an ordinary number (a
           NaN, a NaN with a payload, an infinity, a value whose products leave f32,
           an overflowing residual, a head whose every score is -inf; in its q, its
           block K / V, its residual or a window key): SGLang's bytes, and the other
           request's rows are the bytes they have without it
  table    a request whose row of ``req_to_token`` starts past 4 GiB of the table:
           the stages as above (a 32-bit byte offset does not reach it)
  model    a whole draft step, the entry launch and five layer launches, against
           SGLang's ops end to end: the final hidden states and the last residual;
           again in a HIP graph
  kv       the KV write after a verify step (8 rows a request) against SGLang's
           ``write_target_hidden_kv``: the bytes of the five layers' pools
  stall    the fail-stop test's worker (``test_minimax_m31_gfx942_draft.py`` starts
           one a rank, not torchrun): ``--launches`` launches of one step, a line a
           finished launch in ``--progress``. With ``SGLANG_AMD_MONO_FAULT_INJECT=
           rank:site:after`` that rank's wait stalls, and every rank must stop

Every rank judges its own tensors and exits with its own verdict (``gfx942_judge.
Ledger``: every comparison of the run is announced before the first launch, and a
run that compared nothing, or less than it announced, fails). The spec serves TP4;
one process (``--nproc-per-node=1``) runs the same checks on the launches' TP1 build,
on one card.

Every launch of a check runs inside a fence (``gfx942_guard``): the pools, the
outputs and the runners' scratch regions (for ``model`` the runner's buffers of a
step too) lie between guard bytes, the scratch's alignment gaps hold them as well,
and they are looked at after the runner's warm-up and after each launch (after a
whole step for ``model``, after a replay for a graph). The runners' scratch is
swapped for the guarded one ahead of their first launch. A write outside a buffer, a
launch that did not take the guarded buffers and a count of looks other than the
check's plan each fail the run (``guard.planted``, ``guard.looks``; what the fence
does not see is in its docstring). ``stall`` and ``draft_kv`` run without it.

``draft_kv`` is the KV write as a candidate of ``check_gfx942.py --segment draft_kv``.
"""

import argparse
import contextlib
import os
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gfx942_guard as G  # noqa: E402
import gfx942_judge as J  # noqa: E402
import gfx942_stock as S  # noqa: E402

H, D, HQ, QPR = S.HIDDEN, S.HEAD_DIM, S.Q_HEADS, S.DRAFT_ROWS
QS, QKV_N = HQ * D, (HQ + 2) * D
LAYERS = S.DRAFT_LAYERS
MAXPOS = S.MAX_POSITIONS
XS = 4 * (H // S.ACT_GROUP)  # bytes of a row's activation scales
# A rank's pool of a layer: REQS request regions of REGION rows. A request's window
# keys are the rows ``position % RING`` of its region, its block's the QPR after them
RING, REGION, REQS = 8185, 8192, 8
SLOTS = REQS * REGION
GAIN = {"flat": 1.0, "mixed": 3.0, "peaky": 8.0}  # how peaked a row's attention is
BYTES = J.Bytes()
# The residual after attention is not handed on in bf16: the stages after it read its
# f32 sums. Where it is a NaN, the bits of the bf16 copy are no output of the launch
NAN_BYTES = J.Bytes(any_nan=True)
# Prefix lengths of a step's requests, by width: around the slices of 64 keys, around
# the window of 4095, and far past it
PREFIXES = {
    7: [
        *([p] for p in (5, 63, 64, 65, 127, 128, 129, 255, 256, 257, 300)),
        *([p] for p in (4094, 4095, 4096, 4099, 5000, 30000, 100000)),
    ],
    14: [[300, 5000], [4095, 1], [9000, 4096]],
    21: [[1, 4095, 9000], [300, 300, 20000]],
    28: [[300, 4096, 5, 20000], [4095, 4094, 4096, 100000]],
}
# The prefix of the fail-stop worker's requests: a window of several slices. A segment
# task waits for the flags of the slices before its own, so a one-slice window (a
# prefix up to 64) has no thread at the launch's first wait for a stall to hold
STALL_PREFIX = 300
QUICK = os.environ.get("MONO_CI_QUICK_KERNELS") == "1"
# The records of a layer launch's stage check, by its tail (``Draft.judge``)
STAGES = {
    "front": (
        "core",
        "oxq",
        "oxs",
        "resm",
        "xq",
        "xs",
        "mid",
        "res_out",
        "xq2",
        "xs2",
        "fused",
        "out",
    ),
    "final": ("core", "oxq", "oxs", "resm", "xq", "xs", "mid", "res_out", "out"),
}
JUDGED = ("pool_k", "pool_v", "error_words")
TABLE_ROWS = 40000  # a req_to_token of this many rows is past 4 GiB (``check_table``)
PAD_LEN = 1  # a padding request's prefix: the Triton backend's graph fill length
# bf16 bits of a buffer ahead of a launch that must write it (a NaN with a payload: no
# reference is all of it), so that a launch that wrote nothing cannot pass on the
# bytes the launch before left there
STALE = 0x7FA5


def exchange(obj):
    """``obj`` of every rank, in rank order."""
    parts = [None] * dist.get_world_size()
    dist.all_gather_object(parts, obj)
    return parts


def layer_weights(real: bool, i: int, rank: int, dev) -> dict:
    """Draft layer ``i`` on a rank: its FP8 linears and its norm weights. The norm
    weights are the same on every rank."""
    names = (
        ("o", "o_proj"),
        ("gu", "dense_gate_up"),
        ("dn", "dense_down"),
        ("qkv", "draft_qkv"),
    )
    norms = (
        ("in_w", "input_layernorm", H, 0.2),
        ("post_w", "post_attention_layernorm", H, 0.2),
        ("q_w", "self_attn.q_norm", D, 0.3),
        ("k_w", "self_attn.k_norm", D, 0.3),
    )
    lay = {}
    if real:
        for key, name in names:
            lay[key] = S.real_fp8_linear(name, f"d{i}", rank, dev)
        for key, name, _, _ in norms:
            lay[key] = S.real_norm_weight(name, f"d{i}", dev)
    else:
        for j, (key, name) in enumerate(names):
            seed = 10000 * (i + 1) + 1000 * j + rank
            lay[key] = S.random_fp8_linear(name, seed, dev)
        g = torch.Generator().manual_seed(4242 + i)
        for key, _, n, scale in norms:
            lay[key] = (torch.randn(n, generator=g) * scale).to(torch.bfloat16).to(dev)
    for key, _, n, _ in norms:
        t = lay[key]
        assert t.dtype == torch.bfloat16 and tuple(t.shape) == (n,), (key, t.shape)
        lay[key] = t.contiguous()
    return lay


class Draft:
    """One rank: the draft's weights and pools, the launches and their address
    tables, and SGLang's ops on the same tensors."""

    def __init__(self, a, rank, tp, widths, tails):
        from sglang.kernels.ops.attention.minimax_m3_qk_norm_rope import (
            qk_gemma_rmsnorm_rope,
        )

        from sgl_amd_mono.minimax_m31.gfx942.draft_runner import (
            DraftLayerRunner,
            peer_buffer,
        )
        from sgl_amd_mono.minimax_m31.gfx942.stages import mlp

        self.a, self.rank, self.qk = a, rank, qk_gemma_rmsnorm_rope
        dev = self.dev = torch.device("cuda", torch.cuda.current_device())
        bf, real = torch.bfloat16, a.weights == "real"
        # the fail-stop worker is ended on purpose: it runs as it always did
        self.fence = None if a.check == "stall" else G.Fence(dev)
        # the outputs a check hands a launch, by (width, tail), and the tagged
        # pairs a launch stores, by (width, launch): ``fenced``
        self.outs, self.flags = {}, {}
        self.lay = [layer_weights(real, i, rank, dev) for i in range(LAYERS)]
        for i, lay in enumerate(self.lay):
            gp = torch.Generator(device=dev).manual_seed(7000 + 10 * i + rank)
            k = torch.randn(SLOTS, 1, D, device=dev, generator=gp)
            lay["k0"] = (k / k.pow(2).mean(-1, keepdim=True).sqrt()).to(bf)
            lay["v0"] = torch.randn(SLOTS, 1, D, device=dev, generator=gp).to(bf)
            lay["pk"] = self.pool(f"pool.k{i}", lay["k0"])
            lay["pv"] = self.pool(f"pool.v{i}", lay["v0"])
            lay["in_norm"] = S.gemma_norm(lay["in_w"])
            lay["post_norm"] = S.gemma_norm(lay["post_w"])
        if real:
            self.final_w = S.real_draft_weight("final_norm.weight", dev).contiguous()
        else:
            g = torch.Generator().manual_seed(4141)
            self.final_w = (torch.randn(H, generator=g) * 0.2).to(bf).to(dev)
        self.final_norm = S.gemma_norm(self.final_w)
        rope, _ = S.rope_table(MAXPOS, dev)
        self.rope = rope.cos_sin_cache.to(device=dev, dtype=torch.float32).contiguous()
        assert tuple(self.rope.shape) == (MAXPOS, S.ROTARY_DIM), self.rope.shape
        self.sig = mlp.swiglu_table(dev)
        group = dist.group.WORLD if tp > 1 else None
        self.peer = peer_buffer(tp, rank, group, dev)
        self.runner = DraftLayerRunner(
            tp,
            rank,
            self.peer.local,
            self.peer.addresses,
            dev,
            widths=widths,
            tails=tails,
            deadline_s=a.deadline,
            stop=bool(a.stop),
            sym_bytes=self.peer.bytes.numel(),
        )
        if self.fence is not None:
            self.fenced(a.check, widths, tails)
        # the warm-up's launches return at once: they take the scratch and write none
        with self.around("the warm-up", self.scratch_taken(widths), idle=True):
            self.runner.warm()

        def front(i):
            lay = self.lay[i]
            return dict(
                norm2_w=lay["in_w"],
                w_qkv=lay["qkv"].weight,
                s_qkv=lay["qkv"].scale,
                q_w=lay["q_w"],
                k_w=lay["k_w"],
                rope=self.rope,
            )

        # the step's address tables, as the served forward binds them: the entry's,
        # then a layer's each. The runner holds every launch to the bytes behind them
        self.runner.bind(0, front(0))
        for i, lay in enumerate(self.lay):
            row = dict(
                k_cache=lay["pk"],
                v_cache=lay["pv"],
                wo=lay["o"].weight,
                wos=lay["o"].scale,
                norm_w=lay["post_w"],
                w_gu=lay["gu"].weight,
                s_gu=lay["gu"].scale,
                w_dn=lay["dn"].weight,
                s_dn=lay["dn"].scale,
                sig=self.sig,
            )
            row.update(front(i + 1) if i + 1 < LAYERS else dict(norm2_w=self.final_w))
            self.runner.bind(1 + i, row)

    @staticmethod
    def tail(i: int) -> str:
        return "front" if i + 1 < LAYERS else "final"

    # -------------------------------------------------------------- the fence
    def pool(self, name, first):
        """A pool that starts as ``first``: in the fence, where the run has one."""
        if self.fence is None:
            return first.clone()
        return self.fence.block(name, first.shape, first.dtype).copy_(first)

    def fenced(self, check, widths, tails):
        """Ahead of the runner's first launch, what this run's launches write goes
        into the fence: the runner's scratch regions of every width (swapped for
        guarded ones, zeroed and uncached as its own are), the outputs a check hands
        a launch, and for ``model`` the runner's own buffers of a step (swapped as
        the scratch is). Then the fence's self-proof."""
        from sgl_amd_mono.minimax_m31.gfx942 import draft_layer as dl

        f, r, bf = self.fence, self.runner, torch.bfloat16
        for s in widths:
            lay, ent = dl.scratch_layout(s), dl.entry_scratch_layout(s)
            name, ename = f"layer.scratch.r{s}", f"entry.scratch.r{s}"
            r.scratch[s] = f.scratch(name, dl.scratch_bytes(s), lay, self.rank)
            own = r._entry_scratch[s]  # the runner's close still drops its own
            mine = f.scratch(ename, dl.entry_scratch_bytes(s), ent, self.rank)
            r._entry_scratch[s] = argparse.Namespace(bytes=mine, close=own.close)
            # tagged pairs every launch stores anew: a layer's (both tails), the
            # entry's; a step's launches store both
            flags = {name: [lay["ssq2"], lay["xrdy"]]}
            eflags = {ename: [ent["xrdy2"], ent["pflag"]]}
            self.flags[(s, "layer")], self.flags[(s, "entry")] = flags, eflags
            self.flags[(s, "step")] = {**flags, **eflags}
            if check == "model":
                b = r.bufs[s]
                for key in ("qkv", "res"):
                    b[key] = [
                        f.block(f"step.{key}{n}.r{s}", t.shape, t.dtype).zero_()
                        for n, t in enumerate(b[key])
                    ]
                b["out"] = f.block(f"step.out.r{s}", b["out"].shape, bf).zero_()
            elif check == "entry":
                self.outs[(s, "entry")] = f.block(f"entry.out.r{s}", (s, QKV_N), bf)
            else:
                for tail in tails:
                    width = QKV_N if tail == "front" else H
                    self.outs[(s, tail)] = f.block(f"out.{tail}.r{s}", (s, width), bf)
                self.outs[(s, "res")] = f.block(f"res_out.r{s}", (s, H), bf)
        f.planted()

    def announce(self, led, launches: int) -> None:
        """With a check's other announcements: the fence's records and its looks, the
        warm-up's and one a launch (a step, a replay) of the check's plan."""
        self.fence.announce(led, 1 + launches)

    def around(self, what, using, flags=None, idle=False):
        """The fence's looks around a launch (a step, a replay); the fail-stop worker
        has no fence."""
        if self.fence is None:
            return contextlib.nullcontext()
        return self.fence.around(what, using, flags, idle)

    def scratch_taken(self, widths):
        """() -> scratch -> the address the runner hands a launch of the width now."""
        r = self.runner

        def using():
            taken = {}
            for s in widths:
                taken[f"layer.scratch.r{s}"] = r.scratch[s].data_ptr()
                taken[f"entry.scratch.r{s}"] = r._entry_scratch[s].bytes.data_ptr()
            return taken

        return using

    def pools_taken(self, layers) -> dict:
        """Pool -> the address the launches of ``layers`` read for it: their rows of
        the runner's address tables, as the device holds them."""
        from sgl_amd_mono.minimax_m31.gfx942.draft_layer import WEIGHTS

        table = self.runner.tables.cpu()
        taken = {}
        for i in layers:
            taken[f"pool.k{i}"] = int(table[1 + i, WEIGHTS.index("k_cache")])
            taken[f"pool.v{i}"] = int(table[1 + i, WEIGHTS.index("v_cache")])
        return taken

    def layer_look(self, what, i, s, out, res_out):
        """The looks around layer ``i``'s launch of width ``s`` (or a replay of it)
        that writes ``out`` and ``res_out``: the addresses it takes are asked of the
        runner (its scratch, the pool rows of its table) and of the two tensors."""
        r, tail = self.runner, self.tail(i)

        def using():
            return {
                f"layer.scratch.r{s}": r.scratch[s].data_ptr(),
                f"out.{tail}.r{s}": out.data_ptr(),
                f"res_out.r{s}": res_out.data_ptr(),
                **self.pools_taken([i]),
            }

        return self.around(what, using, self.flags.get((s, "layer")))

    def step_look(self, what, s):
        """The looks around a whole step of width ``s`` (or a replay of it): its six
        launches are seen after the last, on the runner's own buffers of a step."""
        r = self.runner

        def using():
            b = r.bufs[s]
            taken = self.scratch_taken([s])()
            taken[f"step.out.r{s}"] = b["out"].data_ptr()
            for n in range(2):
                taken[f"step.qkv{n}.r{s}"] = b["qkv"][n].data_ptr()
                taken[f"step.res{n}.r{s}"] = b["res"][n].data_ptr()
            taken.update(self.pools_taken(range(LAYERS)))
            return taken

        return self.around(what, using, self.flags.get((s, "step")))

    @staticmethod
    def stale(*tensors):
        """``STALE`` in bf16 buffers a launch must write (not inside a capture)."""
        if not torch.cuda.is_current_stream_capturing():
            for t in tensors:
                t.view(torch.int16).fill_(STALE)

    # -------------------------------------------------------------- inputs
    def request(self, seed, prefix, gain="mixed"):
        """A request: its residual from ``seed``, the same on every rank; this rank's
        q / k / v of the block from ``seed`` and the rank."""
        bf = torch.bfloat16
        g = torch.Generator().manual_seed(seed)
        res = (torch.randn(QPR, H, generator=g) * 0.5).to(bf)
        gr = torch.Generator().manual_seed(seed * 131 + self.rank + 1)
        q = torch.randn(QPR, HQ, D, generator=gr)
        q = q / q.pow(2).mean(-1, keepdim=True).sqrt() * GAIN[gain]
        k = torch.randn(QPR, 1, D, generator=gr)
        k = k / k.pow(2).mean(-1, keepdim=True).sqrt()
        v = torch.randn(QPR, 1, D, generator=gr)
        qkv = torch.cat([q.reshape(QPR, QS), k.reshape(QPR, D), v.reshape(QPR, D)], 1)
        return dict(seed=seed, prefix=prefix, res=res, qkv=qkv.to(bf))

    def requests(self, prefixes, base=0, gain="mixed"):
        return [
            self.request(base + 17 * i + p % 1000, p, gain)
            for i, p in enumerate(prefixes)
        ]

    def step(self, reqs, regions=None, table_rows=None, pad=False):
        """A step of ``reqs`` (request b reads pool region ``regions[b]``): the
        tensors a launch takes, on the device. ``table_rows``: the rows of
        ``req_to_token``, the requests' at its end (by default every other row of a
        table of the step's own size). ``pad``: a padding request after them, as a
        graph replay of fewer requests than its width carries: SGLang's fill length
        for its prefix, the table's row 0 (zeros), pool row 0 and position 0 for
        each of its rows, zeros for its inputs."""
        dev, bs = self.dev, len(reqs)
        regions = list(range(bs)) if regions is None else regions
        longest = max(r["prefix"] for r in reqs)
        if table_rows is None:
            table_rows, of = 2 * bs + 1, [2 * b + 1 for b in range(bs)]
        else:
            of = [table_rows - 1 - 2 * b for b in range(bs)]
        cols = longest + QPR + 1
        table = torch.zeros(table_rows, cols, dtype=torch.int32, device=dev)
        out_loc = torch.empty(bs * QPR, dtype=torch.int64)
        pos = torch.empty(bs * QPR, dtype=torch.int64)
        j = torch.arange(QPR)
        for b, (r, reg) in enumerate(zip(reqs, regions)):
            p = r["prefix"]
            table[of[b], :p] = (reg * REGION + torch.arange(p) % RING).int().to(dev)
            out_loc[b * QPR : (b + 1) * QPR] = reg * REGION + RING + j
            pos[b * QPR : (b + 1) * QPR] = p + j
        seq = [r["prefix"] for r in reqs]
        qkv = torch.cat([r["qkv"] for r in reqs])
        res = torch.cat([r["res"] for r in reqs])
        if pad:
            bs, seq, of = bs + 1, seq + [PAD_LEN], of + [0]
            zeros = torch.zeros(QPR, dtype=torch.int64)
            out_loc, pos = torch.cat([out_loc, zeros]), torch.cat([pos, zeros])
            qkv = torch.cat([qkv, torch.zeros(QPR, QKV_N, dtype=qkv.dtype)])
            res = torch.cat([res, torch.zeros(QPR, H, dtype=res.dtype)])
        return dict(
            rows=bs * QPR,
            qkv=qkv.to(dev).contiguous(),
            res=res.to(dev).contiguous(),
            r2t=table,
            seq_lens=torch.tensor(seq, dtype=torch.int64, device=dev),
            rpi=torch.tensor(of, dtype=torch.int64, device=dev),
            out_loc=out_loc.to(dev),
            pos=pos.to(dev),
        )

    def embeddings(self, rows, seed):
        """The block's embeddings, the same on every rank."""
        g = torch.Generator().manual_seed(seed)
        x = (torch.randn(rows, H, generator=g) * 0.5).to(torch.bfloat16)
        return x.to(self.dev)

    # -------------------------------------------------------------- the launches
    def launch(self, i, st, out=None, res_out=None):
        """Layer ``i``'s launch on a step -> (out, the residual out). With neither
        given they are this width's two in the fence (``STALE`` ahead of the launch),
        which the width's next launch writes again."""
        rows, bf = st["rows"], torch.bfloat16
        assert (out is None) == (res_out is None)
        if out is None and self.fence is None:
            width = QKV_N if i + 1 < LAYERS else H
            out = torch.empty(rows, width, dtype=bf, device=self.dev)
            res_out = torch.empty(rows, H, dtype=bf, device=self.dev)
        elif out is None:
            out, res_out = self.outs[(rows, self.tail(i))], self.outs[(rows, "res")]
            self.stale(out, res_out)
        with self.layer_look(f"layer {i}, {rows} rows", i, rows, out, res_out):
            self.runner(
                self.tail(i),
                st["qkv"],
                st["res"],
                res_out,
                out,
                st["r2t"],
                st["seq_lens"],
                st["rpi"],
                st["out_loc"],
                st["pos"],
                SLOTS,
                MAXPOS,
                self.runner.tables[1 + i],
            )
        return out, res_out

    def fresh_pool(self, i):
        lay = self.lay[i]
        lay["pk"].copy_(lay["k0"])
        lay["pv"].copy_(lay["v0"])

    def run(self, i, st):
        """Layer ``i``'s launch on a pristine pool -> what it left, by name (copies:
        the next launch of the width writes the same buffers)."""
        self.fresh_pool(i)
        out, res_out = self.launch(i, st)
        torch.cuda.synchronize(self.dev)
        rows, lay = st["rows"], self.lay[i]
        got = dict(
            out=out.clone(),
            res_out=res_out.clone(),
            pk=lay["pk"].clone(),
            pv=lay["pv"].clone(),
        )
        for name, dtype, cols in (
            ("core", torch.bfloat16, QS),
            ("oxq", torch.uint8, QS),
            ("oxs", torch.uint8, 4 * (QS // S.ACT_GROUP)),
            ("resm", torch.bfloat16, H),
            ("xq", torch.uint8, H),
            ("xs", torch.uint8, XS),
            ("mid", torch.bfloat16, S.DENSE_INTER),
            ("xq2", torch.uint8, H),
            ("xs2", torch.uint8, XS),
            ("fused", torch.bfloat16, QKV_N),
        ):
            region = self.runner.region(rows, name).clone()
            got[name] = region.view(dtype).view(rows, cols)
        return got

    def entry(self, x, out, pos):
        """The step's first launch -> ``out`` (``STALE`` ahead of it)."""
        s, r = x.shape[0], self.runner

        def using():
            return {
                f"entry.scratch.r{s}": r._entry_scratch[s].bytes.data_ptr(),
                f"entry.out.r{s}": out.data_ptr(),
            }

        self.stale(out)
        with self.around(f"the entry, {s} rows", using, self.flags.get((s, "entry"))):
            r.entry(x, out, pos, MAXPOS, r.tables[0])

    def model(self, st, x):
        """The six launches of a step, as the served forward runs them -> (the final
        hidden states, the last residual), in the runner's buffers of this width."""
        s = st["rows"]
        with self.step_look(f"a step of {s} rows", s):
            hidden = self.runner.step(
                x,
                st["pos"],
                st["r2t"],
                st["seq_lens"],
                st["rpi"],
                st["out_loc"],
                SLOTS,
                MAXPOS,
            )
        return hidden, self.runner.bufs[s]["res"][(LAYERS - 1) % 2]

    # -------------------------------------------------------------- SGLang's
    @staticmethod
    def quant(xn):
        """SGLang's activation quant of normed rows, as bytes: (FP8 [rows, H], the
        f32 block scales [rows, XS])."""
        q, scale = S.act_quant(xn)
        rows = xn.shape[0]
        return (
            q.contiguous().view(torch.uint8).view(rows, -1),
            scale.contiguous().view(torch.uint8).view(rows, -1),
        )

    @staticmethod
    def laid(q, scale, plan):
        """``quant``'s rows as the launches' scratch holds them for the plan that reads
        them (``plan``: the draft layer's ``OPROJ_Q``, ``DENSE`` or ``QKV_Q``): by row,
        or by step (``fp8``): 16 rows a batch, a batch's bytes [64-wide K step][row]
        [64] and its scales [K block][row], the last batch with the rows it has."""
        from sgl_amd_mono.minimax_m31.gfx942 import draft_layer

        if not getattr(draft_layer, plan).by_step:
            return q, scale
        rows, qs, ss = q.shape[0], [], []
        for b in range(0, rows, 16):
            qb, sb = q[b : b + 16], scale[b : b + 16]
            n = qb.shape[0]
            qs.append(qb.reshape(n, -1, 64).permute(1, 0, 2).reshape(-1))
            ss.append(sb.reshape(n, -1, 4).permute(1, 0, 2).reshape(-1))
        return torch.cat(qs).view(rows, -1), torch.cat(ss).view(rows, -1)

    def reduced(self, partial):
        """SGLang's all-reduce of the ranks' bf16 partials: f32, in rank order from
        rank 0's, rounded to bf16 once."""
        parts = exchange(partial.cpu())
        acc = parts[0].float()
        for p in parts[1:]:
            acc = acc + p.float()
        return acc.to(torch.bfloat16).to(self.dev)

    def next_front(self, i, xn, pos, ref):
        """SGLang's ops from the normed rows ``xn`` to layer ``i``'s q, k and v."""
        lay = self.lay[i]
        ref["xq2"], ref["xs2"] = self.laid(*self.quant(xn), "QKV_Q")
        fused = ref["fused"] = S.fp8_linear(lay["qkv"], xn)
        q, k, v = fused.split([QS, D, D], dim=-1)
        q, k = self.qk(
            q, k, lay["q_w"], lay["k_w"], pos, self.rope, S.EPS, D, S.ROTARY_DIM, True
        )
        return q, k, v

    def chain(self, i, st, core):
        """SGLang's ops of layer ``i`` from an attention output ``core`` to the
        launch's outputs, by the launch's names. A collective call."""
        lay, ref = self.lay[i], {}
        ref["oxq"], ref["oxs"] = self.laid(*self.quant(core), "OPROJ_Q")
        red = self.reduced(S.fp8_linear(lay["o"], core))
        xn, ref["resm"] = S.add_norm(lay["post_norm"], red, st["res"])
        ref["xq"], ref["xs"] = self.laid(*self.quant(xn), "DENSE")
        ref["mid"] = S.swiglu(S.fp8_linear(lay["gu"], xn))
        red = self.reduced(S.fp8_linear(lay["dn"], ref["mid"]))
        if i + 1 == LAYERS:
            ref["out"], ref["res_out"] = S.add_norm(self.final_norm, red, ref["resm"])
            return ref
        nxt = self.lay[i + 1]
        xn2, ref["res_out"] = S.add_norm(nxt["in_norm"], red, ref["resm"])
        q, k, v = self.next_front(i + 1, xn2, st["pos"], ref)
        ref["out"] = torch.cat([q, k, v], dim=-1)
        return ref

    def stock_core(self, i, st, pool=None):
        """SGLang's attention of the block on layer ``i``'s pristine pool."""
        qkv, lay = st["qkv"], self.lay[i]
        k_cache, v_cache = (lay["k0"], lay["v0"]) if pool is None else pool
        return S.window_attn(
            qkv[:, :QS].contiguous(),
            qkv[:, QS : QS + D].contiguous(),
            qkv[:, QS + D :].contiguous(),
            k_cache,
            v_cache,
            st["r2t"],
            st["seq_lens"],
            st["rpi"],
        )

    def stock_model(self, st, x):
        """SGLang's ops end to end -> (the final hidden states, the last residual).
        A collective call."""
        ref = {}
        xn, residual = S.norm_only(self.lay[0]["in_norm"], x), x
        for i, lay in enumerate(self.lay):
            q, k, v = self.next_front(i, xn, st["pos"], ref)
            core = S.window_attn(
                q,
                k,
                v.contiguous(),
                lay["pk"],
                lay["pv"],
                st["r2t"],
                st["seq_lens"],
                st["rpi"],
            )
            red = self.reduced(S.fp8_linear(lay["o"], core))
            xn_post, resm = S.add_norm(lay["post_norm"], red, residual)
            mid = S.swiglu(S.fp8_linear(lay["gu"], xn_post))
            red = self.reduced(S.fp8_linear(lay["dn"], mid))
            last = i + 1 == LAYERS
            norm = self.final_norm if last else self.lay[i + 1]["in_norm"]
            xn, residual = S.add_norm(norm, red, resm)
        return xn, residual

    # -------------------------------------------------------------- the verdicts
    def clean(self, led, key):
        """No wait of the launches so far failed."""
        errors = self.runner.errors()
        led.claim(f"{key}.error_words", not any(errors.values()), str(errors))

    def expect(self, led, key, i, rows):
        """Announce the records ``judge`` gives a launch of layer ``i``."""
        for name in STAGES[self.tail(i)]:
            led.expect(f"{key}.{name}", rows)
        for name in JUDGED:
            led.expect(f"{key}.{name}")

    def judge(self, led, key, i, st, got):
        """Every stage of layer ``i``'s launch against SGLang's op on the launch's own
        input of that stage."""
        lay = self.lay[i]
        led.compare(f"{key}.core", got["core"], self.stock_core(i, st), BYTES)
        ref = self.chain(i, st, got["core"])
        for name, want in ref.items():
            how = NAN_BYTES if name == "resm" else BYTES
            led.compare(f"{key}.{name}", got[name], want, how)
        want_k, want_v = lay["k0"].clone(), lay["v0"].clone()
        want_k[st["out_loc"], 0] = st["qkv"][:, QS : QS + D]
        want_v[st["out_loc"], 0] = st["qkv"][:, QS + D :]
        led.compare(f"{key}.pool_k", got["pk"], want_k, BYTES)
        led.compare(f"{key}.pool_v", got["pv"], want_v, BYTES)
        self.clean(led, key)
        return ref


# ------------------------------------------------------------------ the checks
def sets_of(rows):
    sets = PREFIXES[rows]
    return [sets[0], sets[-1]] if QUICK else sets


def check_stages(m, led, a):
    i, cases = a.layer, []
    for n, prefixes in enumerate(sets_of(a.rows)):
        gain = ("mixed", "flat", "peaky")[n % 3]
        key = f"stages.l{i}.r{a.rows}.p{'_'.join(map(str, prefixes))}.{gain}"
        m.expect(led, key, i, a.rows)
        cases.append((key, prefixes, gain))
    m.announce(led, len(cases))
    for key, prefixes, gain in cases:
        st = m.step(m.requests(prefixes, base=1000 * a.rows, gain=gain))
        m.judge(led, key, i, st, m.run(i, st))


def check_table(m, led, a):
    i, rows = a.layer, a.rows
    key = f"table.l{i}.r{rows}"
    m.expect(led, key, i, rows)
    m.announce(led, 1)
    # the table's columns follow the longest prefix: 30008 columns, 4.8 GB
    prefixes = [30000, 300, 4096, 5][: rows // QPR]
    st = m.step(m.requests(prefixes, base=40), table_rows=TABLE_ROWS)
    table = st["r2t"]
    first = int(st["rpi"].min()) * table.shape[1] * table.element_size()
    led.claim(
        f"{key}.past_4_gib", first >= 1 << 32, f"the first row read at byte {first}"
    )
    m.judge(led, key, i, st, m.run(i, st))


def check_entry(m, led, a):
    rows, bf = a.rows, torch.bfloat16
    key = f"entry.r{rows}"
    for name in ("xq2", "xs2", "fused", "out", "twice"):
        led.expect(f"{key}.{name}", rows)
    led.expect(f"{key}.error_words")
    m.announce(led, 2)
    st = m.step(m.requests(PREFIXES[rows][0], base=30))
    x = m.embeddings(rows, 31 + rows)
    out = m.outs[(rows, "entry")]  # both launches write it: the first one's is copied
    m.entry(x, out, st["pos"])
    torch.cuda.synchronize(m.dev)
    got = {"out": out.clone()}
    for name, dtype, cols in (
        ("xq2", torch.uint8, H),
        ("xs2", torch.uint8, XS),
        ("fused", bf, QKV_N),
    ):
        region = m.runner.entry_region(rows, name).clone()
        got[name] = region.view(dtype).view(rows, cols)
    ref = {}
    xn = S.norm_only(m.lay[0]["in_norm"], x)
    q, k, v = m.next_front(0, xn, st["pos"], ref)
    ref["out"] = torch.cat([q, k, v], dim=-1)
    for name, want in ref.items():
        led.compare(f"{key}.{name}", got[name], want, BYTES)
    m.entry(x, out, st["pos"])
    torch.cuda.synchronize(m.dev)
    led.compare(f"{key}.twice", out, got["out"], BYTES)
    m.clean(led, key)


def check_twice(m, led, a):
    i = a.layer
    names = ("out", "res_out", "core", "oxq", "oxs", "xq", "xs", "mid", "pk", "pv")
    for name in (*names, "error_words"):
        led.expect(f"twice.l{i}.r{a.rows}.{name}")
    m.announce(led, 2)
    st = m.step(m.requests(PREFIXES[a.rows][-1], base=50))
    first, second = m.run(i, st), m.run(i, st)
    for name in names:
        led.compare(f"twice.l{i}.r{a.rows}.{name}", second[name], first[name], BYTES)
    m.clean(led, f"twice.l{i}.r{a.rows}")


def check_rows(m, led, a):
    i, rows = a.layer, a.rows
    if rows == QPR:
        led.error(
            "rows", "a step of one request has no other request: --rows 14 or more"
        )
        return
    bs = rows // QPR
    orders = ([0, 1, 2, 3][:bs], [3, 2, 1, 0][:bs], [1, 3, 0, 2][:bs])

    def key_of(order, n):
        return f"rows.l{i}.r{rows}.{''.join(map(str, order))}.request{n}"

    for order in orders:
        for n in order:
            for name in ("out", "res_out"):
                led.expect(f"{key_of(order, n)}.{name}", QPR)
    led.expect(f"rows.l{i}.r{rows}.error_words")
    pool = [m.request(900 + n, p) for n, p in enumerate((300, 4096, 5, 9000))]
    # a launch a request alone, then one an order
    m.announce(led, len(pool) + len(orders))
    alone = {n: m.run(i, m.step([r], regions=[n])) for n, r in enumerate(pool)}
    for order in orders:
        got = m.run(i, m.step([pool[n] for n in order], regions=order))
        for place, n in enumerate(order):
            sl = slice(place * QPR, (place + 1) * QPR)
            for name in ("out", "res_out"):
                led.compare(
                    f"{key_of(order, n)}.{name}", got[name][sl], alone[n][name], BYTES
                )
    m.clean(led, f"rows.l{i}.r{rows}")


def check_pad(m, led, a):
    i, rows = a.layer, a.rows
    if rows == QPR:
        led.error("pad", "a step of a request and a padding request: --rows 14 or more")
        return
    key = f"pad.l{i}.r{rows}"
    names = ("out", "res_out", "pool_k", "pool_v")
    for name in names:
        led.expect(f"{key}.{name}")
    led.expect(f"{key}.error_words")
    m.announce(led, 2)
    # pool row 0 is the padding slot: the requests' regions start after it
    live = rows // QPR - 1
    reqs = m.requests(PREFIXES[rows - QPR][-1], base=800)
    regions = list(range(1, live + 1))
    want = m.run(i, m.step(reqs, regions=regions))
    got = m.run(i, m.step(reqs, regions=regions, pad=True))
    for name in ("out", "res_out"):
        led.compare(f"{key}.{name}", got[name][: rows - QPR], want[name], BYTES)
    led.compare(f"{key}.pool_k", got["pk"][1:], want["pk"][1:], BYTES)
    led.compare(f"{key}.pool_v", got["pv"][1:], want["pv"][1:], BYTES)
    m.clean(led, key)


def check_replay(m, led, a, widths):
    i, dev, turns = a.layer, m.dev, 3
    for rows in widths:
        led.expect(f"replay.l{i}.r{rows}.steps_differ")
        for turn in range(turns):
            for name in ("out", "res_out", "pool_k", "pool_v"):
                led.expect(f"replay.l{i}.r{rows}.turn{turn}.{name}")
    led.expect(f"replay.l{i}.error_words")
    # a width: two eager launches, then a replay a turn (its capture runs nothing)
    m.announce(led, len(widths) * (2 + turns))
    graphs = {}
    for rows in widths:
        sets = PREFIXES[rows]
        sa = m.step(m.requests(sets[0], base=70))
        sb = m.step(m.requests(sets[-1], base=71))
        other, eager = m.run(i, sa), m.run(i, sb)
        # a graph that kept the captured step's values would not pass for step b's
        differ = not J.same_bytes(other["out"], eager["out"])
        led.claim(f"replay.l{i}.r{rows}.steps_differ", differ, "the two steps' outputs")
        # the graph's buffers: step a's, the table wide enough for step b's
        bufs = dict(sa)
        cols = max(sa["r2t"].shape[1], sb["r2t"].shape[1])
        bufs["r2t"] = torch.zeros(
            sa["r2t"].shape[0], cols, dtype=torch.int32, device=dev
        )
        bufs["r2t"][:, : sa["r2t"].shape[1]] = sa["r2t"]
        # the graph's outputs: the width's two in the fence (``eager`` holds copies)
        out, res_out = m.outs[(rows, m.tail(i))], m.outs[(rows, "res")]
        m.fresh_pool(i)
        torch.cuda.synchronize(dev)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            m.launch(i, bufs, out, res_out)
        torch.cuda.synchronize(dev)
        graphs[rows] = (graph, bufs, sb, eager, out, res_out)
    for turn in range(turns):
        for rows in widths:
            graph, bufs, sb, eager, out, res_out = graphs[rows]
            for name in ("qkv", "res", "seq_lens", "rpi", "out_loc", "pos"):
                bufs[name].copy_(sb[name])
            bufs["r2t"].zero_()
            bufs["r2t"][:, : sb["r2t"].shape[1]] = sb["r2t"]
            m.fresh_pool(i)
            out.zero_()
            res_out.zero_()
            what = f"replay {turn} of layer {i}, {rows} rows"
            with m.layer_look(what, i, rows, out, res_out):
                graph.replay()
            torch.cuda.synchronize(dev)
            key = f"replay.l{i}.r{rows}.turn{turn}"
            led.compare(f"{key}.out", out, eager["out"], BYTES)
            led.compare(f"{key}.res_out", res_out, eager["res_out"], BYTES)
            led.compare(f"{key}.pool_k", m.lay[i]["pk"], eager["pk"], BYTES)
            led.compare(f"{key}.pool_v", m.lay[i]["pv"], eager["pv"], BYTES)
    m.clean(led, f"replay.l{i}")


def check_special(m, led, a):
    i, rows = a.layer, a.rows
    if rows != 2 * QPR:
        led.error("special", "a step of two requests: --rows 14")
        return
    nan, inf = float("nan"), float("inf")
    lay = m.lay[i]

    def at(name, row, col, value):
        def mutate(st):
            st[name][row, col] = value

        return mutate

    def payload(st):
        st["qkv"].view(torch.int16)[0, 5] = 0x7FC1

    cases = {
        "q_nan": at("qkv", 0, 5, nan),
        "q_nan_payload": payload,
        "q_inf": at("qkv", 1, 300, inf),
        "q_minus_inf": at("qkv", 6, QS - 1, -inf),
        "k_nan": at("qkv", 2, QS + 7, nan),
        "k_inf": at("qkv", 2, QS + 7, inf),
        "v_nan": at("qkv", 3, QS + D + 9, nan),
        "v_inf": at("qkv", 3, QS + D + 9, inf),
        "res_nan": at("res", 4, 1000, nan),
        "res_inf": at("res", 4, 1000, inf),
        "res_huge": lambda st: st["res"][5, :256].fill_(3.0e38),
        # values whose products leave f32
        "q_big": at("qkv", 1, 300, 1.0e30),
        "k_big": at("qkv", 2, QS + 7, 1.0e30),
        "v_big": at("qkv", 3, QS + D + 9, 3.0e38),
        "window_k_nan": ("k0", nan),
        "window_k_inf": ("k0", inf),
        "window_k_big": ("k0", 1.0e30),
        "window_v_inf": ("v0", inf),
        "window_v_big": ("v0", 3.0e38),
        # every score of head 0 is -inf (q's dim 0 is -inf, every key's is positive)
        "all_minus_inf": None,
    }
    for name in cases:
        key = f"special.l{i}.{name}"
        m.expect(led, key, i, rows)
        for out in ("out", "res_out"):
            led.expect(f"{key}.other.{out}", QPR)
    # the two steps without a special value, then a launch a case
    m.announce(led, 2 + len(cases))
    reqs = [m.request(950, 300), m.request(951, 5000)]
    base = m.run(i, m.step(reqs))
    # a request of 3 window keys for the all -inf case, and the step without it
    few = [m.request(952, 3), m.request(951, 5000)]
    base_few = m.run(i, m.step(few, regions=[2, 1]))
    for name, mutate in cases.items():
        st, other = m.step(reqs), base
        slot = int(st["r2t"][int(st["rpi"][0]), 250])  # a key of request 0's window
        keep = (lay["k0"][slot].clone(), lay["v0"][slot].clone())
        keep3 = None
        if mutate is None:
            st, other = m.step(few, regions=[2, 1]), base_few
            slots3 = st["r2t"][int(st["rpi"][0]), :3].to(torch.int64)
            keep3 = (slots3, lay["k0"][slots3].clone())
            lay["k0"][slots3, 0, 0] = 1.0
            st["qkv"][:QPR, QS] = 1.0  # the block's own keys, dim 0
            st["qkv"][:QPR, 0] = -inf  # head 0's q, dim 0, of the request's rows
        elif isinstance(mutate, tuple):
            lay[mutate[0]][slot, 0, 3] = mutate[1]
        else:
            mutate(st)
        got = m.run(i, st)
        key = f"special.l{i}.{name}"
        m.judge(led, key, i, st, got)
        lay["k0"][slot], lay["v0"][slot] = keep
        if keep3 is not None:
            lay["k0"][keep3[0]] = keep3[1]
        for out in ("out", "res_out"):
            led.compare(f"{key}.other.{out}", got[out][QPR:], other[out][QPR:], BYTES)


def check_model(m, led, a):
    rows, dev = a.rows, m.dev
    sets, replays = sets_of(rows)[-2:], 2
    for prefixes in sets:
        key = f"model.r{rows}.p{'_'.join(map(str, prefixes))}"
        for name in ("hidden", "residual", "graph"):
            led.expect(f"{key}.{name}", rows)
        led.expect(f"{key}.error_words")
    # a set: the step, then its graph's replays (the capture runs nothing)
    m.announce(led, len(sets) * (1 + replays))
    for n, prefixes in enumerate(sets):
        st = m.step(m.requests(prefixes, base=600 + rows))
        x = m.embeddings(rows, 500 + rows + n)
        for i in range(LAYERS):
            m.fresh_pool(i)
        want_h, want_r = m.stock_model(st, x)
        for i in range(LAYERS):
            m.fresh_pool(i)
        got_h, got_r = m.model(st, x)
        torch.cuda.synchronize(dev)
        key = f"model.r{rows}.p{'_'.join(map(str, prefixes))}"
        led.compare(f"{key}.hidden", got_h, want_h, BYTES)
        led.compare(f"{key}.residual", got_r, want_r, BYTES)
        first = got_h.clone()
        for i in range(LAYERS):
            m.fresh_pool(i)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            hidden, _ = m.model(st, x)
        for turn in range(replays):
            for i in range(LAYERS):
                m.fresh_pool(i)
            hidden.zero_()
            with m.step_look(f"replay {turn} of a step of {rows} rows", rows):
                graph.replay()
            torch.cuda.synchronize(dev)
        led.compare(f"{key}.graph", hidden, first, BYTES)
        m.clean(led, key)


def check_kv(led, a, rank):
    """The KV write: a launch of its own on one GPU, every rank its own weights."""
    from sgl_amd_mono.minimax_m31.gfx942 import draft_kv
    from sgl_amd_mono.minimax_m31.gfx942.draft_runner import DraftRunner, kv_rows

    dev, bf = torch.device("cuda", torch.cuda.current_device()), torch.bfloat16
    real = a.weights == "real"
    rows = kv_rows(a.rows)  # the verify step's rows
    vpr = rows // (a.rows // QPR)
    linears, k_ws = [], []
    for i in range(LAYERS):
        if real:
            linears.append(S.real_fp8_linear("draft_qkv", f"d{i}", rank, dev))
            k_ws.append(S.real_norm_weight("self_attn.k_norm", f"d{i}", dev))
        else:
            linears.append(S.random_fp8_linear("draft_qkv", 4000 + 10 * i + rank, dev))
            g = torch.Generator().manual_seed(300 + i)
            k_ws.append((torch.randn(D, generator=g) * 0.3).to(bf).to(dev))
    if real:
        hnorm_w = S.real_draft_weight("hidden_norm.weight", dev).contiguous()
    else:
        g = torch.Generator().manual_seed(299)
        hnorm_w = (torch.randn(H, generator=g) * 0.2).to(bf).to(dev)
    k_ws = [w.contiguous() for w in k_ws]
    rope, _ = S.rope_table(MAXPOS, dev)
    rope = rope.to(dev)
    cos_sin = rope.cos_sin_cache.to(device=dev, dtype=torch.float32).contiguous()
    stock_layers = [
        argparse.Namespace(qkv=lin, k_norm=S.gemma_norm(w), k_norm_weight=w)
        for lin, w in zip(linears, k_ws)
    ]
    slots = 4096
    gp = torch.Generator(device=dev).manual_seed(8000 + rank)
    pool0 = [
        (
            torch.randn(slots, 1, D, device=dev, generator=gp).to(bf),
            torch.randn(slots, 1, D, device=dev, generator=gp).to(bf),
        )
        for _ in range(LAYERS)
    ]
    runner = DraftRunner(dev, (a.rows,), a.deadline)
    # the fence: the pools the write stores to and the runner's scratch, swapped
    # ahead of its first launch (zeroed, a tensor as its own is)
    fence = G.Fence(dev)
    layout, scratch = draft_kv.scratch_layout(rows), f"kv.scratch.r{rows}"
    runner._kv_scratch[rows] = fence.scratch(
        scratch, draft_kv.scratch_bytes(rows), layout
    )
    got = [
        tuple(fence.block(f"kv.{name}{i}", (slots, 1, D), bf) for name in "kv")
        for i in range(LAYERS)
    ]
    fence.planted()
    # the tagged pairs every write stores anew: a row's norm, a projection task's
    flags = {scratch: [layout["nflag"], layout["pflag"]]}

    def own():
        return {scratch: runner._kv_scratch[rows].data_ptr()}

    def using():
        """What a write takes: the scratch, and the pool rows of the launch's table."""
        table, taken = runner.ltab.cpu(), own()
        for i in range(LAYERS):
            taken[f"kv.k{i}"] = int(table[i, draft_kv.LT_KPOOL])
            taken[f"kv.v{i}"] = int(table[i, draft_kv.LT_VPOOL])
        return taken

    # the warm-up writes a pool of its own, and no row of it
    with fence.around("the warm-up", own, flags):
        runner.warm(
            [(lin.weight, lin.scale, w) for lin, w in zip(linears, k_ws)], hnorm_w
        )
    bs = rows // vpr
    commits = [[vpr] * bs, [0] * bs, [(3 * b + 1) % (vpr + 1) for b in range(bs)]]
    commits, turns = (commits[::2] if QUICK else commits), 2
    # the warm-up's look, then one a write
    fence.announce(led, 1 + len(commits) * turns)
    for n, commit in enumerate(commits):
        g = torch.Generator(device=dev).manual_seed(1000 + 37 * n + rows + rank)
        x = torch.randn(rows, H // 128, 128, device=dev, generator=g)
        spread = torch.randint(-6, 7, (rows, H // 128, 1), device=dev, generator=g)
        x = (x * torch.exp2(spread.float())).view(rows, H).to(bf).contiguous()
        prefix = torch.randint(1, MAXPOS - vpr, (bs,), device=dev, generator=g)
        positions = (prefix[:, None] + torch.arange(vpr, device=dev)[None, :]).reshape(
            -1
        )
        positions = positions.to(torch.int64).contiguous()
        locs = torch.randperm(slots, device=dev, generator=g)[:rows].contiguous()
        commit_lens = torch.tensor(commit, dtype=torch.int32, device=dev)
        want = {}
        for i, (k, v) in enumerate(pool0):
            want[f"k{i}"], want[f"v{i}"] = k.clone(), v.clone()
        S.draft_kv_write(
            x,
            S.gemma_norm(hnorm_w),
            stock_layers,
            rope,
            positions,
            locs.view(bs, vpr),
            commit_lens,
            want,
        )
        for (k, v), (k0, v0) in zip(got, pool0):
            k.copy_(k0)
            v.copy_(v0)
        runner.bind_layers(
            [
                (lin.weight, lin.scale, w, k, v)
                for lin, w, (k, v) in zip(linears, k_ws, got)
            ]
        )
        said = "_".join(map(str, commit))
        for turn in range(turns):  # the second write finds the first one's rows
            what = f"the KV write, commit {said}, turn {turn}"
            with fence.around(what, using, flags):
                runner.write_kv(
                    x, hnorm_w, cos_sin, positions, locs, commit_lens, slots
                )
            torch.cuda.synchronize(dev)
            key = f"kv.r{a.rows}.commit{said}.turn{turn}"
            for i, (k, v) in enumerate(got):
                led.compare(f"{key}.k{i}", k, want[f"k{i}"], BYTES)
                led.compare(f"{key}.v{i}", v, want[f"v{i}"], BYTES)
        errors = runner.errors()
        led.claim(f"kv.r{a.rows}.error_words", not any(errors.values()), str(errors))
    fence.settle(led)


_KV_RUNNERS = {}


def draft_kv(case):
    """The candidate of ``check_gfx942.py --segment draft_kv``: the draft's KV write
    as the spec's runner launches it (``DraftRunner.write_kv``, which holds every
    buffer to the bytes the launch reads and writes of it)."""
    st, w, i = case.step, case.weights, case.inputs
    runner = case.cache["runner"]
    runner.write_kv(
        i["hidden"],
        w.hidden_norm_weight,
        w.rope.cos_sin_cache,
        st.positions,
        st.out_cache_loc,
        i["commit_lens"],
        case.state["k0"].shape[0],
    )
    res = {}
    if not torch.cuda.is_current_stream_capturing():
        torch.cuda.synchronize()
        errors = runner.errors()
        ok = not any(errors.values())
        res["_claims"] = [("error_words", ok, f"guard error words {errors}")]
    return res


def _draft_kv_bind(case):
    """The launch of the case's width, built once, and the case's pools behind its
    table: the host's writes, outside any capture."""
    from sgl_amd_mono.minimax_m31.gfx942.draft_runner import DraftRunner

    rows, dev = case.step.rows, case.state["k0"].device
    if rows not in _KV_RUNNERS:
        assert not torch.cuda.is_current_stream_capturing()
        width = rows // S.VERIFY_ROWS * QPR  # the draft rows of these verify rows
        _KV_RUNNERS[rows] = DraftRunner(dev, (width,), 20.0)
    runner = case.cache["runner"] = _KV_RUNNERS[rows]
    runner.bind_layers(
        [
            (
                layer.qkv.weight,
                layer.qkv.scale,
                layer.k_norm_weight,
                case.state[f"k{n}"],
                case.state[f"v{n}"],
            )
            for n, layer in enumerate(case.weights.layers)
        ]
    )


draft_kv.bind = _draft_kv_bind


def stall(m, a, rank):
    """``--launches`` launches of one step (``STALL_PREFIX`` keys a request), a line
    a finished launch with the runner's error words. A launch that stops does not
    come back: the process ends by the runtime's signal."""
    st = m.step(m.requests([STALL_PREFIX] * (a.rows // QPR), base=120))
    # the ranks build at their own pace (a stalled one compiles another kernel)
    dist.barrier()
    with open(os.path.join(a.progress, f"rank{rank}.log"), "w") as f:
        for n in range(a.launches):
            m.launch(a.layer, st)
            torch.cuda.synchronize(m.dev)
            f.write(f"{n} {m.runner.errors()}\n")
            f.flush()
            os.fsync(f.fileno())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", required=True)
    ap.add_argument("--rows", type=int, default=7, help="the step's rows: 7 a request")
    ap.add_argument("--layer", type=int, default=0, help="the draft layer: 0 .. 4")
    ap.add_argument("--weights", choices=("random", "real"), default="random")
    ap.add_argument(
        "--deadline", type=float, default=60.0, help="seconds a wait may take"
    )
    ap.add_argument(
        "--stop", type=int, default=0, help="1: the launches a server builds"
    )
    ap.add_argument("--launches", type=int, default=8)
    ap.add_argument("--progress", default="")
    ap.add_argument("--rank", type=int, default=-1, help="(stall) this process's rank")
    ap.add_argument("--init-file", default="", help="(stall) the group's rendezvous")
    a = ap.parse_args()
    assert a.rows in S.DRAFT_WIDTHS and 0 <= a.layer < LAYERS, (a.rows, a.layer)
    if a.rank >= 0:
        rank, tp = a.rank, S.TP
        torch.cuda.set_device(rank)
        dist.init_process_group(
            "gloo", init_method=f"file://{a.init_file}", rank=rank, world_size=tp
        )
    else:
        rank, tp = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("gloo")
    assert tp in (1, S.TP), f"the draft's launches are built for TP {S.TP}, not {tp}"
    led = J.Ledger(f"rank {rank}: {a.check} rows {a.rows} layer {a.layer} {a.weights}")
    if a.check == "kv":
        check_kv(led, a, rank)
    else:
        widths = sorted({a.rows} | ({QPR} if a.check in ("rows", "replay") else set()))
        if a.check == "pad" and a.rows > QPR:
            widths = [a.rows - QPR, a.rows]
        if a.check == "replay" and a.rows == QPR:
            widths = [QPR, 2 * QPR]
        # a whole step runs both tails; a layer's checks build its own
        tails = ("front", "final") if a.check == "model" else (Draft.tail(a.layer),)
        m = Draft(a, rank, tp, widths, tails)
        if a.check == "stall":
            stall(m, a, rank)
            return 0
        if a.check == "replay":
            check_replay(m, led, a, widths)
        else:
            checks = {
                "stages": check_stages,
                "entry": check_entry,
                "twice": check_twice,
                "rows": check_rows,
                "special": check_special,
                "pad": check_pad,
                "table": check_table,
                "model": check_model,
            }
            checks[a.check](m, led, a)
        m.fence.settle(led)
    passed = led.verdict()
    dist.barrier()
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
