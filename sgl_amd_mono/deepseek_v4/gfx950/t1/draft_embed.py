# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4-Pro's DSpark draft: its input embedding in one launch (the assembler's segment ``d.embed``,
order 1010).

What stock runs (``DeepseekV4ForCausalLMDSpark.forward_embed``, ``sglang/srt/models/deepseek_v4_dspark.py``;
``VocabParallelEmbedding.forward``, ``sglang/srt/layers/vocab_parallel_embedding.py``): mask the ids outside
this rank's vocab shard, gather the shard's rows, zero the masked ones, the TP all-reduce, then repeat the [S, H]
result to the 4 mHC streams -- about 5-7 launches and one collective.

Here, one group of 224 tasks (a 32-column tile of the hidden each): threads 0 .. 4 S - 1 take (row t, oct o) --
this rank's 8 bf16 of row t (the shard's row when the id is this rank's, zeros otherwise) -> the two-shot
sentinel sum (``stages/allreduce.tile_allreduce``: every rank's partials summed in rank order in fp32, rounded
once) -> the 8 bf16 stored to the 4 streams of x4 [S, 4, 7168] (``_expand_hc``'s layout).

Bitwise as stock: the shards partition the ids (no padding, no added vocab: checked at build), so exactly one
rank's partial is nonzero and the fp32 sum of it with zeros, rounded once, is the row itself.
Waits: the sum's two polls (owner: the 8 sources' pushes; every rank: the owner's reduced oct), under the
launch's guard (the assembler's runtime); no in-launch hand-off to another group. Peer region: ``sent_bytes(S, 8)`` a
parity half, filled with SENT (the all-reduce's protocol; the reader re-arms what it read).
"""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T

from sgl_amd_mono.common.ops import rsrc
from sgl_amd_mono.deepseek_v4.gfx950.stages import allreduce as AR
from sgl_amd_mono.deepseek_v4.gfx950.t1 import span_plan as LA

H = 7168
WORDS = H // 2  # bf16 pairs a row
TILES = H // 32  # 224: the all-reduce's 32-column tiles
HC = 4  # mHC streams

SGLANG_READS = {
    "srt/layers/layer_boundary/__init__.py": ("get_attn_tp_context",),
    "srt/layers/layer_boundary/adapters/attention.py": ("input_scattered",),
    "srt/layers/vocab_parallel_embedding.py": (
        "shard_indices",
        "org_vocab_start_index",
        "org_vocab_end_index",
        "num_org_vocab_padding",
        "added_vocab_start_index",
        "added_vocab_end_index",
        "tp_size",
        "output_dtype",
        "weight",
    ),
    "srt/models/deepseek_v4_dspark.py": ("embed_tokens", "forward_embed"),
}


@dataclass(frozen=True)
class EmbedCfg:
    rows: int = 6  # S: the draft block's rows (batch x 6)
    order: int = 1010  # the assembler's d.embed


@flyc.jit
def embed_body(c, u):
    a = c["a"]
    S, tid = c["S"], c["tid"]
    arc = {"S": S, "tid": tid, "bid": u}
    AR.bind(arc, c["sym"], c["peers"], c["rank"], c["ep"], c["half"], c["peer_off"])
    r_ids, r_emb, r_out = rsrc(a["ids"]), rsrc(a["emb"]), rsrc(a["out"])
    vstart, vrows = fx.Int32(a["vstart"]), fx.Int32(a["vrows"])

    def load(t, o):
        tok = fx.Int32(
            bo.buffer_load(r_ids, 2 * t, vec_width=1, dtype=T.i32)
        )  # int64 ids: the low word
        loc = tok - vstart
        own = (loc >= fx.Int32(0)) & (loc < vrows)
        row = fx.Int32(own.select(loc, fx.Int32(0)))
        v = fx.Vector(
            bo.buffer_load(
                r_emb, row * WORDS + 16 * u + 4 * o, vec_width=4, dtype=T.i32
            )
        )
        return [fx.Int32(own.select(v[e], fx.Int32(0))) for e in range(4)]

    def store(t, o, words):
        vec = fx.Vector.from_elements(words, fx.Int32)
        for h in range_constexpr(HC):
            bo.buffer_store(vec, r_out, (t * HC + h) * WORDS + 16 * u + 4 * o)

    AR.tile_allreduce(arc, u, load, store)


def group(cfg: EmbedCfg = EmbedCfg()):
    A = LA.Arg
    return LA.Group(
        "d_embed",
        cfg.order,
        TILES,
        None,
        (A("ids"), A("emb"), A("vstart", "i32"), A("vrows", "i32"), A("out")),
        embed_body,
        gives=(LA.Give("d_x4", "buffer", arg="out", readers=()),),
        peer_bytes=AR.sent_bytes(cfg.rows, 8),
        peer_init="sent",
    )


def build_embed(cfg: EmbedCfg = EmbedCfg(), placement=None, timeline=False):
    """The embedding alone (family ``draft_embed_s<rows>``): 224 tasks, resident rotation."""
    from sgl_amd_mono.deepseek_v4.gfx950.t1 import assembler as L

    return L.assemble(
        [group(cfg)],
        placement=placement or LA.Placement(),
        family=f"draft_embed_s{cfg.rows}",
        timeline=timeline,
        tp=8,
        rows=cfg.rows,
        name=f"dsv4_draft_embed_r{cfg.rows}",
    )


def shard_of(emb):
    """(weight [rows, 7168] bf16, vocab start, rows) of a VocabParallelEmbedding this launch reads, or raise."""
    import torch

    if emb is None:
        raise NotImplementedError(
            "no embedding attached to the draft (attach_shared_modules)"
        )
    si = emb.shard_indices
    added = int(si.added_vocab_end_index) - int(si.added_vocab_start_index)
    if added or int(si.num_org_vocab_padding):
        raise NotImplementedError(
            f"vocab padding {si.num_org_vocab_padding} / added vocab {added}"
        )
    start, end = int(si.org_vocab_start_index), int(si.org_vocab_end_index)
    w = emb.weight.data
    if (
        w.dtype != torch.bfloat16
        or w.dim() != 2
        or w.shape[1] != H
        or w.shape[0] < end - start
        or not w.is_contiguous()
    ):
        raise NotImplementedError(f"embedding shard {tuple(w.shape)} {w.dtype}")
    if getattr(emb, "output_dtype", None) not in (None, torch.bfloat16):
        raise NotImplementedError(f"embedding output dtype {emb.output_dtype}")
    if int(getattr(emb, "tp_size", 8)) != 8:
        raise NotImplementedError(f"embedding TP {emb.tp_size}")
    return w, start, end - start


class EmbedLaunch:
    """One rank's embedding launch: input_ids [S] int64 -> x4 [S, 4, 7168] bf16 (a buffer it owns).
    Built collectively (the family's peer buffer is an IPC exchange over ``group``).

    The embedding itself is the target's, attached to the draft after the monokernel build
    (``DSparkWorkerV2`` calls ``attach_shared_modules`` once the draft's model runner exists:
    ``dspark_worker_v2.py:379``; the build runs inside that runner's ``load_model``,
    ``model_runner.py:1595``): it is resolved at the first call, the graph runner's warmup step."""

    def __init__(self, model, device, rank, tp, group_, rows, deadline_s):
        import torch

        from sgl_amd_mono.deepseek_v4.gfx950.t1 import span_runtime as LR

        self.model = model
        self.b = build_embed(EmbedCfg(rows=rows))
        self.fs = LR.FamilyState(
            device, [self.b.plan], rank=rank, tp=tp, group=group_, deadline_s=deadline_s
        )
        self.b.compile_only()  # every rank compiled before any rank's first launch waits on its peers
        self.x4 = torch.zeros(rows, HC, H, dtype=torch.bfloat16, device=device)
        self.rows = rows
        self.w = None
        self.resolved = False
        self.why = ""

    def resolve(self):
        """The shard this launch reads, from the embedding attached by now; on a layout it does not read, SGLang's
        embedding for good (the same modules on every rank: every rank decides alike)."""
        self.resolved = True
        try:
            self.w, self.vstart, self.vrows = shard_of(self.model.embed_tokens)
        except Exception as e:  # noqa: BLE001 (an unattached or unexpected embedding)
            self.w, self.why = None, f"{type(e).__name__}: {e}"
            import logging

            logging.getLogger(__name__).warning(
                "draft embedding: SGLang's runs (%s)", self.why
            )

    def __call__(self, input_ids):
        from sglang.srt.layers.layer_boundary import (
            get_attn_tp_context,  # vocab_parallel_embedding.py:29
        )

        if not self.resolved:
            self.resolve()
        if self.w is None or get_attn_tp_context().input_scattered:
            # input_scattered: stock does no all-reduce then; keep its path (every rank alike)
            return self.model.forward_embed(input_ids)
        by = {
            "ids": input_ids.data_ptr(),
            "emb": self.w.data_ptr(),
            "vstart": self.vstart,
            "vrows": self.vrows,
            "out": self.x4.data_ptr(),
        }
        v = dict(self.fs.runtime_args())
        for p in self.b.params:
            if p not in v:
                v[p] = by[p.split("_", 2)[2] if p.startswith("d_embed_") else p]
        self.b(v)
        return self.x4

    def errors(self) -> list:
        return self.fs.errors()
