# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from karverma-amd/vllm's port (vllm/models/deepseek_v41/amd/mono/gfx1250/
# tables.py), itself from ROCm/ATOM (https://github.com/ROCm/ATOM) pull request 4540 at
# e136fee24, MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/models/deepseek_v41/mono/gfx1250/tables.py
"""The step kernel's pointer tables, from the checkpoint copies and SGLang's caches.

- ``fptab``: ``step.FPTRS``, then ``step.ATAB``, then one ``step.LKEYS`` row a layer: the
  40 target layers, the 3 draft layers, the draft entry's row (draft layer 0's attention
  front) and the target entry's (layer 0's);
- ``tp``: ``tail.TPTRS`` (head, sampling, verify, draft head, Markov);
- ``ctxtab``: ``draft_ctx.CTPTRS`` (the draft context KV), its address in ``fptab``.

The weights are this rank's checkpoint copies (``weights``); the Engram tables and the
RoPE tables come from SGLang's modules. SGLang's caches (``DeepSeekV4TokenToKVPool``,
``KVLayout.V4`` pages) are bound by ``bind_caches`` once the pool exists, and each
step's page tables by ``bind_step``; both refill the device tables only when an address
or a stride changed.

How the kernel addresses SGLang's caches (``P``: ``--page-size``):

- sliding window: page ``table[pos >> log2 P]`` of the SWA pool, the request's SWA page
  table (``inputs.page_tables``: its full-pool locations through the SWA mapping);
- compressed records of ratio r: slot ``page * (P / r) + (pos / r) % (P / r)`` of that
  ratio's pool, ``page`` from the request's full-pool page table (SGLang's compressed
  location is the full-pool location divided by r, so the pages line up);
- index keys of ratio r: the same slot, FP4 rows in the natural layout SGLang writes
  on gfx1250: 64 bytes at ``slot * 64`` of the payload, 4 E8M0 codes at ``slot * 4`` of
  the scales (``kernels/index_score.fp4_key``);
- compressor state of a ratio-2 source: rows ``req_pool_idx * 8 + pos % 8`` of its pair
  state pool (fp32 ``[kv 512 | score 512]``).

In check mode the draft context's writes go to a private window cache: the kernel's
target launch writes the draft layers' window KV of the accepted rows, which SGLang's
draft keeps in its own pool. Serving binds SGLang's draft pool instead
(``bind_draft_caches``): the draft context writes the accepted rows' draft KV there and
the draft launch writes its block rows there, as SGLang's commit and draft forward do.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from . import buffers
from . import weights as W
from .kernels import dims as D
from .plan import width_plan as WP
from .weights import MonoUnsupported

NL, NDR = D.LAYERS, D.DRAFT_LAYERS
T = buffers.T_MAX
ILW = buffers.ILW  # the scorer's row width: the widest index bound of a step
CTX_TAPS = (NL - 4, NL - 3, NL - 2)  # rows whose outputs feed the draft context
ENTRY_DRAFT, ENTRY_TARGET = NL + NDR, NL + NDR + 1
# lflags (``step.py``): bit 0 a selecting layer's body, 1 compressor, 2 ratio 1,
# 3 indexer, 4 draft-context tap, 5 produces the candidate blocks, 6 scores
# candidates, 7 the next layer has Engram, 9 the target entry runs that
# Engram's lookup and kv (``step.ENG_ENTRY``: every Engram layer's, here)
F_BODY, F_COMP, F_RATIO1, F_INDEX, F_TAP, F_CAND, F_REINDEX, F_ENGRAM, F_ENTRY = (
    1,
    2,
    4,
    8,
    16,
    32,
    64,
    128,
    512,
)
ENGRAM_ROW = 256  # an Engram table row's FP8 bytes (a UE8M0 scale a 32 of them follows in the scale table)
RECORD = (
    D.REC + 8
)  # a KVLayout.V4 record: 576 data bytes, then 8 scale bytes (a page keeps the scales apart)
INDEX_PAGE = 64  # keys a page of SGLang's FP4 index-K pool
ALIGN = 16  # the kernel's widest store into a cache
DRAFT_WINDOW_PAGES = 64  # pages of the private draft window cache (check mode)
# row entries that are 0 when a layer has none: the values, and the pointers
# the kernel tests (a non-zero ``ibat`` runs the scorer) or never reads there
ZERO_KEYS = frozenset(
    k for k, role in buffers.LKEYS_ROLE.items() if role == buffers.VALUE
) | frozenset("engw engws enggw engemb ibat iscale kwd kws kmd kms mkv".split())


@dataclass(frozen=True)
class LayerPlan:
    """What a target layer's row asks of the kernel, from the checkpoint's layer topology."""

    ratio: int  # 0: sliding window only
    selects: bool  # an index source: scores and selects its own keys
    compresses: bool  # a kv source: writes compressed and index records
    topk_owner: int | None  # the index source whose selection it reads
    kv_owner: int | None  # the kv source whose compressed cache it reads
    produces_candidates: bool
    scores_candidates: bool
    engram_next: bool

    @property
    def lflags(self) -> int:
        f = 0
        if self.selects:
            f |= F_BODY | F_INDEX
            if self.produces_candidates:
                f |= F_CAND
            elif self.scores_candidates:
                f |= F_REINDEX
            if self.compresses:
                f |= F_COMP | (F_RATIO1 if self.ratio == 1 else 0)
        if self.engram_next:
            f |= F_ENGRAM | F_ENTRY
        return f


def layer_plans(
    ratios, kv_sources, index_sources, candidate_source: int, engram_layers
) -> list[LayerPlan]:
    """The target layers' plans from the checkpoint's ``compress_ratios``,
    ``kv_source_layer_ids``, ``index_source_layer_ids``, ``candidate_source_layer_id`` and
    ``engram_layer_ids``. A layer reads the latest kv source and index source at or below
    it; index sources past the candidate source score its candidate blocks."""
    plans = []
    for i in range(NL):
        ratio = int(ratios[i])
        if not ratio:
            plans.append(
                LayerPlan(
                    0, False, False, None, None, False, False, i + 1 in engram_layers
                )
            )
            continue
        kv_owner = max(s for s in kv_sources if s <= i)
        topk_owner = max(s for s in index_sources if s <= i)
        selects = i in index_sources
        plans.append(
            LayerPlan(
                ratio=ratio,
                selects=selects,
                compresses=i in kv_sources,
                topk_owner=topk_owner,
                kv_owner=kv_owner,
                produces_candidates=selects and i == candidate_source,
                scores_candidates=selects and 0 <= candidate_source < i,
                engram_next=i + 1 in engram_layers,
            )
        )
    for i, p in enumerate(plans):
        if p.ratio and plans[p.topk_owner].ratio != p.ratio:
            raise MonoUnsupported(f"layer {i} reads a selection of another ratio")
        if p.compresses and not p.selects:
            raise MonoUnsupported(f"layer {i} compresses without an indexer")
    return plans


def group_agree(ok: bool, group) -> bool:
    """Whether ``ok`` holds on every rank of the CPU process group ``group`` (None: one
    rank). Collective: every rank calls it at the same point."""
    if group is None:
        return ok
    flag = torch.tensor([int(ok)], dtype=torch.int32)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN, group=group)
    return bool(flag.item())


def log2_exact(n: int, what: str) -> int:
    if n <= 0 or n & (n - 1):
        raise MonoUnsupported(f"{what} {n} is not a power of two")
    return n.bit_length() - 1


def page_bytes(records: int) -> int:
    """Bytes of a KVLayout.V4 page of ``records`` records, padded to 576 bytes."""
    return -(-records * RECORD // D.REC) * D.REC


def page_view(buf: torch.Tensor, records: int, what: str) -> tuple[int, int]:
    """``(address, page stride in bytes)`` of a KVLayout.V4 cache ``[pages, page bytes]``
    of 1-byte elements whose pages hold ``records`` records (``kernels/attention.rec_addr``).
    SGLang may hand it out as FP8 or as uint8: both are the same bytes."""
    if buf.element_size() == 1 and buf.dtype != torch.uint8:
        buf = buf.view(torch.uint8)
    if (
        buf.dtype != torch.uint8
        or buf.ndim != 2
        or buf.stride(1) != 1
        or buf.shape[1] != page_bytes(records)
        or buf.stride(0) < buf.shape[1]
    ):
        raise MonoUnsupported(
            f"{what} {tuple(buf.shape)} {buf.dtype} strides {buf.stride()} (the step reads "
            f"KVLayout.V4 pages of {records} records, {page_bytes(records)} bytes)"
        )
    ptr, stride = buf.data_ptr(), buf.stride(0)
    if ptr % ALIGN or stride % ALIGN:
        raise MonoUnsupported(
            f"{what} at {ptr:#x}, page stride {stride}: not {ALIGN}-byte aligned"
        )
    return ptr, stride


def table_view(table: torch.Tensor, what: str) -> tuple[int, int]:
    """``(address, words a request)`` of an int32 page table ``[requests, pages]``."""
    if table.dtype != torch.int32 or table.ndim != 2 or table.stride(1) != 1:
        raise MonoUnsupported(
            f"{what} {tuple(table.shape)} {table.dtype} strides {table.stride()}"
        )
    return table.data_ptr(), table.stride(0)


def rope_table(freqs_cis: torch.Tensor) -> torch.Tensor:
    """SGLang's complex64 ``freqs_cis [positions, 32]`` as the kernel's fp32 table
    ``[positions][dims.RCS]``: the 32 cos, then the 32 sin."""
    if (
        freqs_cis.dtype != torch.complex64
        or freqs_cis.ndim != 2
        or freqs_cis.shape[1] != D.RCS // 2
    ):
        raise MonoUnsupported(f"RoPE table {tuple(freqs_cis.shape)} {freqs_cis.dtype}")
    if freqs_cis.shape[0] < ILW:
        raise MonoUnsupported(
            f"RoPE table of {freqs_cis.shape[0]} positions (the step holds {ILW})"
        )
    r = torch.view_as_real(freqs_cis)
    return torch.cat([r[..., 0], r[..., 1]], dim=1).float().contiguous()


def sparam_default(rows: int, dev) -> torch.Tensor:
    """``[rows][8]`` (``sample.SPW``): invT f32, top_p f32, seed i32, greedy i32 | invTd
    f32, hasq i32, qsrc i32, seed_acc i32 -- greedy rows (argmax, no q) until a step fills
    them."""
    sp = torch.zeros(rows, 8, dtype=torch.float32, device=dev)
    sp[:, 0], sp[:, 1], sp[:, 4] = 1.0, 1.0, 1.0
    sp.view(torch.int32)[:, 3] = 1
    return sp


class StepTables:
    """The bound tables of one TP rank.

    Args:
        K: the kernel modules by name (``step``, ``tail``, ``draft_ctx``, ``markov``,
            ``sample``).
        ck: this rank's checkpoint copies (``weights.Checkpoint``).
        model: SGLang's ``DeepseekV4ForCausalLM`` (its layers' topology, RoPE tables and
            Engram tables, and its Engram hasher).
        text_config: the checkpoint's text config (layer topology).
        scratch: the runner's scratch buffers by name (``buffers.scratch_bytes``).
        recv: the TP ranks' receive buffer addresses.
        rank: this rank in the TP group.
        noise_token_id: the DSpark noise token (``dspark_noise_token_id``).
        cpu_group: the TP CPU process group, None for one rank. What differs between ranks
            is agreed over it, so every rank raises or none does.
    """

    def __init__(
        self,
        K,
        ck,
        model,
        text_config,
        scratch,
        recv,
        rank,
        noise_token_id,
        cpu_group=None,
    ) -> None:
        M, ST, CX = K["step"], K["tail"], K["draft_ctx"]
        self.M, self.ST, self.CX = M, ST, CX
        self.recv, self.rank = list(recv), rank
        dev = next(iter(scratch.values())).device
        self.dev = dev
        why = None
        try:
            self._bind_local(model, text_config)
        except MonoUnsupported as err:
            why = err
        if not group_agree(why is None, cpu_group):
            raise MonoUnsupported(
                str(why) if why else "another TP rank cannot bind the step tables"
            )
        full = [i for i in self.selecting if not self.plans[i].scores_candidates]
        # the anchored-selection slots of the layers that select over every key: layer // 6, distinct
        if (
            sorted(i // 6 for i in full) != list(range(len(full)))
            or len(full) > M.TK.MF_SLOTS
        ):
            raise MonoUnsupported(f"selecting layers {full}")

        def z32(n, fill=0):
            return torch.full((n,), fill, dtype=torch.int32, device=dev)

        self.dummy = torch.zeros(1 << 20, dtype=torch.uint8, device=dev)
        # STEP buffers, filled a step (``inputs``), sized for the widest step
        self.step = {
            "kmeta": z32(T * 4),
            "knsel": z32(T),
            "ksel": z32(T * 512),
            "rpos": torch.zeros(T, dtype=torch.int64, device=dev),
            "kmeta_d": z32(T * 4),
            "rpos_d": torch.zeros(T, dtype=torch.int64, device=dev),
            "ksel_d": z32(NDR * T * 512),
            "knsel_d": z32(T),
            "dids": z32(buffers.TD_MAX),
            "ctx_rcos": torch.zeros(T * 32, dtype=torch.float32, device=dev),
            "ctx_rsin": torch.zeros(T * 32, dtype=torch.float32, device=dev),
            "ctx_geom": z32(
                2 * NDR
            ),  # the draft caches' page bytes, then their page tables' words a request
            "tids": z32(T),
            "sparam": sparam_default(K["sample"].SP_ROWS, dev),
            "ibat": z32(T, -1),
            "ibound1": z32(T),
            "ibound2": z32(T),
            "cplan1": z32(T * 4, -1),
            "cplan2": z32(T * 4, -1),
            "wplan1": z32(T * 4, -1),
            "wplan2": z32(T * 4, -1),
            # names the kernel's tables hold for the product's ring pool: not read over SGLang's caches
            "kvw": z32(T, -1),
            "kvw_d": z32(T, -1),
            "dgeom": z32(64),
            # Engram's lookback snapshot [row][n-gram]: the entry hashes it (``inputs.engram_snapshot``)
            "snap": torch.zeros(T * M.ES.NGR, dtype=torch.int64, device=dev),
        }
        look = self._look_words.clone()
        look[:, M.ES.LW_SNAP] = self.step["snap"].data_ptr()
        scratch["englook"].view(torch.int64)[: look.numel()].copy_(look.view(-1))
        for i in self.owners:  # each kv source's state blocks (a request each; a ratio-1 source has no ring)
            self.step[f"slots{i}"] = z32(D.MAX_REQ)
        # STATE: the draft distribution of the last kernel step, read by the next verification
        self.state = {
            "qlog": torch.zeros(
                D.MAX_REQ * D.DSPARK_W * K["markov"].VR, dtype=torch.float32, device=dev
            ),
            "qids": z32(D.MAX_REQ * D.DSPARK_W, -1),
        }
        # the selecting layers' scorer outputs and selections
        self.isel = {i: z32((T + 1) * 512, -1) for i in self.selecting}
        self.irow = {
            i: z32((T + 1) * 512) for i in self.selecting
        }  # a selected key's slot
        self.ilog = torch.zeros((T + 1) * ILW, dtype=torch.float32, device=dev)
        self.ibmax = torch.zeros((T + 1) * (ILW // 8), dtype=torch.float32, device=dev)
        self.icand = z32((T + 1) * 2048)
        # the private draft window caches (check mode) and their page table: page j -> j % DRAFT_WINDOW_PAGES
        self.draft_window = [
            torch.zeros(
                DRAFT_WINDOW_PAGES,
                page_bytes(1 << D.WBLK_SH),
                dtype=torch.uint8,
                device=dev,
            )
            for _ in range(NDR)
        ]
        pages = -(-ILW // (1 << D.WBLK_SH))
        self.draft_table = (
            torch.arange(pages, dtype=torch.int32, device=dev) % DRAFT_WINDOW_PAGES
        ).view(1, -1)

        # ---- weights
        target = [f"layers.{i}" for i in range(NL)]
        draft = [f"mtp.{j}" for j in range(NDR)]
        self.idx_w = {i: W.indexer(ck, target[i]) for i in self.selecting}
        self.comp_w = {
            i: W.compressor(ck, target[i], self.plans[i].ratio) for i in self.owners
        }
        self.engram = {k: W.engram(ck, target[k]) for k in self.engram_layers}
        rows = [
            W.layer_row(
                ck,
                target[i],
                D.EXPERTS,
                target[i + 1] if i + 1 < NL else None,
                "norm.weight",
            )
            for i in range(NL)
        ] + [
            W.layer_row(
                ck,
                draft[j],
                D.DRAFT_EXPERTS,
                draft[j + 1] if j + 1 < NDR else None,
                f"mtp.{NDR - 1}.norm.weight",
            )
            for j in range(NDR)
        ]
        dentry = W.attention_front(
            ck, draft[0], None
        )  # the draft entry: draft layer 0's attention front
        tentry = W.attention_front(ck, target[0], None)  # the target entry: layer 0's
        experts = [W.routed_experts(ck, p) for p in target + draft]
        shared = [W.shared_plane(ck, p) for p in target + draft]
        tail = W.tail(ck, NDR)
        tail["noise"] = W.noise_row(tail["emb"], int(noise_token_id))
        self.keep = [
            rows,
            dentry,
            tentry,
            experts,
            shared,
            tail,
            self.idx_w,
            self.comp_w,
            self.engram,
        ]

        # ---- fp: FPTRS, ATAB
        src = dict(scratch)
        src.setdefault(
            "tpep", torch.zeros(16, dtype=torch.uint8, device=dev)
        )  # the step epoch word
        src.update(rows[0])
        src.update(shplane=shared[0], emb=tail["emb"], noise=tail["noise"])
        src.update({k: v for k, v in self.step.items() if not k.startswith("ctx_")})
        # the layer-to-layer state: a layer's FFN front reads the gates the previous attention front wrote
        src.update(
            pre=scratch["anpre"],
            post=scratch["anpost"],
            comb=scratch["ancomb"],
            R=scratch["aRout"],
        )
        # (ATAB names of the product's ring pool and bf16 RoPE tables: not read over SGLang's caches)
        src.update(kv=self.dummy, rcos=self.dummy, rsin=self.dummy)
        self.ctx_src = {
            **{
                k: scratch[k]
                for k in ("aux8", "auxs", "hpre", "hpref", "h8", "hs", "kvp")
            },
            **{k: tail[k] for k in ("mpw", "mps", "mnw")},
            **{
                f"{p}{j}": tail[f"{p}{j}"]
                for p in ("wkv", "wks", "knw")
                for j in range(NDR)
            },
            "rcos": self.step["ctx_rcos"],
            "rsin": self.step["ctx_rsin"],
            "roff": self.step["ctx_geom"],
            "rpos": self.step["rpos"],
            "kmeta": self.step["kmeta"],
            "kvw": self.step["kvw"],
            "ring": self.dummy,
        }
        self.ctxtab = torch.zeros(len(CX.CTPTRS), dtype=torch.int64, device=dev)
        src["ctxtab"] = self.ctxtab
        tsrc = dict(scratch)
        tsrc.update(
            hw=tail["hw"],
            mw1=tail["mw1"],
            mw2=tail["mw2"],
            dids=self.step["dids"],
            sparam=self.step["sparam"],
            **self.state,
        )
        miss = [k for k in M.FPTRS if k not in src] + [
            k for k in ST.TPTRS if k not in tsrc
        ]
        miss += [k for k in M.ATAB if k not in src and not k.startswith("recv")]
        miss += [
            k for k in CX.CTPTRS if k not in self.ctx_src and k[:2] not in ("wd", "ws")
        ]
        if miss:
            raise MonoUnsupported(f"step tables: no buffer for {miss[:6]}")
        self.src, self.tsrc = src, tsrc
        self._weights = (rows, experts, shared, dentry, tentry)
        # the caches: the kernel's own placeholders until ``bind_caches``
        self.caches = None
        self._rows()
        self.fptab = torch.zeros(
            len(M.FPTRS) + len(M.ATAB) + len(self.rows) * len(M.LKEYS),
            dtype=torch.int64,
            device=dev,
        )
        self.tp = torch.tensor(
            [tsrc[k].data_ptr() for k in ST.TPTRS], dtype=torch.int64, device=dev
        )
        self._tables_key = None  # the page tables last bound (``bind_step``)
        self._fill()

    # ------------------------------------------------------------ this rank's checks
    def _bind_local(self, model, text_config) -> None:
        """The topology, SGLang's RoPE tables and Engram tables (bound once: their tensors
        stay put). No collective: a rank may fail here alone."""
        layers = list(model.model.layers)
        if len(layers) != NL:
            raise MonoUnsupported(f"{len(layers)} target layers")
        self.layers = layers
        engram_layers = self.engram_layers = [
            int(k) for k in text_config.engram_layer_ids
        ]
        self.plans = layer_plans(
            text_config.compress_ratios,
            text_config.kv_source_layer_ids,
            text_config.index_source_layer_ids,
            text_config.candidate_source_layer_id,
            engram_layers,
        )
        for i, plan in enumerate(self.plans):
            a = layers[i].self_attn
            if (
                int(a.compress_ratio) != plan.ratio
                or (getattr(a, "indexer", None) is not None) != plan.selects
                or (getattr(a, "compressor", None) is not None) != plan.compresses
                or (getattr(layers[i], "engram", None) is not None)
                != (i in engram_layers)
            ):
                raise MonoUnsupported(f"layer {i} is not the checkpoint's topology")
        self.selecting = [i for i, p in enumerate(self.plans) if p.selects]
        self.owners = [i for i, p in enumerate(self.plans) if p.compresses]
        self.state_layers = [i for i in self.owners if self.plans[i].ratio == 2]
        # one fp32 table a distinct SGLang table (the window-only layers share one, the compressed ones another)
        tables: dict[int, torch.Tensor] = {}
        self.ropes = []
        for b in layers:
            f = b.self_attn.freqs_cis
            if f.data_ptr() not in tables:
                tables[f.data_ptr()] = rope_table(f)
            self.ropes.append(tables[f.data_ptr()])
        # the draft layers attend over the window only: the window-only layers' table
        window_only = next(i for i, p in enumerate(self.plans) if not p.ratio)
        self.draft_rope = self.ropes[window_only]
        self.ropes += [self.draft_rope] * NDR
        self._look_words = self._bind_engram(model.model)

    def _bind_engram(self, target) -> torch.Tensor:
        """The target entry's Engram lookup inputs, ``engram.LW`` int64 words a slot (an
        Engram layer): the layer's hash constants (multipliers, column sizes and offsets,
        pad id) and this rank's shard of its table (its FP8 rows, their scales, its first
        row), read in place from SGLang's ``EngramEmbedding``. The entry hashes the step's
        lookback snapshot and reads the rows itself; ``self.lookup`` is what the snapshot
        is made from (``inputs.engram_snapshot``)."""
        ES, lids = self.M.ES, self.engram_layers
        hs = getattr(target, "engram_hasher", None)
        if (
            hs is None
            or [k - 1 for k in lids] != list(self.M.ENG_ROWS)
            or len(lids) != ES.NSLOT
        ):
            raise MonoUnsupported(
                f"Engram layers {lids} (the step's entry serves the layers after rows {self.M.ENG_ROWS})"
            )
        if (
            tuple(hs.multipliers.shape[1:]) != (ES.NGR,)
            or tuple(hs.primes.shape[1:]) != (ES.NGR - 1, ES.NHC)
            or tuple(hs.offsets.shape[1:]) != (ES.NCOL,)
            or hs.max_ngram_size != ES.NGR
        ):
            raise MonoUnsupported(
                f"Engram hashing: {tuple(hs.primes.shape[1:])} columns of {tuple(hs.multipliers.shape[1:])}-grams"
            )
        image = getattr(hs, "image_token_id", None)
        self.lookup = {
            "token_map": hs.token_map.to(torch.int32).contiguous(),
            "pad_id": int(hs.pad_id),
            "depth": ES.NGR - 1,
            # an image token blocks its n-grams; a text-only model has none (a value no token takes)
            "dead_token": int(image) if image is not None else -3,
        }
        self.engram_tables = {}
        words = torch.zeros(ES.NSLOT, ES.LW, dtype=torch.int64)
        for slot, k in enumerate(lids):
            op = self.layers[k].engram
            tab, i = op.embed, op.layer_hash_index
            rows, scales = tab.weight.data, tab.scale.data
            if getattr(tab, "host_table", None) is not None or getattr(
                tab, "mxfp4", False
            ):
                raise MonoUnsupported(
                    f"layer {k} Engram table: host memory or MXFP4 rows (the step's entry reads this rank's FP8 "
                    "shard on its device)"
                )
            if (
                rows.element_size() != 1
                or scales.element_size() != 1
                or tuple(rows.shape) != (tab.rows, ENGRAM_ROW)
                or tuple(scales.shape) != (tab.rows, ENGRAM_ROW // 32)
                or not (rows.is_contiguous() and scales.is_contiguous())
            ):
                raise MonoUnsupported(
                    f"layer {k} Engram table {tuple(rows.shape)} {rows.dtype}, scales {tuple(scales.shape)}"
                )
            # this rank's shard: the rows of its hash columns rank * HPR .. + HPR (SGLang's shard_range)
            first = int(hs.offsets[i][self.rank * ES.HPR])
            if (
                int(tab.row_start) != first
                or getattr(tab, "_cols_per_rank", None) != ES.HPR
            ):
                raise MonoUnsupported(
                    f"layer {k} Engram shard: rows from {int(tab.row_start)}, "
                    f"{getattr(tab, '_cols_per_rank', None)} columns a rank (the step reads hash columns "
                    f"{self.rank * ES.HPR} .. +{ES.HPR}, rows from {first})"
                )
            self.engram_tables[k] = (rows, scales)
            words[slot, ES.LW_MULT : ES.LW_MULT + ES.NGR] = (
                hs.multipliers[i].cpu().to(torch.int64)
            )
            words[slot, ES.LW_SIZE : ES.LW_SIZE + ES.NCOL] = (
                hs.primes[i].reshape(-1).cpu().to(torch.int64)
            )
            words[slot, ES.LW_OFF : ES.LW_OFF + ES.NCOL] = (
                hs.offsets[i].cpu().to(torch.int64)
            )
            words[slot, ES.LW_PAD] = int(hs.pad_id)
            words[slot, ES.LW_ROW0] = int(tab.row_start)
            words[slot, ES.LW_WP] = rows.data_ptr()
            words[slot, ES.LW_SP] = scales.data_ptr()
        return words

    # ------------------------------------------------------------ SGLang's caches
    def bind_caches(self, pool) -> bool:
        """SGLang's caches (a ``DeepSeekV4TokenToKVPool``): each target layer's sliding
        window, each kv source's compressed, index and (ratio 2) state caches. Returns
        whether an address changed (the tables were refilled)."""
        P = 1 << D.WBLK_SH
        if getattr(pool, "request_window", None) is not None:
            raise MonoUnsupported("the SWA cache is a request window, not paged")
        if pool.get_swa_key_page_size() != P:
            raise MonoUnsupported(
                f"SWA pages of {pool.get_swa_key_page_size()} tokens (the step is built for {P})"
            )
        caches = {"win": [], "main": {}, "index": {}, "state": {}}
        for i in range(NL):
            caches["win"].append(
                page_view(
                    pool.get_swa_raw_buffer(i), P, f"layer {i} sliding-window cache"
                )
            )
        for i in self.owners:
            r = self.plans[i].ratio
            n = pool.get_extra_key_page_size(i)
            if n != P // r:
                raise MonoUnsupported(
                    f"layer {i} compressed pages of {n} records (the step reads {P // r})"
                )
            caches["main"][i] = (
                *page_view(
                    pool.get_extra_key_buffer(i), n, f"layer {i} compressed cache"
                ),
                log2_exact(n, f"layer {i} compressed records a page"),
            )
            if (
                not pool.low_ratio_index_k_is_split(i)
                or pool.low_ratio_index_k_page8(i)
                or pool.get_index_k_page_size(r) != INDEX_PAGE
            ):
                raise MonoUnsupported(
                    f"layer {i} index keys: the step reads SGLang's FP4 index-K pool of {INDEX_PAGE}-key "
                    "pages in the gfx1250 natural layout (not the page-8 layout)"
                )
            payload = pool.get_index_k_fp4_payload_buffer(i)
            scale = pool.get_index_k_fp4_scale_buffer(i)
            if (
                tuple(payload.shape[1:]) != (1, 4, INDEX_PAGE, 16)
                or tuple(scale.shape[1:]) != (1, 4, INDEX_PAGE)
                or not (payload.is_contiguous() and scale.is_contiguous())
            ):
                raise MonoUnsupported(
                    f"layer {i} index keys {tuple(payload.shape)} / {tuple(scale.shape)}"
                )
            caches["index"][i] = (payload.data_ptr(), scale.data_ptr(), n)
            if r == 2:
                states = pool.get_attention_compress_states(i)
                kv = states.kv_score_buffer.kv_score
                if (
                    states.ring_size != D.RING
                    or kv.dtype != torch.float32
                    or kv.ndim != 2
                    or kv.shape[1] != 2 * D.KV_DIM
                    or not kv.is_contiguous()
                ):
                    raise MonoUnsupported(
                        f"layer {i} compressor state {tuple(kv.shape)} {kv.dtype}, ring {states.ring_size} "
                        f"(the step reads rings of {D.RING} rows of [kv | score] fp32)"
                    )
                caches["state"][i] = (kv.data_ptr(), D.RING * 2 * D.KV_DIM * 4)
        if caches == self.caches:
            return False
        self.caches = caches
        self._rows()
        self._tables_key = None
        self._fill()
        return True

    def bind_draft_caches(self, pool, table: torch.Tensor) -> bool:
        """Serving: the draft context and the draft launch write and read SGLang's DSpark
        draft pool (its 3 layers' sliding-window caches, ``KVLayout.V4`` pages) through
        ``table`` (``inputs.StepPages.draft``), not the private check-mode caches, so
        SGLang's own draft reads what the kernel wrote and the other way round. Returns
        whether an address changed (the tables were refilled)."""
        P = 1 << D.WBLK_SH
        if getattr(pool, "request_window", None) is not None:
            raise MonoUnsupported(
                "the draft's SWA cache is a request window, not paged"
            )
        if getattr(pool, "swa_req_ring_size", None) is not None:
            raise MonoUnsupported(
                "the draft's SWA cache is a per-request ring, not paged"
            )
        if pool.get_swa_key_page_size() != P:
            raise MonoUnsupported(
                f"draft SWA pages of {pool.get_swa_key_page_size()} tokens (the step is built for {P})"
            )
        windows = []
        for j in range(NDR):
            buf = pool.get_swa_raw_buffer(j)
            if buf.element_size() == 1 and buf.dtype != torch.uint8:
                buf = buf.view(torch.uint8)
            page_view(buf, P, f"draft layer {j} sliding-window cache")
            windows.append(buf)
        table_view(table, "draft window page table")
        same = [w.data_ptr() for w in windows] == [
            w.data_ptr() for w in self.draft_window
        ] and table.data_ptr() == self.draft_table.data_ptr()
        if same:
            return False
        self.draft_window, self.draft_table = windows, table
        if self.caches is not None:
            self._rows()
            self._tables_key = None
            self._fill()
        return True

    def _row(self, w, experts, shared, Ly) -> list[int]:
        """One LKEYS row (pointers and values): the layer's weights, planes, RoPE table,
        caches, and its selection, scorer and compressor entries. The page tables are
        bound a step (``bind_step``)."""
        p = {k: v.data_ptr() for k, v in w.items()}
        p.update({k: v.data_ptr() for k, v in experts.items()})
        entry = Ly >= NL + NDR
        block = {ENTRY_DRAFT: NL, ENTRY_TARGET: 0}.get(
            Ly, Ly
        )  # the layer whose caches the row addresses
        rope = self.ropes[block].data_ptr()
        p.update(
            shplane=shared.data_ptr(), rcos=rope, rsin=rope + D.RCS // 2 * 4, lflags=0
        )
        if (
            block >= NL
        ):  # a draft layer: window keys only, in the private draft window cache
            j = block - NL
            p.update(
                wkv=self.draft_window[j].data_ptr(),
                wstr=self.draft_window[j].stride(0),
                ksel=self.step["ksel_d"].data_ptr() + j * T * 512 * 4,
                knsel=self.step["knsel_d"].data_ptr(),
            )
            return self._row_values(p, Ly)
        if self.caches is not None:
            p.update(
                wkv=self.caches["win"][block][0], wstr=self.caches["win"][block][1]
            )
        p.update(ksel=self.step["ksel"].data_ptr(), knsel=self.step["knsel"].data_ptr())
        if entry:
            return self._row_values(p, Ly)
        plan = self.plans[Ly]
        p["lflags"] = plan.lflags | (F_TAP if Ly in CTX_TAPS else 0)
        if plan.engram_next:
            p.update({k: v.data_ptr() for k, v in self.engram[Ly + 1].items()})
        if plan.ratio:
            p.update(
                ksel=self.irow[plan.topk_owner].data_ptr(),
                knsel=self.step[f"ibound{plan.ratio}"].data_ptr(),
            )
            if self.caches is not None:
                mptr, mstride, msh = self.caches["main"][plan.kv_owner]
                p.update(mkv=mptr, mstr=mstride, msh=msh)
        if plan.selects:
            p.update({k: v.data_ptr() for k, v in self.idx_w[Ly].items()})
            p.update(
                ibat=self.step["ibat"].data_ptr(),
                ibound=self.step[f"ibound{plan.ratio}"].data_ptr(),
                ilog=self.ilog.data_ptr(),
                ilw=ILW,
                isel=self.isel[Ly].data_ptr(),
                irow=self.irow[Ly].data_ptr(),
                ibmax=self.ibmax.data_ptr(),
                icand=self.icand.data_ptr(),
            )
            if self.caches is not None:
                # a selected key's slot (the index slot): page * rpp + id % rpp, rpp = P / ratio keys a full page
                payload, scale, rpp = self.caches["index"][plan.kv_owner]
                p.update(iplane=payload, iscale=scale, irpp=rpp, cprow=rpp, imain=0)
            if plan.compresses:
                p.update({k: v.data_ptr() for k, v in self.comp_w[Ly].items()})
                p.update(
                    cplan=self.step[f"cplan{plan.ratio}"].data_ptr(),
                    wplan=self.step[f"wplan{plan.ratio}"].data_ptr(),
                    ccap=T,
                    wcap=T,
                    cmain=0,
                )
                if self.caches is not None:
                    payload, _, rpp = self.caches["index"][Ly]
                    p.update(crpp=rpp, cplane=payload)
                state = None if self.caches is None else self.caches["state"].get(Ly)
                p["slots"] = self.step[f"slots{Ly}"].data_ptr()
                if (
                    state is not None
                ):  # ratio 2: the request's ring of raw [kv | score] rows
                    p.update(
                        ckv=state[0], cscore=state[0] + D.KV_DIM * 4, cstate=state[1]
                    )
        return self._row_values(p, Ly)

    def _row_values(self, p: dict, Ly: int) -> list[int]:
        """The row in LKEYS order: an unset value or switch (``ZERO_KEYS``) is 0, any other
        unset pointer the zero buffer. The row's lflags also carry the width plan's switch
        bits of table row ``Ly`` (a build compiles both forms of a switched stage; the row's
        bit picks one)."""
        p["lflags"] = p.get("lflags", 0) | WP.lflags_switches(Ly, NL, NDR)
        return [
            int(p[k]) if k in p else (0 if k in ZERO_KEYS else self.dummy.data_ptr())
            for k in self.M.LKEYS
        ]

    def _rows(self) -> None:
        rows, experts, shared, dentry, tentry = self._weights
        self.rows = [
            self._row(rows[Ly], experts[Ly], shared[Ly], Ly) for Ly in range(NL + NDR)
        ]
        self.rows.append(
            self._row({**rows[NL], **dentry}, experts[NL], shared[NL], ENTRY_DRAFT)
        )
        self.rows.append(
            self._row({**rows[0], **tentry}, experts[0], shared[0], ENTRY_TARGET)
        )

    # ------------------------------------------------------------ a step's page tables
    def bind_step(self, window_table: torch.Tensor, full_table: torch.Tensor) -> bool:
        """This step's page tables (int32 ``[requests, pages]``): the SWA pool's
        (``window_table``, every target layer's) and the full pool's (``full_table``, every
        kv source's compressed and index caches). Refills the device tables when an address
        or stride changed; returns whether it did."""
        if self.caches is None:
            raise MonoUnsupported("a step before SGLang's caches were bound")
        win = table_view(window_table, "window page table")
        full = table_view(full_table, "full page table")
        dwin = table_view(self.draft_table, "draft window page table")
        key = (win, full, dwin)
        if key == self._tables_key:
            return False
        self._tables_key = key
        L = self.M.LKEYS
        ix = {k: L.index(k) for k in ("wbt", "wbts", "btab", "bstride")}
        for Ly, row in enumerate(self.rows):
            block = {ENTRY_DRAFT: NL, ENTRY_TARGET: 0}.get(Ly, Ly)
            row[ix["wbt"]], row[ix["wbts"]] = dwin if block >= NL else win
        for Ly in self.selecting:
            self.rows[Ly][ix["btab"]], self.rows[Ly][ix["bstride"]] = full
        # (a compressing layer's own compressor reads btab of its row: every kv source selects)
        geom = [self.draft_window[j].stride(0) for j in range(NDR)] + [dwin[1]] * NDR
        self.step["ctx_geom"].copy_(torch.tensor(geom, dtype=torch.int32))
        self._fill()
        return True

    def address_map(self) -> list[tuple[int, int, str]]:
        """``(first byte, past the last byte, name)`` of every buffer the tables point at,
        sorted: where a device memory fault's address falls names the buffer the kernel ran
        off (check mode writes it to a file)."""
        out: list[tuple[int, int, str]] = []

        def add(name: str, t) -> None:
            if isinstance(t, torch.Tensor):
                if t.numel():
                    lo = t.data_ptr()
                    end = t.untyped_storage().data_ptr() + t.untyped_storage().nbytes()
                    hi = lo + t.numel() * t.element_size() if t.is_contiguous() else end
                    out.append((lo, hi, f"{name} {tuple(t.shape)} {t.dtype}"))
            elif isinstance(t, dict):
                for k, v in t.items():
                    add(f"{name}.{k}", v)
            elif isinstance(t, (list, tuple)):
                for i, v in enumerate(t):
                    add(f"{name}[{i}]", v)

        add("fp", self.src)
        add("tp", self.tsrc)
        add("ctx", self.ctx_src)
        add("state", self.state)
        add("weights", self.keep)
        add("sel", [self.isel, self.irow, self.ilog, self.ibmax, self.icand])
        add("engram", [self.engram_tables, self.lookup["token_map"]])
        add("tables", [self.fptab, self.tp, self.ctxtab])
        add("draft_window", self.draft_window)
        add("rope", self.ropes)
        for o, addr in enumerate(self.recv):
            out.append((addr, addr, f"recv{o} (base)"))
        return sorted(set(out))

    def _fill(self) -> None:
        M, CX = self.M, self.CX
        rv = {f"recv{o}": a for o, a in enumerate(self.recv)}
        head = [self.src[k].data_ptr() for k in M.FPTRS]
        head += [rv[k] if k in rv else self.src[k].data_ptr() for k in M.ATAB]
        self.fptab.copy_(
            torch.tensor(
                head + [v for row in self.rows for v in row], dtype=torch.int64
            )
        )
        ctx = []
        for k in CX.CTPTRS:
            if (
                k[:2] == "wd"
            ):  # the draft layers' sliding-window caches (private in check mode)
                ctx.append(self.draft_window[int(k[2:])].data_ptr())
            elif k[:2] == "ws":  # their page tables
                ctx.append(self.draft_table.data_ptr())
            else:
                ctx.append(self.ctx_src[k].data_ptr())
        self.ctxtab.copy_(torch.tensor(ctx, dtype=torch.int64))
