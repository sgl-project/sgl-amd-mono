# SPDX-License-Identifier: Apache-2.0
"""The references of gfx942_stock on tensors captured from a server (the files listed
below): what SGLang's op computes here from a captured input, with
the weights read from the checkpoint a rank at a time, must be the captured output,
byte for byte. That holds the references themselves, and the way the checkpoint is
cut into ranks, to the server before any launch is judged on real tensors.

    python3 test/kernels/minimax_m31/gfx942_real.py verify --dir DIR [--layers 0,3,31,59]
        [--widths 8,16,24,32] [--steps N,...] [--parts front,attn,ffn] [--log FILE]
    python3 test/kernels/minimax_m31/gfx942_real.py digests --dir DIR [--layers ...]
    python3 test/kernels/minimax_m31/gfx942_real.py selfdump --dir DIR [--layer 5] [--widths 8,16]

``verify``, one card. A layer of a step at a time, every rank's file:

  front   value (+ residual) -> the add and input norm -> the fused projection -> the q /
          k norms, RoPE and the cache write: ``front.res_new``, ``front.q``,
          ``front.idx_q`` and the three caches' rows of the step (and ``front.xn``,
          ``front.fused`` where captured)
  attn    (a layer with its ``_prefix`` files) the block selection and the sparse
          attention over the requests' captured context: ``attn.out`` (and
          ``attn.topk_idx`` where captured)
  ffn     ``attn.out`` -> o_proj -> the ranks' sum (bf16 of the f32 sum in rank order: what
          AITER's all-reduce gives, gfx942_four) -> the add and norm -> the router and
          gate -> the rank's routed experts and shared expert (or the dense MLP) -> the
          ranks' sum: ``ffn.oproj``, ``ffn.res_out``, ``ffn.partial``, ``ffn.out`` (and
          ``ffn.attn_sum``, ``ffn.xn``, ``ffn.logits``, ``ffn.ids``, ``ffn.weights``,
          ``ffn.routed``, ``ffn.shared`` where captured)

  draft   (``draft_s<step>_w<rows>_r<rank>.pt``, a DSpark draft step) every draft
          layer's window attention: the captured ``q.<l>``, the block's ``k_new.<l>``
          and ``v_new.<l>`` and the requests' captured window rows ``k_window.<l>.<b>``,
          ``v_window.<l>.<b>`` -> ``attn_out.<l>``; and the cos / sin rows of the
          step's positions (``rope_rows``, ``rope_rows_bf16``)
  kvwrite (``kvwrite_s<step>_w<rows>_r<rank>.pt``, the draft's KV write after a verify
          step) ``x`` -> hidden_norm -> every draft layer's qkv projection, K norm and
          RoPE -> the rows below each request's commit length: ``k_after.<l>``,
          ``v_after.<l>`` from ``k_before.<l>``, ``v_before.<l>``

A stage is fed the captured tensor before it where there is one, so that one difference
is one failed record. A tensor the spec marks as required and the capture lacks is a
failed record; an optional one is a note.

``digests``: the sha256 of every weight tensor this file's loaders give for the layers,
a rank at a time, against ``weights_r<rank>.json`` by value (the names may differ).

``selfdump``: the same files written from the references themselves (a checkpoint
layer's weights, random inputs; no ``_prefix`` files): ``verify`` on them must pass,
which tests this file and shows the format.

``judge --segment sparse|attn_core --candidate <ref | file.py:callable>``: a candidate
of check_gfx942 (``fn(case)``) on the captured attention steps (the layers with
``_prefix`` files): the captured ``front.q`` and ``front.idx_q``, the requests' captured
context in the three caches, SGLang's selection of the step. Its blocks
(``attn_core``) are held to the captured ``attn.topk_idx`` by bytes; its output to the
captured ``attn.out``: by bytes (the default: a stage that is SGLang's bits follows
its split of each width), or with ``--criterion exact`` its error against the f64
attention is at most the server's (a stage with another structure of its sums).
``judge --segment window``: a candidate of the ``window`` segment on the captured draft
steps, a draft layer at a time: its output against the captured ``attn_out.<l>`` the
same two ways (``exact``: a request at a time, as the segment judges), and the block's
K and V rows it stores into the caches by bytes.
"""

import argparse
import glob
import hashlib
import json
import os
import re
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gfx942_judge as J  # noqa: E402
import gfx942_stock as S  # noqa: E402

TP = 4
DENSE_LAYERS = 3  # layers 0-2 hold a dense MLP, the rest a MoE
LAYER_FILE = re.compile(r"verify_s(\d+)_w(\d+)_L(\d+)_r(\d)(_prefix|_topk)?\.pt$")
# the first all-reduce's result: the name of the spec, and the one the server's hook gave it before
ATTN_SUM = ("ffn.attn_sum", "ffn.oproj_sum")
DRAFT_FILE = re.compile(r"(draft|kvwrite)_s(\d+)_w(\d+)_r(\d)\.pt$")
STEP_FILE = re.compile(r"verify_s(\d+)_w(\d+)_r(\d)_step\.pt$")


def load(path):
    d = torch.load(path, map_location="cpu", weights_only=True)
    return d.get("meta", {}), d["t"]


def rank_sum(parts) -> torch.Tensor:
    acc = parts[0].float()
    for p in parts[1:]:
        acc = acc + p.float()
    return acc.bfloat16()


class Weights:
    """One layer's weights as SGLang holds them, the ranks' slices read when asked for."""

    def __init__(self, layer: int, dev):
        self.layer, self.dev, self.moe, self._kept = (
            layer,
            dev,
            layer >= DENSE_LAYERS,
            {},
        )

    def _get(self, name, make):
        if name not in self._kept:
            self._kept[name] = make()
        return self._kept[name]

    def norm(self, which):
        return self._get(
            which, lambda: S.gemma_norm(S.real_norm_weight(which, self.layer, self.dev))
        )

    def linear(self, name, rank):
        return self._get(
            (name, rank), lambda: S.real_fp8_linear(name, self.layer, rank, self.dev)
        )

    def qk_norms(self):
        return self._get("qk", lambda: S.real_qk_norms(self.layer, self.dev))

    def router(self):
        return self._get("router", lambda: S.real_router(self.layer, self.dev))

    def experts(self, rank):
        def make():
            raw = S.real_experts_raw(self.layer, rank, self.dev)
            return SimpleNamespace(raw=raw, method=S.build_experts(raw))

        return self._get(("experts", rank), make)

    def drop(self, name) -> None:
        self._kept.pop(name, None)


class Verify:
    def __init__(self, led, dev):
        self.led, self.dev, self._rope, self._rope_module = led, dev, None, None

    def rope(self, max_position: int):
        if self._rope is None or self._rope.shape[0] <= max_position:
            self._rope_module, self._rope = S.rope_table(max_position + 64, self.dev)
        return self._rope

    def rope_rows(self, key, t) -> None:
        """The cos / sin rows of a draft capture's positions: SGLang's table as this
        check builds it, in f32 and as the bf16 the producers read."""
        if not isinstance(t.get("positions"), torch.Tensor):
            return
        positions = t["positions"].to(self.dev)
        table = self.rope(int(positions.max()))
        if isinstance(t.get("rope_rows"), torch.Tensor):
            self.required(
                key,
                t,
                "rope_rows",
                self._rope_module.cos_sin_cache[positions].to(torch.float32),
            )
        if isinstance(t.get("rope_rows_bf16"), torch.Tensor):
            self.required(key, t, "rope_rows_bf16", table[positions])

    def draft(self, key, t) -> None:
        """Every draft layer's window attention of a captured draft step."""
        dev = self.dev
        if not self.has(key, t, ["seq_lens", "req_pool_indices"]):
            return
        self.rope_rows(key, t)
        table, loc = self.draft_table(t)
        seq_lens, req_rows = t["seq_lens"].to(dev), t["req_pool_indices"].to(dev)
        for layer in range(S.DRAFT_LAYERS):
            made = self.draft_layer(key, t, layer, table, loc)
            if made is None:
                continue
            q, k_new, v_new, pools = made
            S.store_block_kv(k_new, v_new, pools["k"], pools["v"], loc)
            out = S.window_attn(
                q, k_new, v_new, pools["k"], pools["v"], table, seq_lens, req_rows
            )
            self.required(key, t, f"attn_out.{layer}", out)

    def draft_table(self, t):
        """A captured draft step's position-to-slot table over its requests' windows
        (slot 0 the padding slot, then the windows, then the block's rows) and the
        block's rows' slots."""
        dev = self.dev
        seq, rpi = t["seq_lens"].tolist(), t["req_pool_indices"].tolist()
        rows = len(seq) * S.DRAFT_ROWS
        table = torch.zeros(
            (max(rpi) + 1, max(seq) + S.DRAFT_ROWS), dtype=torch.int32, device=dev
        )
        at = 1
        for b, n in enumerate(min(p, S.WINDOW) for p in seq):
            table[rpi[b], seq[b] - n : seq[b]] = torch.arange(
                at, at + n, dtype=torch.int32, device=dev
            )
            at += n
        return table, torch.arange(at, at + rows, dtype=torch.int64, device=dev)

    def draft_layer(self, key, t, layer, table, loc):
        """A draft layer's captured q, block K and V rows and the caches holding its
        requests' window rows: (q, k_new, v_new, {"k", "v"}), or None (an error
        record) where the capture lacks them."""
        dev = self.dev
        seq, rpi = t["seq_lens"].tolist(), t["req_pool_indices"].tolist()
        names = [f"q.{layer}", f"k_new.{layer}", f"v_new.{layer}"] + [
            f"{kv}_window.{layer}.{b}" for b in range(len(seq)) for kv in "kv"
        ]
        if not self.has(f"{key}|L{layer}", t, names):
            return None
        slots = int(loc[-1]) + 1
        pools = {
            kv: torch.full(
                (slots, 1, S.HEAD_DIM), float("nan"), dtype=torch.bfloat16, device=dev
            )
            for kv in "kv"
        }
        for b, p in enumerate(seq):
            n = min(p, S.WINDOW)
            start = int(table[rpi[b], p - n]) if n else 0
            for kv in "kv":
                win = t[f"{kv}_window.{layer}.{b}"]
                if win.shape[0] != n:
                    self.led.error(
                        f"{key}|L{layer}|attn_out.{layer}",
                        f"{kv}_window.{layer}.{b} holds {win.shape[0]} rows, the request's window is {n}",
                    )
                    return None
                pools[kv][start : start + n, 0] = win.to(dev)
        q, k_new, v_new = (t[n].to(dev).contiguous() for n in names[:3])
        return q, k_new, v_new, pools

    def kvwrite(self, key, t, w) -> None:
        """The draft's KV write of a captured verify step, from the captured rows the
        pools held before it."""
        dev = self.dev
        need = ["x", "positions", "cache_loc_2d", "commit_lens"] + [
            f"{kv}_before.{i}" for i in range(S.DRAFT_LAYERS) for kv in "kv"
        ]
        if not self.has(key, t, need):
            return
        self.rope_rows(key, t)
        x, positions = t["x"].to(dev).contiguous(), t["positions"].to(dev)
        rows, reqs = x.shape[0], t["cache_loc_2d"].shape[0]
        if int(torch.unique(t["cache_loc_2d"]).numel()) != rows:
            self.led.error(
                f"{key}|k_after.0",
                "the step's rows share cache slots: the capture's rows before and after are not one row a slot",
            )
            return
        # the step's slots renumbered 1 .. rows, in the capture's row order
        loc = (1 + torch.arange(rows, dtype=torch.int64, device=dev)).view(
            reqs, rows // reqs
        )
        pools = {}
        for i in range(S.DRAFT_LAYERS):
            for kv in "kv":
                pool = torch.full(
                    (rows + 1, 1, S.HEAD_DIM),
                    float("nan"),
                    dtype=torch.bfloat16,
                    device=dev,
                )
                pool[1:, 0] = t[f"{kv}_before.{i}"].to(dev)
                pools[f"{kv}{i}"] = pool
        self.rope(int(positions.max()))
        S.draft_kv_write(
            x,
            w.hidden_norm,
            w.layers,
            self._rope_module.to(dev),
            positions,
            loc,
            t["commit_lens"].to(dev),
            pools,
        )
        for i in range(S.DRAFT_LAYERS):
            for kv in "kv":
                self.required(key, t, f"{kv}_after.{i}", pools[f"{kv}{i}"][1:, 0])

    def required(self, key, t, name, computed) -> None:
        got = t.get(name)
        if not isinstance(got, torch.Tensor):
            self.led.error(
                f"{key}|{name}",
                "the capture has no such tensor (the spec marks it required)",
            )
            return
        got = got.to(self.dev)
        want = (
            computed.reshape(got.shape) if computed.numel() == got.numel() else computed
        )
        self.led.compare(
            f"{key}|{name}",
            want.to(got.dtype)
            if want.dtype != got.dtype and not want.dtype.is_floating_point
            else want,
            got,
            J.Bytes(),
        )

    def optional(self, key, t, name, computed):
        """Compare where captured; the tensor the next stage takes (the captured one)."""
        got = t.get(name)
        if not isinstance(got, torch.Tensor):
            self.led.note(f"{key}|{name}: not captured")
            return computed
        self.required(key, t, name, computed)
        if got.numel() != computed.numel():
            return computed
        return got.to(self.dev).reshape(computed.shape).to(computed.dtype)

    def has(self, key, t, names) -> bool:
        """Whether the capture holds the tensors a stage starts from."""
        missing = [n for n in names if not isinstance(t.get(n), torch.Tensor)]
        if missing:
            self.led.error(
                f"{key}|inputs", f"the capture lacks {missing}: the stage is not run"
            )
        return not missing

    def front(self, key, w, t, step, rank: int) -> None:
        dev = self.dev
        if not (
            self.has(key, t, ["front.value"]) and self.has(key, step, ["positions"])
        ):
            return
        value = t["front.value"].to(dev)
        rows = value.shape[0]
        if isinstance(t.get("front.residual"), torch.Tensor):
            xn, res_new = S.add_norm(
                w.norm("input_layernorm"),
                value.clone(),
                t["front.residual"].to(dev).clone(),
            )
            self.required(key, t, "front.res_new", res_new)
        else:
            xn = S.norm_only(w.norm("input_layernorm"), value)
        xn = self.optional(key, t, "front.xn", xn)
        fused = self.optional(
            key, t, "front.fused", S.fp8_linear(w.linear("qkv_idx", rank), xn)
        )
        # caches of the step's rows alone: its slots renumbered 0 .. rows - 1
        pools = [
            torch.full(
                (rows, 1, S.HEAD_DIM), float("nan"), dtype=torch.bfloat16, device=dev
            )
            for _ in range(3)
        ]
        positions = step["positions"].to(dev)
        loc = torch.arange(rows, dtype=torch.int64, device=dev)
        q, idx_q = S.front(
            fused,
            positions,
            loc,
            w.qk_norms(),
            self.rope(int(positions.max())),
            *pools,
            1,
        )
        self.required(key, t, "front.q", q)
        self.required(key, t, "front.idx_q", idx_q)
        for name, pool in zip(
            ("front.k_rows", "front.v_rows", "front.idx_k_rows"), pools
        ):
            self.required(key, t, name, pool.reshape(rows, S.HEAD_DIM))

    def caches(self, key, prefix, idx_k, step, meta):
        """The requests' captured context as caches of their own: (the position-to-slot
        table, the K, V and index K pools, the longest length), or None (an error
        record) where a prefix tensor is missing. Slot 0 stays the padding slot."""
        dev = self.dev
        seq = step["seq_lens"].tolist()
        rpi = step["req_pool_indices"].tolist()
        lens = [n + S.VERIFY_ROWS for n in seq]
        slots = 1 + sum(lens)
        table = torch.zeros((max(rpi) + 1, max(lens)), dtype=torch.int32, device=dev)
        pools = {
            name: torch.full(
                (slots, 1, S.HEAD_DIM), float("nan"), dtype=torch.bfloat16, device=dev
            )
            for name in ("k", "v", "idx_k")
        }
        at = 1
        for b, n in enumerate(lens):
            table[rpi[b], :n] = torch.arange(at, at + n, dtype=torch.int32, device=dev)
            for name, src in (("k", prefix), ("v", prefix), ("idx_k", idx_k)):
                rows = src.get(f"{name}.{b}")
                if not isinstance(rows, torch.Tensor) or rows.shape[0] != n:
                    self.led.error(
                        f"{key}|attn.out",
                        f"the prefix capture has no {name}.{b} of {n} rows",
                    )
                    return None
                pools[name][at : at + n, 0] = rows.to(dev).reshape(n, S.HEAD_DIM)
            at += n
        return table, pools, int(meta.get("max_seqlen_k") or max(lens))

    def attn(self, key, t, prefix, idx_k, step, meta) -> None:
        dev = self.dev
        if not (
            self.has(key, t, ["front.q", "front.idx_q"])
            and self.has(
                key, step, ["seq_lens", "req_pool_indices", "row_seq_lens", "row_req"]
            )
        ):
            return
        made = self.caches(key, prefix, idx_k, step, meta)
        if made is None:
            return
        table, pools, max_seqlen = made
        row_seq, row_req = step["row_seq_lens"].to(dev), step["row_req"].to(dev)
        q, idx_q = t["front.q"].to(dev), t["front.idx_q"].to(dev)
        rows = q.shape[0]
        topk = S.select(idx_q, pools["idx_k"], table, row_seq, row_req, max_seqlen, 1)
        topk = (
            self.optional(key, t, "attn.topk_idx", topk.reshape(rows, -1))
            .reshape(topk.shape)
            .contiguous()
        )
        self.required(
            key,
            t,
            "attn.out",
            S.sparse_attn(q, pools["k"], pools["v"], table, row_seq, row_req, topk, 1),
        )

    def ffn(self, key, w, files: dict) -> None:
        dev, led = self.dev, self.led
        ranks = sorted(files)
        if ranks != list(range(TP)):
            led.error(
                f"{key}|ffn.out",
                f"the ranks' sums need the four ranks' files, the capture has ranks {ranks}",
            )
            return
        if not all(
            self.has(f"{key}|r{r}", files[r], ["attn.out", "ffn.oproj", "ffn.partial"])
            for r in ranks
        ):
            return
        for r in ranks:
            self.required(
                f"{key}|r{r}",
                files[r],
                "ffn.oproj",
                S.fp8_linear(w.linear("o_proj", r), files[r]["attn.out"].to(dev)),
            )
        t0 = files[0]
        res_in = (
            t0["front.res_new"]
            if isinstance(t0.get("front.res_new"), torch.Tensor)
            else t0["front.value"]
        )
        # the server's all-reduce of the captured partials against the f32 sum in rank order, rounded once
        summed = rank_sum([files[r]["ffn.oproj"].to(dev) for r in ranks])
        for r in ranks:
            name = next(
                (n for n in ATTN_SUM if isinstance(files[r].get(n), torch.Tensor)),
                ATTN_SUM[0],
            )
            summed_r = self.optional(f"{key}|r{r}", files[r], name, summed)
        summed = summed_r
        xn, res_out = S.add_norm(
            w.norm("post_attention_layernorm"), summed.clone(), res_in.to(dev).clone()
        )
        for r in ranks:
            self.required(f"{key}|r{r}", files[r], "ffn.res_out", res_out)
        x = self.optional(f"{key}|r0", t0, "ffn.xn", xn)
        if w.moe:
            gate_w, bias = w.router()
            logits = self.optional(
                f"{key}|r0", t0, "ffn.logits", S.router_logits(x, gate_w)
            )
            ids, weights = S.gate(logits.contiguous(), bias)
            ids = (
                self.optional(f"{key}|r0", t0, "ffn.ids", ids)
                .to(torch.int32)
                .contiguous()
            )
            weights = (
                self.optional(f"{key}|r0", t0, "ffn.weights", weights)
                .to(torch.float32)
                .contiguous()
            )
        for r in ranks:
            if w.moe:
                e = w.experts(r)
                routed = self.optional(
                    f"{key}|r{r}",
                    files[r],
                    "ffn.routed",
                    S.experts(e.method, x, ids, weights),
                )
                shared = S.mlp(
                    w.linear("shared_gate_up", r), w.linear("shared_down", r), x
                )
                shared = self.optional(f"{key}|r{r}", files[r], "ffn.shared", shared)
                partial = routed + shared
            else:
                partial = S.mlp(
                    w.linear("dense_gate_up", r), w.linear("dense_down", r), x
                )
            self.required(f"{key}|r{r}", files[r], "ffn.partial", partial)
        out = rank_sum([files[r]["ffn.partial"].to(dev) for r in ranks])
        for r in ranks:
            self.required(f"{key}|r{r}", files[r], "ffn.out", out)


def draft_weights(rank: int, dev) -> SimpleNamespace:
    """A rank's weights of the draft's KV write, from the checkpoint."""
    raws = [
        S.real_fp8_linear("draft_qkv", f"d{i}", rank, dev).raw
        for i in range(S.DRAFT_LAYERS)
    ]
    k_norms = [
        S.real_norm_weight("self_attn.k_norm", f"d{i}", dev)
        for i in range(S.DRAFT_LAYERS)
    ]
    hidden_w = S.real_draft_weight("hidden_norm.weight", dev)
    return SimpleNamespace(
        hidden_norm_weight=hidden_w,
        hidden_norm=S.gemma_norm(hidden_w),
        layers=S.draft_kv_layers(raws, k_norms),
        k_norms=k_norms,
    )


def catalog_draft(directory: str) -> dict:
    """The capture's draft files: {"draft" | "kvwrite": {(step, rows): {rank: path}}}."""
    found = {"draft": {}, "kvwrite": {}}
    for path in sorted(glob.glob(os.path.join(directory, "*_s*_w*_r?.pt"))):
        m = DRAFT_FILE.search(os.path.basename(path))
        if m:
            found[m.group(1)].setdefault((int(m.group(2)), int(m.group(3))), {})[
                int(m.group(4))
            ] = path
    return found


def catalog(directory: str):
    """The capture's files: (layer files, prefix files, step files, block selection
    files), each ``{key: {rank: path}}``."""
    layers, prefixes, steps, topks = {}, {}, {}, {}
    kinds = {None: layers, "_prefix": prefixes, "_topk": topks}
    for path in sorted(glob.glob(os.path.join(directory, "verify_*.pt"))):
        name = os.path.basename(path)
        m = LAYER_FILE.search(name)
        if m:
            step, rows, layer, rank = (int(v) for v in m.groups()[:4])
            kinds[m.group(5)].setdefault((step, rows, layer), {})[rank] = path
            continue
        m = STEP_FILE.search(name)
        if m:
            step, rows, rank = (int(v) for v in m.groups())
            steps.setdefault((step, rows), {})[rank] = path
    return layers, prefixes, steps, topks


def verify(a) -> int:
    dev = torch.device("cuda")
    log = open(a.log, "w") if a.log else None

    class Tee:  # every record to the log; the screen keeps what is not a pass
        held = ""

        def write(self, text):
            self.held += text
            while "\n" in self.held:
                line, _, self.held = self.held.partition("\n")
                if log:
                    log.write(line + "\n")
                if not log or not line.startswith("CHECK PASS"):
                    sys.stdout.write(line + "\n")

        def flush(self):
            if log:
                log.flush()
            sys.stdout.flush()

    led = J.Ledger(f"SGLang's ops on the capture {a.dir}", out=Tee())
    layers, prefixes, steps, topks = catalog(a.dir)
    want_layers = {int(v) for v in a.layers.split(",")} if a.layers else None
    want_widths = {int(v) for v in a.widths.split(",")} if a.widths else None
    want_steps = {int(v) for v in a.steps.split(",")} if a.steps else None
    parts = a.parts.split(",")
    led.note(
        f"{len(layers)} (step, rows, layer) of the capture, {len(prefixes)} with prefix files, {len(topks)} with the selected blocks, {len(steps)} steps; {S.env_facts()}"
    )
    check = Verify(led, dev)
    for layer in sorted({k[2] for k in layers}):
        if want_layers is not None and layer not in want_layers:
            continue
        w = Weights(layer, dev)
        for (step, rows, lay), by_rank in sorted(layers.items()):
            if (
                lay != layer
                or (want_widths is not None and rows not in want_widths)
                or (want_steps is not None and step not in want_steps)
            ):
                continue
            key = f"real|s{step}|w{rows}|L{layer}"
            if (step, rows) not in steps:
                led.error(key, "the capture has no _step file of this step")
                continue
            files = {r: load(p)[1] for r, p in by_rank.items()}
            for r, p in topks.get(
                (step, rows, layer), {}
            ).items():  # the selected blocks, a file of their own
                if r in files:
                    files[r].update(load(p)[1])
            step_meta, step_t = load(steps[step, rows][min(steps[step, rows])])
            for r in sorted(files):
                if "front" in parts:
                    check.front(
                        f"{key}|r{r}",
                        w,
                        files[r],
                        load(steps[step, rows][r])[1]
                        if r in steps[step, rows]
                        else step_t,
                        r,
                    )
            if "attn" in parts and (step, rows, layer) in prefixes:
                pre = {r: load(p)[1] for r, p in prefixes[step, rows, layer].items()}
                idx_k = pre[min(pre)]
                for r in sorted(files):
                    if r in pre:
                        check.attn(
                            f"{key}|r{r}", files[r], pre[r], idx_k, step_t, step_meta
                        )
            if "ffn" in parts:
                check.ffn(key, w, files)
        del w
        torch.cuda.empty_cache()
    drafts = catalog_draft(a.dir)
    if "draft" in parts:
        for (step, rows), by_rank in sorted(drafts["draft"].items()):
            if (want_widths is None or rows in want_widths) and (
                want_steps is None or step in want_steps
            ):
                for r, path in sorted(by_rank.items()):
                    check.draft(f"real|draft|s{step}|w{rows}|r{r}", load(path)[1])
    if "kvwrite" in parts and drafts["kvwrite"]:
        for r in range(TP):
            w = None
            for (step, rows), by_rank in sorted(drafts["kvwrite"].items()):
                if (
                    r in by_rank
                    and (want_widths is None or rows in want_widths)
                    and (want_steps is None or step in want_steps)
                ):
                    w = w or draft_weights(r, dev)
                    check.kvwrite(
                        f"real|kvwrite|s{step}|w{rows}|r{r}", load(by_rank[r])[1], w
                    )
            del w
            torch.cuda.empty_cache()
    led.note(
        f"draft captures: {len(drafts['draft'])} draft steps, {len(drafts['kvwrite'])} KV writes"
    )
    passed = led.verdict()
    if log:
        log.close()
    return 0 if passed else 1


def judge_window(a, led, dev) -> None:
    """A candidate of check_gfx942's ``window`` on the captured draft steps."""
    import check_gfx942 as K
    import gfx942_segments as G

    seg = G.SEGMENTS["window"]
    fn = K.load_candidate(a.candidate, seg)
    check = Verify(led, dev)
    want_widths = {int(v) for v in a.widths.split(",")} if a.widths else None
    for (step, rows), by_rank in sorted(catalog_draft(a.dir)["draft"].items()):
        if want_widths is not None and rows not in want_widths:
            continue
        for r, path in sorted(by_rank.items()):
            t = load(path)[1]
            if not check.has(
                f"real|draft|s{step}|w{rows}|r{r}", t, ["seq_lens", "req_pool_indices"]
            ):
                continue
            table, loc = check.draft_table(t)
            reqs = int(t["seq_lens"].numel())
            st = SimpleNamespace(
                rows=rows,
                reqs=reqs,
                req_to_token=table.contiguous(),
                out_cache_loc=loc.contiguous(),
                page_size=1,
                seq_lens=t["seq_lens"].to(dev).contiguous(),
                req_pool_indices=t["req_pool_indices"].to(dev).contiguous(),
                rows_of=lambda place: slice(
                    place * S.DRAFT_ROWS, (place + 1) * S.DRAFT_ROWS
                ),
            )
            for layer in range(S.DRAFT_LAYERS):
                key = f"real|draft|s{step}|w{rows}|r{r}|L{layer}"
                made = check.draft_layer(key, t, layer, table, loc)
                if made is None:
                    continue
                q, k_new, v_new, pools = made
                want_pools = {kv: pools[kv].clone() for kv in "kv"}
                S.store_block_kv(k_new, v_new, want_pools["k"], want_pools["v"], loc)
                case = SimpleNamespace(
                    segment=seg,
                    step=st,
                    weights=SimpleNamespace(),
                    kind="real",
                    rows=rows,
                    cache={},
                    extra={},
                    inputs={"q": q, "k_new": k_new, "v_new": v_new},
                    state=pools,
                )
                try:
                    K.Run.bind(fn, case)
                    got = fn(case)
                    torch.cuda.synchronize()
                except Exception as e:  # recorded: an exception is never a pass
                    led.error(key, f"{type(e).__name__}: {str(e)[:300]}")
                    continue
                for name, ok, detail in got.get("_claims", []):
                    led.claim(f"{key}|claim|{name}", ok, detail)
                for kv in "kv":
                    led.compare(
                        f"{key}|state:{kv}", pools[kv], want_pools[kv], J.Bytes()
                    )
                server = t[f"attn_out.{layer}"].to(dev)
                if a.criterion == "bytes":
                    led.compare(f"{key}|o", got.get("o"), server, J.Bytes())
                else:
                    want_case = SimpleNamespace(
                        step=st, inputs=case.inputs, state=want_pools
                    )
                    seg.compare_exact(
                        led, f"{key}|o", a.criterion, got.get("o"), server, want_case
                    )


def judge(a) -> int:
    """A candidate of check_gfx942's ``sparse``, ``attn_core`` or ``window`` on the
    captured steps."""
    import check_gfx942 as K
    import gfx942_segments as G

    dev = torch.device("cuda")
    out = open(a.log, "w") if a.log else None
    # a stage is held to the server's bytes unless it declares another structure of
    # its sums (--criterion exact)
    a.criterion = a.criterion or "bytes"
    led = J.Ledger(
        f"{a.segment} candidate={a.candidate} on the capture {a.dir}, o by {a.criterion}",
        out=out,
    )
    if a.segment == "window":
        judge_window(a, led, dev)
        passed = led.verdict()
        if out:
            out.close()
            print(
                f"REAL JUDGE {'PASS' if passed else 'FAIL'}: {sum(r['status'] == 'PASS' for r in led.records)} passed, {len(led.failed())} failed; records in {a.log}"
            )
        return 0 if passed else 1
    seg, exact_seg = G.SEGMENTS[a.segment], G.SEGMENTS["sparse"]
    fn = K.load_candidate(a.candidate, seg)
    layers, prefixes, steps, topks = catalog(a.dir)
    want_layers = {int(v) for v in a.layers.split(",")} if a.layers else None
    want_widths = {int(v) for v in a.widths.split(",")} if a.widths else None
    check = Verify(led, dev)
    for (step, rows, layer), pre_by_rank in sorted(prefixes.items()):
        if (want_layers is not None and layer not in want_layers) or (
            want_widths is not None and rows not in want_widths
        ):
            continue
        pre = {r: load(p)[1] for r, p in pre_by_rank.items()}
        step_meta, step_t = load(steps[step, rows][min(steps[step, rows])])
        for r, path in sorted(layers[step, rows, layer].items()):
            key = f"real|s{step}|w{rows}|L{layer}|r{r}"
            t = load(path)[1]
            if r in topks.get((step, rows, layer), {}):
                t.update(load(topks[step, rows, layer][r])[1])
            if r not in pre or not check.has(
                key, t, ["front.q", "front.idx_q", "attn.out"]
            ):
                continue
            made = check.caches(key, pre[r], pre[min(pre)], step_t, step_meta)
            if made is None:
                continue
            table, pools, max_seqlen = made
            st = SimpleNamespace(
                rows=rows,
                reqs=len(step_t["seq_lens"]),
                req_to_token=table.contiguous(),
                max_kv_len=max_seqlen,
                page_size=1,
                seq_lens=step_t["seq_lens"].to(dev),
                req_pool_indices=step_t["req_pool_indices"].to(dev),
                row_seq_lens=step_t["row_seq_lens"].to(dev),
                row_req=step_t["row_req"].to(dev),
            )
            q, idx_q = (
                t["front.q"].to(dev).contiguous(),
                t["front.idx_q"].to(dev).contiguous(),
            )
            topk = S.select(
                idx_q, pools["idx_k"], table, st.row_seq_lens, st.row_req, max_seqlen, 1
            ).contiguous()
            case = SimpleNamespace(
                segment=seg,
                step=st,
                weights=SimpleNamespace(grouped=None),
                kind="real",
                rows=rows,
                state={},
                cache={},
                inputs={"q": q, "idx_q": idx_q},
                extra={
                    "k": pools["k"],
                    "v": pools["v"],
                    "idx_k": pools["idx_k"],
                    "topk_idx": topk,
                },
            )
            try:
                K.Run.bind(fn, case)
                got = fn(case)
                torch.cuda.synchronize()
            except Exception as e:  # recorded: an exception is never a pass
                led.error(key, f"{type(e).__name__}: {str(e)[:300]}")
                continue
            for name, ok, detail in got.get("_claims", []):
                led.claim(f"{key}|claim|{name}", ok, detail)
            server = t["attn.out"].to(dev)
            if a.segment == "attn_core":
                want_topk = (
                    t["attn.topk_idx"].to(dev)
                    if isinstance(t.get("attn.topk_idx"), torch.Tensor)
                    else topk[0]
                )
                led.compare(
                    f"{key}|topk_idx",
                    got.get("topk_idx"),
                    want_topk.reshape(rows, -1),
                    J.Bytes(),
                )
            if a.criterion == "bytes":
                led.compare(f"{key}|o", got.get("o"), server, J.Bytes())
            else:
                exact_seg.compare_exact(
                    led, f"{key}|o", a.criterion, got.get("o"), server, case
                )
    passed = led.verdict()
    if out:
        out.close()
        print(
            f"REAL JUDGE {'PASS' if passed else 'FAIL'}: {sum(r['status'] == 'PASS' for r in led.records)} passed, {len(led.failed())} failed; records in {a.log}"
        )
    return 0 if passed else 1


def sha(t: torch.Tensor) -> str:
    return hashlib.sha256(
        t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def digests(a) -> int:
    """The loaders' weight tensors against the server's digests, by value."""
    dev = torch.device("cuda")
    bad = held = 0
    for rank in range(TP):
        path = os.path.join(a.dir, f"weights_r{rank}.json")
        theirs = (
            {v["sha256"]: name for name, v in json.load(open(path)).items()}
            if os.path.exists(path)
            else None
        )
        mine = {}
        for layer in (int(v) for v in a.layers.split(",")):
            w = Weights(layer, dev)
            mine[f"L{layer}.input_norm"] = S.real_norm_weight(
                "input_layernorm", layer, dev
            )
            mine[f"L{layer}.post_attn_norm"] = S.real_norm_weight(
                "post_attention_layernorm", layer, dev
            )
            names = ["qkv_idx", "o_proj"] + (
                ["shared_gate_up", "shared_down"]
                if w.moe
                else ["dense_gate_up", "dense_down"]
            )
            for name in names:
                lin = w.linear(name, rank)
                mine[f"L{layer}.{name}.weight"], mine[f"L{layer}.{name}.scale"] = (
                    lin.weight,
                    lin.scale,
                )
            for name, t in vars(w.qk_norms()).items():
                mine[f"L{layer}.{name}_norm"] = t
            if w.moe:
                mine[f"L{layer}.router.gate"], mine[f"L{layer}.router.bias"] = (
                    w.router()
                )
                m = w.experts(rank).method
                mine[f"L{layer}.experts.w13"] = m.w13_triton_weight.storage.data
                mine[f"L{layer}.experts.s13"] = (
                    m.w13_precision_config.b_mx_scale.storage.data
                )
                mine[f"L{layer}.experts.w2"] = m.w2_triton_weight.storage.data
                mine[f"L{layer}.experts.s2"] = (
                    m.w2_precision_config.b_mx_scale.storage.data
                )
            del w
        # the server digests the first 4096 rows of SGLang's f32 cos / sin table
        mine["rope[:4096]"] = (
            S.rope_table(4096, dev)[0].cos_sin_cache[:4096].to(torch.float32)
        )
        # the draft's KV write: every draft layer's qkv projection and K norm, and the
        # hidden norm, against the digests the server took of its draft model
        draft_path = os.path.join(a.dir, f"weights_draft_r{rank}.json")
        theirs_draft = None
        if os.path.exists(draft_path):
            theirs_draft = {
                v["sha256"]: name for name, v in json.load(open(draft_path)).items()
            }
            dw = draft_weights(rank, dev)
            mine["draft.hidden_norm"] = dw.hidden_norm_weight
            for i, layer in enumerate(dw.layers):
                mine[f"draft.L{i}.qkv.weight"] = layer.qkv.weight
                mine[f"draft.L{i}.qkv.scale"] = layer.qkv.scale
                mine[f"draft.L{i}.k_norm"] = layer.k_norm_weight
            del dw
        out = {}
        for name, t in mine.items():
            # a triton_kernels tensor is a view of row-major bytes: the bytes in memory order
            flat = t if t.is_contiguous() else torch.as_strided(t, (t.numel(),), (1,))
            digest = sha(flat)
            out[name] = {
                "dtype": str(t.dtype),
                "shape": list(t.shape),
                "sha256": digest,
            }
            # a draft tensor is held against the draft model's digests only
            server = theirs_draft if name.startswith("draft.") else theirs
            if server is None:
                print(
                    f"DIGEST rank {rank} {name} {t.dtype} {tuple(t.shape)} {digest[:16]} (no weights_r{rank}.json to hold it against)"
                )
            elif digest in server:
                held += 1
                print(f"DIGEST SAME rank {rank} {name} = the server's {server[digest]}")
            else:
                held += 1
                bad += 1
                print(
                    f"DIGEST DIFFERENT rank {rank} {name} {t.dtype} {tuple(t.shape)} {digest[:16]}: no tensor of the server with these bytes"
                )
        with open(os.path.join(a.dir, f"weights_check_r{rank}.json"), "w") as f:
            json.dump(out, f, indent=1)
        torch.cuda.empty_cache()
    if not held:
        print(
            "DIGEST VERDICT NOTHING COMPARED: the capture has no weights_r<rank>.json; this run's digests are in weights_check_r<rank>.json"
        )
        return 2
    print(
        f"DIGEST VERDICT {'PASS' if not bad else 'FAIL'}: {held} tensor(s) held against the server's, {bad} without a match"
    )
    return 1 if bad else 0


def selfdump(a) -> int:
    """A capture in the spec's format from the references themselves: a checkpoint
    layer's weights, random inputs, every rank on this card in turn."""
    dev = torch.device("cuda")
    os.makedirs(a.dir, exist_ok=True)
    layer = int(a.layer)
    w = Weights(layer, dev)
    g = torch.Generator().manual_seed(7)
    for step, rows in enumerate(int(v) for v in a.widths.split(",")):
        reqs = rows // S.VERIFY_ROWS
        seq = torch.tensor([1000 + 37 * b for b in range(reqs)], dtype=torch.int64)
        j = torch.arange(S.VERIFY_ROWS)
        step_t = {
            "positions": (seq[:, None] + j[None, :]).reshape(-1).contiguous(),
            "out_cache_loc": torch.arange(100, 100 + rows, dtype=torch.int64),
            "seq_lens": seq,
            "req_pool_indices": torch.arange(reqs, dtype=torch.int64),
            "row_seq_lens": (seq[:, None] + j[None, :] + 1).reshape(-1).contiguous(),
            "row_req": torch.arange(reqs, dtype=torch.int64).repeat_interleave(
                S.VERIFY_ROWS
            ),
        }
        value = (torch.randn(rows, S.HIDDEN, generator=g) * 0.5).bfloat16().to(dev)
        residual = (torch.randn(rows, S.HIDDEN, generator=g) * 4.0).bfloat16().to(dev)
        files = []
        for r in range(TP):
            t = {"front.value": value, "front.residual": residual}
            xn, t["front.res_new"] = S.add_norm(
                w.norm("input_layernorm"), value.clone(), residual.clone()
            )
            t["front.xn"] = xn
            t["front.fused"] = S.fp8_linear(w.linear("qkv_idx", r), xn)
            pools = [
                torch.full(
                    (rows, 1, S.HEAD_DIM),
                    float("nan"),
                    dtype=torch.bfloat16,
                    device=dev,
                )
                for _ in range(3)
            ]
            positions = step_t["positions"].to(dev)
            table = S.rope_table(int(positions.max()) + 64, dev)[1]
            t["front.q"], t["front.idx_q"] = S.front(
                t["front.fused"],
                positions,
                torch.arange(rows, dtype=torch.int64, device=dev),
                w.qk_norms(),
                table,
                *pools,
                1,
            )
            for name, pool in zip(
                ("front.k_rows", "front.v_rows", "front.idx_k_rows"), pools
            ):
                t[name] = pool.reshape(rows, S.HEAD_DIM)
            t["attn.out"] = (
                torch.randn(rows, S.FP8_LINEARS["o_proj"][1], generator=g)
                .bfloat16()
                .to(dev)
            )
            t["ffn.oproj"] = S.fp8_linear(w.linear("o_proj", r), t["attn.out"])
            files.append(t)
        summed = rank_sum([t["ffn.oproj"] for t in files])
        xn, res_out = S.add_norm(
            w.norm("post_attention_layernorm"),
            summed.clone(),
            files[0]["front.res_new"].clone(),
        )
        if w.moe:
            gate_w, bias = w.router()
            logits = S.router_logits(xn, gate_w)
            ids, weights = S.gate(logits, bias)
        for r, t in enumerate(files):
            t["ffn.attn_sum"], t["ffn.res_out"], t["ffn.xn"] = summed, res_out, xn
            if w.moe:
                t["ffn.logits"], t["ffn.ids"], t["ffn.weights"] = logits, ids, weights
                t["ffn.routed"] = S.experts(w.experts(r).method, xn, ids, weights)
                t["ffn.shared"] = S.mlp(
                    w.linear("shared_gate_up", r), w.linear("shared_down", r), xn
                )
                t["ffn.partial"] = t["ffn.routed"] + t["ffn.shared"]
            else:
                t["ffn.partial"] = S.mlp(
                    w.linear("dense_gate_up", r), w.linear("dense_down", r), xn
                )
        out = rank_sum([t["ffn.partial"] for t in files])
        for r, t in enumerate(files):
            t["ffn.out"] = out
            meta = {
                "step": step,
                "rows": rows,
                "requests": reqs,
                "layer": layer,
                "rank": r,
                "eager": True,
                "launches": [],
            }
            torch.save(
                {
                    "meta": meta,
                    "t": {k: v.detach().cpu().contiguous() for k, v in t.items()},
                },
                os.path.join(a.dir, f"verify_s{step:04d}_w{rows}_L{layer:02d}_r{r}.pt"),
            )
            torch.save(
                {"meta": {**meta, "page_size": 1}, "t": step_t},
                os.path.join(a.dir, f"verify_s{step:04d}_w{rows}_r{r}_step.pt"),
            )
        print(
            f"SELFDUMP step {step}: {rows} rows, layer {layer}, {TP} ranks, {len(files[0])} tensors a rank",
            flush=True,
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("verify", "digests", "selfdump", "judge"))
    ap.add_argument(
        "--segment", default="attn_core", choices=("sparse", "attn_core", "window")
    )
    ap.add_argument("--candidate", default="ref")
    ap.add_argument(
        "--criterion",
        default="",
        help="judge: bytes (the default) or exact[:slack], the attention output against the captured one",
    )
    ap.add_argument("--dir", required=True)
    ap.add_argument("--layers", default="")
    ap.add_argument("--layer", default="5")
    ap.add_argument("--widths", default="")
    ap.add_argument("--steps", default="")
    ap.add_argument("--parts", default="front,attn,ffn,draft,kvwrite")
    ap.add_argument("--log", default="")
    a = ap.parse_args()
    if a.what == "verify":
        return verify(a)
    if a.what == "judge":
        return judge(a)
    if a.what == "digests":
        a.layers = a.layers or "0,3,31,59"
        return digests(a)
    a.widths = a.widths or "8,16"
    return selfdump(a)


if __name__ == "__main__":
    sys.exit(main())
