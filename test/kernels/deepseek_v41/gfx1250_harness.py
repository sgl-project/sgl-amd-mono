"""Time the gfx1250 DeepSeek-V4.1-Flash step kernel without SGLang: the served target launch,
on random weights at the checkpoint's shapes, over a fixed context, repeated N steps.

One process a TP rank on one host (``torchrun --standalone --nproc-per-node 4``). Each rank
builds ``StepRunner`` as the server does: the same target, draft and preparation launchers
(the width plan's per-TP values), the same pointer tables
and peer buffers. What SGLang would give it is made here:

- the checkpoint: a ``Checkpoint`` that makes each tensor the first time the tables ask for
  it, at the shape they ask for. A tensor every rank holds whole (the router, ``wq_a``,
  the norms) is the same on every rank; a TP shard differs by rank. FP8 values are
  ``randn`` with an E8M0 code of ``1 / sqrt(K)``, so a GEMV keeps values near 1;
- the router bias: ``--pool N`` gives N experts of each layer a bias of 100, so every row
  picks its 6 experts from those N (``--pool 32``: about 23 distinct experts a layer, the
  median in c1 serving). ``--pool 0``: no bias (about 34);
- the model: the layer topology of ``test/unit/data/dsv41_flash_text_config.json``, RoPE
  tables, and an Engram hasher whose tables hold ``--engram-rows`` rows a hash column;
- the caches: every target layer's sliding window, each kv source's compressed, index and
  state caches, filled with finite random records for a context of ``--ctx`` tokens;
- the step: one request, rows at positions ``ctx .. ctx + 5``, the same token ids every step.

The step's work is the same every step: the same keys are selected and the same experts
routed (up to float atomics). No draft launch runs between the target launches.

With ``--stamps PREFIX`` the build is the layer-stamps build (``overrides.LAYER_STAMPS``)
and every ``--every``-th timed step is appended to ``PREFIX.rank<r>.bin`` (the runner's
records).

``--dry-run`` (CPU, no GPU): builds the tables on the CPU and runs the preparation's
reference (``inputs.fill_step``), then, with ``--compile``, compiles the target and draft
launchers as the runner does (``COMPILE_ONLY``) and prints their ELF md5.
``--smoke``: a small GPU op and the peer buffer handshake on every rank, nothing else.

``overrides.SERVE_MAX_ROWS`` (the serve rows the buffers are laid out for)
works here too. ``HARNESS_ROT_TRACE=1`` keeps every timed target launch's CTA start stamps (a
device copy a step, no host wait) and prints the cluster class of each launch and the target
time by class; ``HARNESS_REVOTE=N`` gives the request a new id every N timed steps, so the
cluster rotation is voted again.
``HARNESS_HIDDEN_SAVE=PREFIX`` saves the last launch's final hidden states to
``PREFIX.rank<r>.pt``, to compare two arms.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import re
import sys
import time
import zlib
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
TEXT_CONFIG = os.path.join(
    HERE, "..", "..", "unit", "data", "dsv41_flash_text_config.json"
)
PKG = "sgl_amd_mono.deepseek_v41.gfx1250"


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--ctx", type=int, default=350_000, help="the step's first position"
    )
    ap.add_argument("--steps", type=int, default=200, help="timed steps")
    ap.add_argument(
        "--warmup", type=int, default=20, help="steps before the timed ones"
    )
    ap.add_argument("--every", type=int, default=2, help="stamp every N-th timed step")
    ap.add_argument("--stamps", default=None, help="layer stamps file prefix")
    ap.add_argument(
        "--ids", action="store_true", help="stamps: also the routed expert ids"
    )
    ap.add_argument(
        "--pool", type=int, default=32, help="experts a layer routes to (0: all)"
    )
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument(
        "--engram-rows", type=int, default=1_000_003, help="rows a hash column"
    )
    ap.add_argument("--window-pages", type=int, default=8, help="pages a window cache")
    ap.add_argument("--page", type=int, default=256, help="SGLang's page size")
    ap.add_argument("--tp", type=int, default=int(os.environ.get("WORLD_SIZE", "4")))
    ap.add_argument("--rank", type=int, default=int(os.environ.get("RANK", "0")))
    ap.add_argument(
        "--dry-run", action="store_true", help="CPU: tables and inputs only"
    )
    ap.add_argument(
        "--compile", action="store_true", help="dry run: compile, print md5"
    )
    ap.add_argument("--smoke", action="store_true", help="GPU op + peer handshake only")
    ap.add_argument("--json", default=None, help="rank 0: write the summary here")
    return ap.parse_args(argv)


def set_overrides(a) -> None:
    """The deployment the plugin reads at import: TP size, page size, the stamps."""
    from sgl_amd_mono.deepseek_v41.gfx1250 import overrides

    overrides.TP, overrides.PAGE_SIZE = a.tp, a.page
    if a.stamps:
        overrides.LAYER_STAMPS = a.stamps
        overrides.LAYER_STAMPS_EVERY, overrides.LAYER_STAMPS_IDS = a.every, a.ids


# ------------------------------------------------------------------ weights
# checkpoint names as ``ckpt.shard`` cuts them: a TP shard differs by rank
SHARDED = re.compile(
    r"\.attn\.(wq_b|wo_a|wo_b)\.(weight|scale)$|\.attn\.attn_sink$|^head\.weight$"
    r"|\.markov_head\.head\.weight$|\.shared_experts\."
)
FP8 = re.compile(
    r"(\.attn\.(wq_a|wkv|wq_b|wo_a|wo_b)|\.shared_experts\.w[123]|\.indexer\.wq_b"
    r"|\.engram\.wkv|main_proj)\.weight$"
)
CODE_W13, CODE_W2 = 119, 121  # E8M0 codes of the routed experts' random E2M1 bytes
# Mapped bytes after each checkpoint tensor. The kernel prefetches past the end of some
# small tensors: step.py's index-layer prefetch of idx.wq_b.scale (rows of QL // 32 bytes)
# steps QL // 32 * 4 bytes a row, so it reads up to 20.5 KB from the 5 KB tensor. In a
# server the next bytes are other tensors; here a tensor can end its allocation, and a
# prefetch of an unmapped page is a fatal fault (retry off).
TAIL_SLACK = 64 << 10


class RandomCheckpoint:
    """``weights.Checkpoint`` with random tensors, made at the first ask and kept."""

    def __init__(self, D, dev, rank, seed, pool, dry):
        self.D, self.dev, self.rank, self.seed = D, dev, rank, seed
        self.pool, self.dry = pool, dry
        self.made, self.stacks = {}, {}

    def _gen(self, name, sharded=None):
        if sharded is None:
            sharded = bool(SHARDED.search(name))
        import torch

        g = torch.Generator(device=self.dev)
        s = zlib.crc32(name.encode()) ^ (self.seed << 1)
        g.manual_seed(s ^ ((self.rank + 1) << 33) if sharded else s)
        return g

    def _randn(self, name, shape, std, dtype):
        import torch

        x = torch.randn(shape, generator=self._gen(name), device=self.dev)
        return (x * std).to(dtype)

    def _shape(self, name):
        D = self.D
        if re.search(r"\.hc_(ffn|attn)_fn$", name):
            return (24, D.HC * D.HID)
        if re.search(r"\.hc_(ffn|attn)_scale$", name):
            return (3,)
        if re.search(r"\.hc_(ffn|attn)_base$", name):
            return (24,)
        if name.endswith(".markov_head.embed.weight"):
            return (D.VOCAB, 256)
        if name.endswith(".markov_head.head.weight"):
            return (D.VR, 256)
        raise KeyError(f"no shape for {name}")

    def make(self, name, shape):
        import torch

        if shape is None:
            shape = self._shape(name)
        shape = tuple(int(x) for x in shape)
        bf16, f32 = torch.bfloat16, torch.float32
        if name.endswith(".scale"):  # an MXFP8 weight's E8M0 codes [rows / 32, K / 32]
            code = 127 - round(math.log2(shape[1] * 32) / 2)
            return torch.full(shape, code, dtype=torch.uint8, device=self.dev)
        if FP8.search(name):
            return self._randn(name, shape, 1.0, torch.float8_e4m3fn)
        if name.endswith("norm.weight"):
            return torch.ones(shape, dtype=bf16, device=self.dev)
        if name.endswith(".attn_sink") or re.search(r"\.hc_(ffn|attn)_base$", name):
            return torch.zeros(shape, dtype=f32, device=self.dev)
        if re.search(r"\.hc_(ffn|attn)_scale$", name):
            return torch.ones(shape, dtype=f32, device=self.dev)
        if re.search(r"\.hc_(ffn|attn)_fn$", name):
            return self._randn(name, shape, shape[1] ** -0.5, f32)
        if name.endswith(".ffn.gate.bias"):
            return self.route_bias(name, shape[0])
        if name == "embed.weight":
            return self._randn(name, shape, 1.0, bf16)
        if name.endswith((".q_weight", ".k_weight")):
            return self._randn(name, shape, shape[1] ** -0.25, f32)
        if (
            name.endswith(".weight") and len(shape) == 2
        ):  # bf16 linears: router, heads, ...
            return self._randn(name, shape, shape[1] ** -0.5, bf16)
        raise KeyError(f"no rule for checkpoint tensor {name} {shape}")

    def slack(self, t):
        """``t`` copied to the front of a buffer ``TAIL_SLACK`` bytes longer."""
        import torch

        if self.dry:
            return t
        nb = t.numel() * t.element_size()
        buf = torch.zeros(nb + TAIL_SLACK, dtype=torch.uint8, device=t.device)
        buf[:nb].copy_(t.reshape(-1).view(torch.uint8))
        return buf[:nb].view(t.dtype).view(t.shape)

    def route_bias(self, name, experts):
        """The router's correction bias: ``pool`` experts at 100 (every row picks among
        them), the rest 0; the same on every rank."""
        import torch

        b = torch.zeros(experts, dtype=torch.float32)
        if self.pool:
            g = torch.Generator().manual_seed(zlib.crc32(name.encode()) ^ self.seed)
            b[torch.randperm(experts, generator=g)[: min(self.pool, experts)]] = 100.0
        return b.to(self.dev)

    # the weights.Checkpoint interface
    def __call__(self, name, shape=None):
        from sgl_amd_mono.deepseek_v41.gfx1250.weights import MonoUnsupported

        t = self.made.get(name)
        if t is None:
            t = self.made[name] = self.slack(self.make(name, shape))
        if shape is not None and tuple(t.shape) != tuple(shape):
            raise MonoUnsupported(f"{name} {tuple(t.shape)}, expected {tuple(shape)}")
        return t

    def has(self, name):
        return True

    def experts(self, prefix):
        """A layer's routed experts in the kernel's layout (``ckpt.ExpertStack``): random
        E2M1 bytes (no code is a NaN) with constant E8M0 codes."""
        import torch

        if prefix in self.stacks:
            return self.stacks[prefix]
        D = self.D
        E = D.EXPERTS if prefix.startswith("layers.") else D.DRAFT_EXPERTS
        H, PAD = D.HID, D.MOE_IPAD
        u8 = torch.uint8
        shapes = {
            "mw13": (E, 2 * PAD, H // 2),
            "ms13": (E, 2 * PAD // 32, H // 32 * 32),
            "mw2": (E, H, PAD // 2),
            "ms2": (E, H // 32, PAD // 32 * 32),
        }
        out = {}
        for k, sh in shapes.items():
            if k.startswith("ms"):
                code = CODE_W13 if k == "ms13" else CODE_W2
                out[k] = torch.full(sh, code, dtype=u8, device=self.dev)
            elif self.dry:  # addresses only: the CPU never reads them
                out[k] = torch.empty(sh, dtype=u8, device=self.dev)
            else:
                g = self._gen(f"{prefix}.experts.{k}", sharded=True)
                out[k] = torch.randint(
                    0, 256, sh, dtype=u8, generator=g, device=self.dev
                )
        from sgl_amd_mono.deepseek_v41.gfx1250 import iod_place

        if iod_place.L.ON:  # the die-local layout: the same experts, packed as at load
            out = (
                iod_place.empty_stack(E, self.dev) if self.dry else iod_place.place(out)
            )
        self.stacks[prefix] = out
        return out


# ------------------------------------------------------------------ the model
def rope(theta, positions, dev):
    """A complex64 ``freqs_cis [positions, 32]`` (the values only need to be finite)."""
    import torch

    inv = theta ** (-torch.arange(0, 64, 2, dtype=torch.float64, device=dev) / 64)
    ang = torch.arange(positions, dtype=torch.float64, device=dev)[:, None] * inv[None]
    return torch.polar(torch.ones_like(ang), ang).to(torch.complex64)


def fake_model(D, ES, text, dev, rank, seed, engram_rows, ilw, dry=False):
    """What ``StepTables`` reads of SGLang's model: the layers' topology and RoPE tables,
    the Engram hasher and this rank's shard of each Engram table."""
    import torch

    window_rope = rope(float(text.rope_theta), ilw, dev)
    comp_rope = rope(float(getattr(text, "compress_rope_theta", 160000)), ilw, dev)
    kv_src, idx_src = set(text.kv_source_layer_ids), set(text.index_source_layer_ids)
    eng = [int(k) for k in text.engram_layer_ids]
    ncol = ES.NCOL
    g = torch.Generator().manual_seed(seed ^ 0x5EED)
    sizes = torch.tensor(
        [
            [engram_rows + 2 * (c + ncol * s) for c in range(ncol)]
            for s in range(len(eng))
        ],
        dtype=torch.int64,
    )
    offsets = torch.cumsum(sizes, 1) - sizes
    hasher = SimpleNamespace(
        multipliers=torch.randint(1, 1 << 19, (len(eng), ES.NGR), generator=g) * 2 + 1,
        primes=sizes.view(len(eng), ES.NGR - 1, ES.NHC),
        offsets=offsets,
        max_ngram_size=ES.NGR,
        token_map=(torch.arange(D.VOCAB, device=dev) % 99092).to(torch.int64),
        pad_id=2,
        image_token_id=None,
    )
    layers = []
    for i in range(D.LAYERS):
        r = int(text.compress_ratios[i])
        attn = SimpleNamespace(
            compress_ratio=r,
            indexer=object() if (r and i in idx_src) else None,
            compressor=object() if (r and i in kv_src) else None,
            freqs_cis=comp_rope if r else window_rope,
            softmax_scale=D.KV_DIM**-0.5,
        )
        layers.append(SimpleNamespace(self_attn=attn, engram=None))
    for slot, k in enumerate(eng):
        first = int(offsets[slot, rank * ES.HPR])
        rows = int(sizes[slot, rank * ES.HPR : (rank + 1) * ES.HPR].sum())
        if dry:  # addresses only
            w = torch.empty(rows, 256, dtype=torch.uint8, device=dev)
        else:  # E4M3 bytes below 2.0 (exponent bit 3 clear: no NaN code)
            gg = torch.Generator(device=dev).manual_seed(seed ^ (k << 8) ^ (rank << 40))
            w = torch.randint(
                0, 256, (rows, 256), generator=gg, dtype=torch.uint8, device=dev
            )
            w &= 0xBF
        tab = SimpleNamespace(
            weight=w,
            scale=torch.full((rows, 8), 124, dtype=torch.uint8, device=dev),
            rows=rows,
            row_start=first,
            _cols_per_rank=ES.HPR,
            host_table=None,
            mxfp4=False,
        )
        layers[k].engram = SimpleNamespace(embed=tab, layer_hash_index=slot)
    return SimpleNamespace(model=SimpleNamespace(layers=layers, engram_hasher=hasher))


# ------------------------------------------------------------------ the caches
def fill_records(buf, n, gen):
    """KVLayout.V4 pages ``[pages, page bytes]`` of ``n`` records: 448 E4M3 dims, 64 bf16
    RoPE dims, then the records' E8M0 codes (127: 1.0) after the page's data."""
    import torch

    pages, dev, R = buf.shape[0], buf.device, 576
    for p0 in range(0, pages, 64):
        p1 = min(pages, p0 + 64)
        data = buf[p0:p1, : n * R].view(p1 - p0, n, R)
        data[..., :448] = (
            torch.randn(p1 - p0, n, 448, generator=gen, device=dev)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
        rope_ = (torch.randn(p1 - p0, n, 64, generator=gen, device=dev) * 0.5).to(
            torch.bfloat16
        )
        data[..., 448:] = rope_.view(torch.uint8).view(p1 - p0, n, 128)
        codes = buf[p0:p1, n * R : n * R + n * 8].view(p1 - p0, n, 8)
        codes[..., :7] = 127
        codes[..., 7] = 0


class FakePool:
    """The parts of SGLang's ``DeepSeekV4TokenToKVPool`` that ``StepTables.bind_caches``
    reads: page ``i`` of the full pool is entry ``i`` of the full page table; the window
    caches hold ``window_pages`` pages, mapped ``i % window_pages``."""

    request_window = None
    INDEX_PAGE = 64
    RING = 8

    def __init__(self, D, tables_mod, plans, full_pages, window_pages, dev, seed, dry):
        import torch

        self.P = 1 << D.WBLK_SH
        self.plans = plans
        pb = tables_mod.page_bytes
        gen = torch.Generator(device=dev).manual_seed(seed ^ 0xCAC4E)
        u8 = torch.uint8

        def records(pages, n):
            buf = torch.zeros(pages, pb(n), dtype=u8, device=dev)
            if not dry:
                fill_records(buf, n, gen)
            return buf

        self.win = [records(window_pages, self.P) for _ in range(D.LAYERS)]
        self.main, self.payload, self.scale, self.state = {}, {}, {}, {}
        for i, p in enumerate(plans):
            if not p.compresses:
                continue
            n = self.P // p.ratio
            self.main[i] = records(full_pages, n)
            keys = full_pages * n
            if dry:
                self.payload[i] = torch.empty(
                    keys // 64, 1, 4, 64, 16, dtype=u8, device=dev
                )
            else:
                self.payload[i] = torch.randint(
                    0,
                    256,
                    (keys // 64, 1, 4, 64, 16),
                    generator=gen,
                    dtype=u8,
                    device=dev,
                )
            self.scale[i] = torch.randint(
                118, 128, (keys // 64, 1, 4, 64), generator=gen, dtype=u8, device=dev
            )
            if p.ratio == 2:
                kv = torch.zeros(
                    2 * self.RING, 2 * D.KV_DIM, dtype=torch.float32, device=dev
                )
                self.state[i] = SimpleNamespace(
                    ring_size=self.RING, kv_score_buffer=SimpleNamespace(kv_score=kv)
                )

    def get_swa_key_page_size(self):
        return self.P

    def get_swa_raw_buffer(self, i):
        return self.win[i]

    def get_extra_key_page_size(self, i):
        return self.P // self.plans[i].ratio

    def get_extra_key_buffer(self, i):
        return self.main[i]

    def low_ratio_index_k_is_split(self, i):
        return True

    def low_ratio_index_k_page8(self, i):
        return False

    def get_index_k_page_size(self, ratio):
        return self.INDEX_PAGE

    def get_index_k_fp4_payload_buffer(self, i):
        return self.payload[i]

    def get_index_k_fp4_scale_buffer(self, i):
        return self.scale[i]

    def get_attention_compress_states(self, i):
        return self.state[i]


# ------------------------------------------------------------------ a step's inputs
class Inputs:
    """One request: rows at positions ``ctx .. ctx + 5``, its page tables, its ring (row 1
    of each state pool) and its Engram lookback; the same every step."""

    def __init__(self, D, inputs_mod, tables, ctx, window_pages, seed, dev):
        import torch

        rows, P = D.ROWS_PER_REQ, 1 << D.WBLK_SH
        g = torch.Generator().manual_seed(seed ^ 0x1D5)
        self.ids = torch.randint(1000, D.VOCAB - 1000, (rows,), generator=g)
        self.ids = self.ids.to(torch.int32).to(dev)
        self.positions = (ctx + torch.arange(rows, dtype=torch.int64)).to(dev)
        self.table_rows = torch.zeros(rows, dtype=torch.int32, device=dev)
        depth = tables.lookup["depth"]
        self.lookback = torch.randint(1000, D.VOCAB - 1000, (1, depth), generator=g)
        self.lookback = self.lookback.to(torch.int32).to(dev)
        self.states = {
            i: torch.ones(1, 1, dtype=torch.int32, device=dev)
            for i in tables.state_layers
        }
        npages = -(-(1 << 20) // P) + 1  # as check mode's
        self.pages = inputs_mod.StepPages(npages, P, dev)
        self.pages.full[0].copy_(torch.arange(npages, dtype=torch.int32))
        self.pages.window[0].copy_(
            torch.arange(npages, dtype=torch.int32) % window_pages
        )
        self.end = ctx + rows
        self.full_pages = -(-(ctx + rows) // P) + 1

    def step_args(self):
        return (
            self.ids,
            self.positions,
            self.table_rows,
            self.pages,
            self.states,
            self.lookback,
            ["harness"],
            [0.0],
            [1.0],
        )


# ------------------------------------------------------------------ runs
def modules():
    D = importlib.import_module(f"{PKG}.kernels.dims")
    ES = importlib.import_module(f"{PKG}.kernels.engram")
    tables_mod = importlib.import_module(f"{PKG}.tables")
    inputs_mod = importlib.import_module(f"{PKG}.inputs")
    return D, ES, tables_mod, inputs_mod


def text_config():
    with open(TEXT_CONFIG) as f:
        cfg = json.load(f)
    return SimpleNamespace(**cfg.get("text_config", cfg))


def plan_line():
    WP = importlib.import_module(f"{PKG}.plan.width_plan")
    D = importlib.import_module(f"{PKG}.kernels.dims")
    p = WP.resolve(D.ROWS_PER_REQ, D.DSPARK_W, part="target")
    keys = (
        "mfp2_min",
        "pollsw",
        "draft_noah",
        "target_noah",
        "xlamp",
        "tkpr",
        "rasm",
        "rpollth",
    )
    return " ".join(f"{k}={getattr(p, k, '-')}" for k in keys) + f" | key {p.key()}"


def build_world(a, dev, dry):
    """The checkpoint, model, caches and step inputs of this rank."""
    D, ES, tables_mod, inputs_mod = modules()
    text = text_config()
    t0 = time.perf_counter()
    ck = RandomCheckpoint(D, dev, a.rank, a.seed, a.pool, dry)
    model = fake_model(
        D, ES, text, dev, a.rank, a.seed, a.engram_rows, inputs_mod.ILW, dry
    )
    plans = tables_mod.layer_plans(
        text.compress_ratios,
        text.kv_source_layer_ids,
        text.index_source_layer_ids,
        text.candidate_source_layer_id,
        [int(k) for k in text.engram_layer_ids],
    )
    full_pages = -(-(a.ctx + D.ROWS_PER_REQ) // a.page) + 1
    pool = FakePool(D, tables_mod, plans, full_pages, a.window_pages, dev, a.seed, dry)
    return SimpleNamespace(
        D=D, text=text, ck=ck, model=model, pool=pool, plans=plans,
        tables_mod=tables_mod, inputs_mod=inputs_mod, t_world=time.perf_counter() - t0,
    )  # fmt: skip


def check_tables(tables, D, tables_mod):
    """Every layer row's pointers set (no zero where a pointer is read), and no two
    buffers of the address map partly overlapping (a view inside its base, as the noise
    row inside the embedding, is not an overlap)."""
    M = tables.M
    bad = []
    for Ly, row in enumerate(tables.rows):
        for k, v in zip(M.LKEYS, row):
            if v == 0 and k not in tables_mod.ZERO_KEYS:
                bad.append((Ly, k))
    spans = [s for s in tables.address_map() if s[1] > s[0]]
    over = [
        (a[2], b[2])
        for a, b in zip(spans, spans[1:])
        if b[0] < a[1] and a[0] != b[0] and b[1] > a[1]
    ]
    return bad, over


def dry_run(a):
    import torch

    w = build_world(a, torch.device("cpu"), dry=True)
    D, tables_mod, inputs_mod = w.D, w.tables_mod, w.inputs_mod
    buffers = importlib.import_module(f"{PKG}.buffers")
    runner_mod = importlib.import_module(f"{PKG}.runner")
    K = {
        n: importlib.import_module(f"{PKG}.kernels.{n}")
        for n in runner_mod.KERNEL_MODULES
    }
    print(
        f"dry run: TP{D.TP} rank {a.rank} page {1 << D.WBLK_SH} ctx {a.ctx}; plan {plan_line()}"
    )
    miss = buffers.check_catalog(K)
    assert not miss, miss
    sizes = buffers.scratch_bytes(K, D.LAYERS + D.DRAFT_LAYERS)
    scratch = {n: torch.zeros(b, dtype=torch.uint8) for n, b in sizes.items()}
    M = K["step"]
    nrecv = runner_mod.recv_bytes(M.STOP_OFF, M.IXR_OFF)
    print(f"  serve rows {D.SERVE_MAX_ROWS} (T_MAX {D.T_MAX}): receive {nrecv / 2**20:.1f} MB a rank "
          f"(half {M.RECV_HALF / 2**20:.2f} MB, slot {M.TPTG() * 16 / 2**20:.3f} MB x {D.RECV_SLOTS}; "
          f"stamps build {max(nrecv, -(-M.LSTAMP_END // (2 << 20)) * (2 << 20)) / 2**20:.1f} MB), "
          f"scratch {sum(sizes.values()) / 2**20:.1f} MB")  # fmt: skip
    recv_bufs = [torch.zeros(1 << 21, dtype=torch.uint8) for _ in range(D.TP)]
    t0 = time.perf_counter()
    tables = tables_mod.StepTables(
        K, w.ck, w.model, w.text, scratch, [b.data_ptr() for b in recv_bufs], a.rank,
        int(w.text.dspark_noise_token_id), cpu_group=None,
    )  # fmt: skip
    t1 = time.perf_counter()
    assert tables.bind_caches(w.pool)
    inp = Inputs(
        D, inputs_mod, tables, a.ctx, a.window_pages, a.seed, torch.device("cpu")
    )
    assert (
        inputs_mod.step_refusal(D.ROWS_PER_REQ, inp.end, inp.pages.full.shape[1])
        is None
    )
    tables.bind_step(inp.pages.window, inp.pages.full)
    look = tables.lookup
    inputs_mod.fill_step(
        tables.step, scratch, inp.positions, inp.ids, inp.table_rows, inp.states,
        tables.draft_rope, inp.lookback, look["token_map"], look["pad_id"], look["dead_token"],
    )  # fmt: skip
    bad, over = check_tables(tables, D, tables_mod)
    sel = {
        i: (p.ratio, p.selects, p.compresses, p.topk_owner, p.kv_owner)
        for i, p in enumerate(w.plans)
        if p.ratio
    }
    S = tables.step
    print(f"  world {w.t_world:.1f} s, tables {t1 - t0:.1f} s; {len(tables.rows)} layer rows, "
          f"{len(w.ck.made)} checkpoint tensors, {len(w.ck.stacks)} expert stacks")  # fmt: skip
    print(
        f"  selecting {tables.selecting} owners {tables.owners} state {tables.state_layers}"
    )
    print(f"  rpos {S['rpos'][:6].tolist()} ibound1 {S['ibound1'][:6].tolist()} "
          f"ibound2 {S['ibound2'][:6].tolist()} kmeta {S['kmeta'][:8].tolist()}")  # fmt: skip
    print(f"  snap {S['snap'][:8].tolist()} cplan2 {S['cplan2'][:8].tolist()}")
    print(
        f"  ratio layers {len(sel)}; zero pointers {bad[:8]} ({len(bad)}); overlaps {over[:4]} ({len(over)})"
    )
    finite = all(
        bool(torch.isfinite(t.float()).all())
        for n, t in w.ck.made.items()
        if t.dtype != torch.uint8 and t.numel() < (1 << 28)
    )
    print(f"  checkpoint tensors finite: {finite}")
    ok = not bad and not over and finite
    if a.compile:
        ok = compile_only(a) and ok
    print("dry run:", "OK" if ok else "FAILED")
    return 0 if ok else 1


def compile_only(a):
    """The target and draft launchers as ``StepRunner._build`` makes them, compiled with
    ``COMPILE_ONLY`` (no GPU); prints their ELF md5."""
    os.environ["COMPILE_ONLY"] = "1"
    os.environ.setdefault("FLYDSL_GPU_ARCH", "gfx1250")
    from sgl_amd_mono.deepseek_v41.gfx1250.code_objects import launcher_code_objects

    M = importlib.import_module(f"{PKG}.kernels.step")
    D = importlib.import_module(f"{PKG}.kernels.dims")
    ok = True
    for part in ("target", "draft"):
        launch, _ = M.build(
            D.ROWS_PER_REQ, a.rank, NL=D.LAYERS, ndr=D.DRAFT_LAYERS, trd=D.DSPARK_W,
            part=part, sources=M.SOURCES, kv_rec="fp8", index_fp4=True,
            rotate=True,
            **(dict(layer_stamps=True) if a.stamps else {}),
        )  # fmt: skip
        launch(0, 0, 0, 0, 0, 1.0, 0, 0, 0, D.LAYERS, 0)
        elfs = launcher_code_objects(launch)
        ok = ok and len(elfs) == 1
        for elf in elfs:
            print(f"  elf {part} r{a.rank} {hashlib.md5(elf).hexdigest()} {len(elf)} B")
    return ok


def smoke(a):
    import torch
    import torch.distributed as dist

    from sgl_amd_mono.common.peer import PeerBuffer

    local = int(os.environ.get("LOCAL_RANK", a.rank))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    dist.init_process_group("gloo")
    x = torch.randn(256, 256, device=dev)
    y = (x @ x).sum().item()
    free, total = torch.cuda.mem_get_info(dev)
    peer = PeerBuffer(2 << 20, dist.group.WORLD, a.rank, a.tp, dev, fine_grained=True)
    peer.bytes[:16].fill_(a.rank + 1)
    torch.cuda.synchronize()
    dist.barrier()
    peer.close()
    name = torch.cuda.get_device_properties(dev).gcnArchName
    line = f"smoke rank {a.rank} {name} free {free / 2**30:.0f}/{total / 2**30:.0f} GB ok ({math.isfinite(y)})"
    lines = [None] * a.tp
    dist.all_gather_object(lines, line)
    if a.rank == 0:
        print("\n".join(lines), flush=True)
    dist.destroy_process_group()
    return 0


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    return xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))]


def run(a):
    import logging

    import torch
    import torch.distributed as dist

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    local = int(os.environ.get("LOCAL_RANK", a.rank))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    dist.init_process_group("gloo")
    group = dist.group.WORLD
    T0 = time.perf_counter()
    w = build_world(a, dev, dry=False)
    D = w.D
    runner_mod = importlib.import_module(f"{PKG}.runner")
    from sgl_amd_mono.deepseek_v41.gfx1250.code_objects import launcher_code_objects

    torch.cuda.synchronize()
    t_world = time.perf_counter() - T0
    t0 = time.perf_counter()
    runner = runner_mod.StepRunner(
        w.ck, w.model, w.text, a.rank, group, int(w.text.dspark_noise_token_id),
        forced=None, serving=False,
    )  # fmt: skip
    t_build = time.perf_counter() - t0
    runner.tables.bind_caches(w.pool)
    md5 = {
        part: [
            hashlib.md5(e).hexdigest()
            for e in launcher_code_objects(runner.launchers[i])
        ]
        for part, i in (("target", runner_mod.TARGET), ("draft", runner_mod.DRAFT))
    }
    inp = Inputs(D, w.inputs_mod, runner.tables, a.ctx, a.window_pages, a.seed, dev)
    bad = runner.check_inputs(
        inp.ids, inp.positions, inp.table_rows, inp.states, inp.lookback
    )
    args = inp.step_args()
    # the kernel's cross-rank polls give up after 2 s: every rank starts the steps together
    torch.cuda.synchronize()
    dist.barrier()
    stamped = runner._layer_stamps
    runner._layer_stamps = False  # no records of the warm-up steps
    t0 = time.perf_counter()
    for _ in range(a.warmup):
        runner.step(*args, end=inp.end)
        runner.verify_outputs(1)
    torch.cuda.synchronize()
    runner.check_previous()
    t_warm = time.perf_counter() - t0
    runner._layer_stamps = stamped
    trace = os.environ.get("HARNESS_ROT_TRACE", "0") == "1"
    revote = int(os.environ.get("HARNESS_REVOTE", "0") or 0)
    ring = (
        torch.zeros(a.steps, D.CTAS, dtype=torch.int32, device=dev) if trace else None
    )
    by_launch = []  # target ms of timed launch i (read at step i + 1)
    ms = []
    t0 = time.perf_counter()
    for i in range(a.steps):
        if revote and i and i % revote == 0:
            args = args[:6] + ([f"harness{i // revote}"],) + args[7:]
        runner.step(*args, end=inp.end)
        if trace:
            ring[i].copy_(runner._lite)
        runner.verify_outputs(1)
        if i:
            by_launch.append(runner.last_ms)
        if runner.last_ms:
            ms.append(runner.last_ms)
    torch.cuda.synchronize()
    runner.check_previous()
    ms.append(runner.last_ms)
    by_launch.append(runner.last_ms)
    t_steps = time.perf_counter() - t0
    rot = dict(mode="vote", rot=getattr(getattr(runner, "_vote", None), "rot", 0),
               changes=getattr(getattr(runner, "_vote", None), "changes", 0))  # fmt: skip
    if trace:
        cls = [runner_mod.rotation_class(r) for r in ring.cpu().numpy()]
        rot["classes"] = cls
        rot["flips"] = sum(int(x != y) for x, y in zip(cls, cls[1:]))
        rot["by_class"] = {
            c: (cls.count(c), pct([m for k, m in zip(cls, by_launch) if k == c and m], 50))
            for c in sorted({c for c in cls if c is not None})
        }  # fmt: skip
    # the last launch's final hidden states: finite, and bitwise the same across arms of a
    # bitwise change (up to the float atomics; compare two runs of one arm first)
    h = runner.hidden(D.ROWS_PER_REQ)
    hidden = dict(
        md5=hashlib.md5(h.view(torch.uint8).cpu().numpy().tobytes()).hexdigest(),
        finite=bool(torch.isfinite(h.float()).all()),
        rms=float(h.float().pow(2).mean().sqrt()),
    )
    save = os.environ.get("HARNESS_HIDDEN_SAVE", "")
    if save:  # the hidden states, to compare two arms
        torch.save(h.detach().cpu().clone(), f"{save}.rank{a.rank}.pt")
    summary = dict(
        rank=a.rank, target_ms_p50=pct(ms, 50), target_ms_p10=pct(ms, 10),
        target_ms_p90=pct(ms, 90), n=len(ms), md5=md5, prep_differs=bad, hidden=hidden,
        t_world=t_world, t_build=t_build, t_warm=t_warm, t_steps=t_steps,
        recv_mb=getattr(runner, "recv_mb", 0.0), scratch_mb=getattr(runner, "scratch_mb", 0.0),
        serve_rows=getattr(D, "SERVE_MAX_ROWS", 0), rot=rot,
    )  # fmt: skip
    every = [None] * a.tp
    dist.all_gather_object(every, summary)
    if a.rank == 0:
        print(f"harness: TP{D.TP} page {1 << D.WBLK_SH} ctx {a.ctx} pool {a.pool} steps "
              f"{a.warmup}+{a.steps} stamps {a.stamps or '-'} every {a.every}")  # fmt: skip
        print(f"harness: plan {plan_line()}")
        for s in every:
            print(
                f"harness rank {s['rank']}: target launch (its stamps) p50 {s['target_ms_p50'] * 1e3:.1f} us "
                f"p10 {s['target_ms_p10'] * 1e3:.1f} p90 {s['target_ms_p90'] * 1e3:.1f} (n {s['n']}); "
                f"elf target {','.join(x[:8] for x in s['md5']['target'])} draft "
                f"{','.join(x[:8] for x in s['md5']['draft'])}; prep {'OK' if not s['prep_differs'] else s['prep_differs']}; "
                f"hidden {s['hidden']['md5'][:8]} finite {s['hidden']['finite']} rms {s['hidden']['rms']:.3g}; "
                f"world {s['t_world']:.0f} s build {s['t_build']:.0f} s warm {s['t_warm']:.1f} s steps {s['t_steps']:.1f} s; "
                f"rows {s['serve_rows']} recv {s['recv_mb']:.1f} MB scratch {s['scratch_mb']:.1f} MB; "
                f"rot {s['rot']['mode']} -> {s['rot']['rot']} ({s['rot']['changes']} changes)"
            )  # fmt: skip
            if "classes" in s["rot"]:
                r_ = s["rot"]
                cls = "".join("-" if c is None else str(c) for c in r_["classes"])
                by = " ".join(
                    f"c{c}:n{n}/{m * 1e3:.1f}us" for c, (n, m) in r_["by_class"].items()
                )
                print(
                    f"harness rank {s['rank']} rot trace: flips {r_['flips']}; by class (n / target p50) {by}; classes {cls[:120]}"
                )
        if a.json:
            with open(a.json, "w") as f:
                json.dump(
                    dict(args=vars(a), plan=plan_line(), ranks=every), f, indent=1
                )
    dist.barrier()
    runner.close()
    dist.destroy_process_group()
    return 0


def main(argv=None):
    a = parse(argv)
    set_overrides(a)
    if a.dry_run:
        return dry_run(a)
    if a.smoke:
        return smoke(a)
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
