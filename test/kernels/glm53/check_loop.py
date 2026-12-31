# SPDX-License-Identifier: Apache-2.0
"""The two-bank layer launch (``Glm53Build.window``, GLM-5.4's second pass over a looped
layer) on random weights under torchrun (TP 4 or 8):
``torchrun --nproc-per-node 4 test/kernels/glm53/check_loop.py --rows 4,8,12``.

1. Bitwise: its output rows and the cache rows it writes equal those of the single-bank
   launch built for 2048 + 128 keys, on one cache that holds both banks, for rows past
   2048 keys (the same keys in the same split tiles). Some of the first pass's slots
   carry the id of a row the launch appends to its own bank: they must be read from the
   first pass's cache. The launch leaves that cache alone.
2. Against f32: with zero experts its update is the attention's, compared with an f32
   attention over both banks on short, mixed and padded rows; the bound is 1.5 times the
   distance of the single-bank launch from its own f32 reference on the same rows.
3. The rows' own rotary factors (``Glm53Build.rope_rows``) in place of the table give the
   same rows, caches and top-k bitwise, on an indexer launch and a two-bank one; factors
   of the next position do not.
4. Faults: a changed input must fail check 1 (its own row's key dropped, the banks' caches
   exchanged, one window key moved) or check 2 (no window, the window's count one page
   short, the caches exchanged)."""

import argparse
import os
import sys

import msgspec
import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_layer as cl  # noqa: E402

from sgl_amd_mono.glm53.gfx950 import runner  # noqa: E402
from sgl_amd_mono.glm53.gfx950.config import (  # noqa: E402
    EPS,
    HIDDEN,
    KV_LORA,
    NOPE_DIM,
    PE_DIM,
    Q_LORA,
    V_DIM,
)

ALL_KEYS = cl.TOPK + cl.WINDOW


def unshuffle(w: torch.Tensor) -> torch.Tensor:
    """Row-major values of an FP8 matrix in AITER's (16, 16) layout."""
    from aiter.ops.shuffle import shuffle_weight

    n, k = w.shape
    out = w.reshape(n // 16, k // 16, 16, 16).permute(0, 2, 1, 3).reshape(n, k)
    back = shuffle_weight(out.contiguous(), (16, 16)).view(torch.uint8)
    assert torch.equal(back.view(-1), w.contiguous().view(torch.uint8).view(-1))
    return out


def unpack(w: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """Row-major values of ``packing.pack_fp8``'s output."""
    from sgl_amd_mono.glm53.gfx950.packing import pack_fp8

    t = w.view(n // 16, k // 64, 4, 16, 2, 8).permute(0, 3, 1, 4, 2, 5)
    t = t.reshape(n, k).contiguous().view(torch.float8_e4m3fn)
    assert torch.equal(pack_fp8(t), w)
    return t


def scaled(values: torch.Tensor, scales: torch.Tensor, rows=128, cols=128):
    n, k = values.shape
    s = scales.repeat_interleave(rows, 0)[:n].repeat_interleave(cols, 1)[:, :k]
    return values.float() * s


def rms(x: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS) * gamma.float()


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)


def reference(model, i: int, h, tables, positions: list, heads: int, group):
    """The f32 attention update of launch ``i`` from ``h`` and the caches the launch left
    (its own rows written), over every key a row's tables name; pad rows 0."""
    w, c = model.weights[i], model.caches[i]
    x = rms(h.float(), w.g_in)
    qkv = x @ scaled(unshuffle(w.w_qkv_a), w.s_qkv_a).T
    q = rms(qkv[:, :Q_LORA], w.g_q) @ scaled(unshuffle(w.w_q_b), w.s_q_b).T
    q = q.view(-1, heads, NOPE_DIM + PE_DIM)
    uk = scaled(unpack(w.w_uk, heads * KV_LORA, NOPE_DIM), w.s_uk, 128, 64)
    uv = scaled(unpack(w.w_uv, heads * V_DIM, KV_LORA), w.s_uv)
    uk, uv = uk.view(heads, KV_LORA, NOPE_DIM), uv.view(heads, V_DIM, KV_LORA)
    w_o = scaled(unshuffle(w.w_o), w.s_o)
    ptr = tables.indptr.tolist()
    out = torch.zeros(len(positions), HIDDEN, device=h.device)
    for s, p in enumerate(positions):
        if p is None:
            continue
        top = tables.topk[ptr[s] : ptr[s + 1]].long()
        keys = (c.kv if c.prefix is None else c.prefix)[top].float()
        if c.prefix is not None:
            row = tables.window[s]
            keys = torch.cat((keys, c.kv[row[: int(row[-1])].long()].float()))
        q_pe = rotate(q[s, :, NOPE_DIM:], model.cos[p].float(), model.sin[p].float())
        q_lat = torch.einsum("hkn,hn->hk", uk, q[s, :, :NOPE_DIM])
        score = q_lat @ keys[:, :KV_LORA].T + q_pe @ keys[:, KV_LORA:].T
        prob = torch.softmax(score * (NOPE_DIM + PE_DIM) ** -0.5, -1)
        v = torch.einsum("hvk,hk->hv", uv, prob @ keys[:, :KV_LORA])
        out[s] = w_o @ v.flatten()
    return cl._sum_ranks(out, group)


def run(model, i: int, h, tables, caches=None):
    """Launch ``i`` alone on ``h``; its live rows."""
    model.step_tables.topk.copy_(model.topk0)
    out = model.ops[i].launch(
        h, caches or model.caches[i], model.cos, model.sin, tables
    )
    for rt in model.runtimes.values():
        rt.advance_step()
    torch.cuda.synchronize()
    return out.clone()


def rel(a, b, live) -> float:
    d = (a - b)[live].norm(dim=-1) / b[live].norm(dim=-1)
    return float(d.max())


def agree(ok: bool, group) -> bool:
    got = [None] * dist.get_world_size(group)
    dist.all_gather_object(got, bool(ok), group=group)
    return all(got)


def bitwise(rows: int, args, rank, tp, group, device) -> bool:
    starts = [8447, 5000, 9000, 6000]
    positions = [starts[s // 4] + s % 4 for s in range(rows)]
    requests = [s // 4 for s in range(rows)]
    model = cl.Model(["loop"], positions, requests, rank, tp, group, device, args)
    base, cache, h = model.loop_tables, model.caches[0], model.h
    # the first pass's keys 7 and 900 of every row carry the ids of this step's own rows
    top = model.topk0.clone()
    for s in range(rows):
        top[s * cl.TOPK + 7] = int(base.slots[s])
        top[s * cl.TOPK + 900] = int(base.slots[(s + 1) % rows])
    model.topk0 = top
    n = cache.prefix.shape[0]
    fresh = cache.kv.clone()
    prefix0 = cache.prefix.clone()

    def two_banks(tables=base, caches=cache):
        cache.kv.copy_(fresh)
        out = run(model, 0, h, tables, caches)
        return out, cache.kv[base.slots].clone()

    out, wrote = two_banks()
    untouched = torch.equal(cache.prefix.view(torch.uint8), prefix0.view(torch.uint8))
    changed = (cache.kv.view(torch.uint8) != fresh.view(torch.uint8)).any(-1)
    only_rows = set(changed.nonzero().flatten().tolist()) <= set(base.slots.tolist())

    # one cache with the first pass's rows, then the second's, and one key list
    window = base.window
    keys = torch.cat(
        [
            torch.cat(
                (top[s * cl.TOPK : (s + 1) * cl.TOPK], window[s, : cl.WINDOW] + n)
            )
            for s in range(rows)
        ]
        + [top[-1:]]
    )
    joined = msgspec.structs.replace(
        model.step_tables,
        slots=base.slots + n,
        indptr=torch.arange(rows + 1, dtype=torch.int32, device=device) * ALL_KEYS,
        topk=keys,
    )
    stock_topk, runner.TOPK = runner.TOPK, ALL_KEYS
    try:
        key = msgspec.structs.replace(model.runtimes["loop"].key, window=0)
        rt = runner.Glm53Runtime(key, rank, group, device)
        rt.set_deadline(args.deadline)
        op = runner.Glm53LayerOp(rt, model.weights[0], 0)
        both = torch.cat((prefix0, fresh))
        want = op.launch(h, runner.Glm53Caches(kv=both), model.cos, model.sin, joined)
        torch.cuda.synchronize()
        want, want_rows = want.clone(), both[base.slots + n].clone()
        clean = all(int(rt.epoch[i]) == 0 for i in cl_errors())
        rt.close()
    finally:
        runner.TOPK = stock_topk

    def same(o, r):
        return torch.equal(o, want) and torch.equal(
            r.view(torch.uint8), want_rows.view(torch.uint8)
        )

    equal = same(out, wrote)
    dropped, moved = window.clone(), window.clone()
    dropped[:, 0] = window[:, 1]
    moved[:, 60] = window[:, 61]
    swapped = msgspec.structs.replace(cache, prefix=cache.kv)
    faults = {
        "own row's key dropped": two_banks(
            msgspec.structs.replace(base, window=dropped)
        ),
        "one window key moved": two_banks(msgspec.structs.replace(base, window=moved)),
        "first pass read from the second's cache": two_banks(caches=swapped),
    }
    caught = {k: not same(*v) for k, v in faults.items()}
    clean = clean and model.errors() == 0
    ok = equal and untouched and only_rows and clean and all(caught.values())
    if rank == 0:
        print(
            f"BITWISE rows={rows} equal={equal} first_pass_untouched={untouched} "
            f"writes_only_its_rows={only_rows} clean={clean} faults_caught={caught}",
            flush=True,
        )
    model.close()
    return agree(ok, group)


def rope_rows(rows: int, args, rank, tp, group, device) -> bool:
    """An indexer launch and a two-bank one with a row's own rotary factors."""
    starts = [8447, 300, 2047, 5000]
    positions = [starts[s // 4] + s % 4 for s in range(rows)]
    requests = [s // 4 for s in range(rows)]
    kinds = ["index", "loop"]
    model = cl.Model(kinds, positions, requests, rank, tp, group, device, args)
    at = torch.tensor(positions, device=device)
    tables = {"index": model.step_tables, "loop": model.loop_tables}
    ok = {}
    for i, kind in enumerate(kinds):
        c, st = model.caches[i], tables[kind]
        fresh = [t.clone() for t in (c.kv, c.idx) if t is not None]

        def launch(op, cos, sin):
            for t, f in zip((c.kv, c.idx) if kind == "index" else (c.kv,), fresh):
                t.copy_(f)
            model.step_tables.topk.copy_(model.topk0)
            out = op.launch(model.h, c, cos, sin, st)
            op.rt.advance_step()
            torch.cuda.synchronize()
            got = [out, c.kv[st.slots], model.step_tables.topk]
            if kind == "index":
                got.append(c.idx)
            return [t.contiguous().view(torch.uint8).clone() for t in got]

        def same(a, b):
            return all(torch.equal(x, y) for x, y in zip(a, b))

        want = launch(model.ops[i], model.cos, model.sin)
        key = msgspec.structs.replace(model.runtimes[kind].key, rope_rows=True)
        rt = runner.Glm53Runtime(key, rank, group, device)
        rt.set_deadline(args.deadline)
        op = runner.Glm53LayerOp(rt, model.weights[i], 0)
        good = same(launch(op, model.cos[at], model.sin[at]), want)
        bad = same(launch(op, model.cos[at + 1], model.sin[at + 1]), want)
        clean = all(int(rt.epoch[w]) == 0 for w in cl_errors())
        ok[kind] = good and not bad and clean
        rt.close()
    if rank == 0:
        print(f"ROPE_ROWS rows={rows} ok={ok}", flush=True)
    model.close()
    return agree(all(ok.values()), group)


def cl_errors():
    from sgl_amd_mono.common import guard

    return guard.ERROR_WORDS


def against_f32(
    rows: int, name: str, positions, requests, args, rank, tp, group, device
):
    """The two-bank launch's and the single-bank launch's distance from f32."""
    kinds = ["loop", "shared"]
    model = cl.Model(kinds, positions, requests, rank, tp, group, device, args)
    heads = cl.GLM5_GLOBAL_HEADS // tp
    for w in model.weights:  # the MoE adds nothing: the update is the attention's
        w.w_ug.zero_()
        w.w_dn.zero_()
    live = [p is not None for p in positions]
    live = torch.tensor(live, device=device)
    h = (model.h.float() / 64).bfloat16()  # its rounding hides less of the update
    tables = {"loop": model.loop_tables, "shared": model.step_tables}
    got, want = {}, {}
    for i, k in enumerate(kinds):
        got[k] = run(model, i, h, tables[k]).float() - h.float()
        want[k] = reference(model, i, h, tables[k], positions, heads, group)
    err = {k: rel(got[k], want[k], live) for k in kinds}
    bound = 1.5 * err["shared"]
    loop, c = model.loop_tables, model.caches[0]
    none, short = loop.window.clone(), loop.window.clone()
    none[:, -1] = 0
    short[:, -1] = (short[:, -1] - cl.PAGE).clamp(min=0)
    swapped = msgspec.structs.replace(c, prefix=c.kv, kv=c.prefix)
    faults = {
        "no window": run(model, 0, h, msgspec.structs.replace(loop, window=none)),
        "a page short": run(model, 0, h, msgspec.structs.replace(loop, window=short)),
        "caches exchanged": run(model, 0, h, loop, swapped),
    }
    faults = {
        k: rel(v.float() - h.float(), want["loop"], live) for k, v in faults.items()
    }
    clean = model.errors() == 0
    ok = clean and err["loop"] <= bound and all(v > bound for v in faults.values())
    if rank == 0:
        f = {k: round(v, 4) for k, v in faults.items()}
        print(
            f"F32 rows={rows} {name} ok={ok} two_banks={err['loop']:.4f} "
            f"one_bank={err['shared']:.4f} bound={bound:.4f} clean={clean} faults={f}",
            flush=True,
        )
    model.close()
    return agree(ok, group)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="4,8,12")
    ap.add_argument("--kv", choices=("bf16", "fp8"), default="fp8")
    ap.add_argument("--deadline", type=float, default=60.0)
    ap.add_argument("--mxfp4", action="store_true")
    ap.add_argument("--native-fp4", action="store_true")
    ap.add_argument("--mxfp8", action="store_true")
    args = ap.parse_args()
    rank, tp = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.device("cuda", torch.cuda.current_device())
    dist.init_process_group("gloo")
    group = dist.new_group(backend="gloo")
    ok = True
    for rows in map(int, args.rows.split(",")):
        at = (rank, tp, group, device)
        ok &= bitwise(rows, args, *at)
        ok &= rope_rows(rows, args, *at)
        starts = [2300, 60, 1500, 127]
        chain = [starts[s // 4] + s % 4 for s in range(rows)]
        reqs = [s // 4 for s in range(rows)]
        ok &= against_f32(rows, "short", chain, reqs, args, *at)
        pads = ([8447, None, 300, None] * 3)[:rows]
        ok &= against_f32(rows, "padded", pads, list(range(rows)), args, *at)
    if rank == 0:
        print(f"CHECK_LOOP {'pass' if ok else 'FAIL'}", flush=True)
    dist.destroy_process_group()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
