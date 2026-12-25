"""Check K2, the attention back fused into the FFN launch, stage by stage (torchrun, TP2 or TP4).

The serving builds: XO against a torch attention, X8B and the pushed wo_b partial against
wo_a / wo_b of K2's own XO / X8B, the output bit for bit against the FFN launch fed that
partial; the index-source and token-parallel (this rank's rows) K2 bit for bit against the K2
of the same keys; the window-only K2, which chunks the window's keys its own way, on the same
path (its XO within the XO bounds of the window's attention, then its X8B, partial and output
as above); then a graph replay. A TP2 K2 consumes the partials it sums: they are read from an
attn_dump build (``ATTN_DUMP``), whose outputs must equal the serving build's bit for bit."""

import argparse
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F
from check_ffn import (
    HIDDEN,
    bf16_ulps,
    cos,
    deq_fp8_block,
    finish,
    make_weights,
    mono_weights,
    mxfp8_qdq,
    rel,
    seam_inputs,
)

from sgl_amd_mono.deepseek_v41.spec import NUMERICS, SPEC

HEAD_DIM, NOPE, ROPE = 512, 448, 64
DATA, SCALE_BYTES, REC = 576, 8, 584
WINDOW, TOPK = 128, 512
O_RANK = 1024
SWA_BLOCK, COMP_BLOCK = 64, 128
SWA_PAGES, COMP_PAGES = 48, 32
POSITIONS = 4096
WIDTHS = SPEC.devices["gfx950"].widths
# the test hook: TP2 K2 builds that also leave the wo_b partials their TP sum consumed
ATTN_DUMP = "SGLANG_AMD_MONO_DSV41_ATTN_DUMP"


def page_bytes(block):
    """A V4 page: ``block`` data rows, then ``block`` scale rows, padded to 576 B."""
    return -(-block * REC // DATA) * DATA


def make_cache(pages, block, g, dev):
    """A paged V4 cache of random records: (raw bytes [pages, page bytes], nope f32, rope f32)."""
    nope = (torch.randn(pages, block, NOPE, generator=g, device=dev) * 64).clamp(
        -448, 448
    )
    nope = nope.to(torch.float8_e4m3fn)
    rope = torch.randn(pages, block, ROPE, generator=g, device=dev).to(torch.bfloat16)
    # 7 UE8M0 codes (a 64-value tile each) and a pad byte
    codes = torch.randint(
        118, 126, (pages, block, 7), generator=g, device=dev, dtype=torch.uint8
    )
    scales = torch.cat([codes, torch.zeros_like(codes[..., :1])], -1)
    raw = torch.zeros(pages, page_bytes(block), dtype=torch.uint8, device=dev)
    data = torch.cat([nope.view(torch.uint8), rope.view(torch.uint8)], -1)
    raw[:, : block * DATA] = data.reshape(pages, -1)
    raw[:, block * DATA : block * REC] = scales.reshape(pages, -1)
    k_nope = nope.float() * torch.exp2(codes.float() - 127).repeat_interleave(64, -1)
    keys = torch.cat([k_nope, rope.float()], -1).reshape(pages * block, HEAD_DIM)
    return raw, keys


def key_lists(M, g, dev, pad_rows=()):
    """Each token's window slots and top-k compressed slots (-1: an invalid one), and the K2 key table."""
    kt = torch.full((M, WINDOW + TOPK), -1, dtype=torch.int32, device="cpu")
    klen = torch.zeros(2 * M, dtype=torch.int32, device="cpu")
    lists = []
    for t in range(M):
        if t in pad_rows:
            lists.append(([], []))
            continue
        nswa = int(torch.randint(1, WINDOW + 1, (1,), generator=g))
        ntopk = int(torch.randint(0, TOPK + 1, (1,), generator=g))
        swa = torch.randperm(SWA_PAGES * SWA_BLOCK, generator=g)[:nswa].tolist()
        comp = torch.randperm(COMP_PAGES * COMP_BLOCK, generator=g)[:ntopk].tolist()
        if ntopk > 2:
            comp[ntopk // 2] = -1  # an invalid top-k slot reads the zero record, masked
        for k, c in enumerate(comp):
            kt[t, k] = -1 if c < 0 else c | -(2**31)
        for j, s in enumerate(swa):
            kt[t, ntopk + j] = s
        klen[t], klen[M + t] = ntopk + nswa, ntopk
        lists.append((swa, comp))
    return kt.to(dev), klen.to(dev), lists


def source_keys(M, lists, dev):
    """The key table's sources, as K1 and an index source's K2 read them: SWA slots
    (-1 on a pad row), window slots and lengths, top-k slots and lengths."""
    slot = torch.full((M,), -1, dtype=torch.int64)
    swa_idx = torch.full((M, WINDOW), -1, dtype=torch.int32)
    topk = torch.full((M, TOPK), -1, dtype=torch.int32)
    swa_lens = torch.zeros(M, dtype=torch.int32)
    topk_lens = torch.zeros(M, dtype=torch.int32)
    for t, (swa, comp) in enumerate(lists):
        if not swa:
            continue  # a pad row
        slot[t] = swa[0]
        swa_idx[t, : len(swa)] = torch.tensor(swa, dtype=torch.int32)
        topk[t, : len(comp)] = torch.tensor(comp, dtype=torch.int32)
        swa_lens[t], topk_lens[t] = len(swa), len(comp)
    keys = tuple(x.to(dev) for x in (swa_idx, swa_lens, topk, topk_lens))
    return slot.to(dev), keys


def window_only(M, lists, dev):
    """The key table of the same windows without top-k rows (a compress ratio 0 layer)."""
    kt = torch.full((M, WINDOW + TOPK), -1, dtype=torch.int32)
    klen = torch.zeros(2 * M, dtype=torch.int32)
    for t, (swa, _) in enumerate(lists):
        kt[t, : len(swa)] = torch.tensor(swa, dtype=torch.int32)
        klen[t] = len(swa)
    return kt.to(dev), klen.to(dev)


def attention_xo(q, swa_keys, comp_keys, lists, sink, pos, cos_sin):
    """[M, H * 512] XO as K2 computes it: attention with the sink, bf16 o, inverse GPT-J
    RoPE of dims 448.., bf16 (exact softmax: K2 rounds p and partials to bf16)."""
    M, H, _ = q.shape
    o = torch.zeros(M, H, HEAD_DIM, device=q.device)
    for t, (swa, comp) in enumerate(lists):
        rows = [comp_keys[c] for c in comp if c >= 0] + [swa_keys[s] for s in swa]
        if not rows:
            continue
        k = torch.stack(rows).bfloat16().float()
        s = (q[t].float() @ k.T) * HEAD_DIM**-0.5  # [H, keys]
        m = torch.maximum(s.amax(1), sink)
        p = torch.exp(s - m[:, None])
        o[t] = (p @ k) / (p.sum(1) + torch.exp(sink - m))[:, None]
    o = o.bfloat16().float()
    cs = cos_sin[pos]  # [M, 64]: 32 cos, then 32 sin
    c, sn = cs[:, None, :32], cs[:, None, 32:]
    e, od = o[..., NOPE::2], o[..., NOPE + 1 :: 2]
    r = torch.stack([e * c + od * sn, od * c - e * sn], -1).flatten(-2)
    return torch.cat([o[..., :NOPE], r], -1).reshape(M, H * HEAD_DIM).bfloat16().float()


def load_step(r, M, q, res, post, comb, pre, kt, klen):
    """A step's K1 outputs and key table into runner ``r``'s buffers, where K2 reads them."""
    r.q[:M] = q
    r.res_mid[:M], r.post_a[:M] = res, post
    r.comb_a[:M], r.pre_a[:M] = comb, pre
    r.kt[: M * (WINDOW + TOPK)] = kt.reshape(-1)
    r.klen[: 2 * M] = klen


def wo_a_ref(xo, wa, groups):
    """X8B's reference: wo_a ([groups, 1024, K] f32) of K2's own XO, bf16, then MXFP8."""
    ya = torch.einsum("tgk,grk->tgr", xo.view(xo.shape[0], groups, -1), wa)
    return mxfp8_qdq(ya.bfloat16().float().reshape(xo.shape[0], -1), "vllm")


def read_xo(scratch, layout, rows, cols):
    """K2's bf16 XO [rows, cols] in f32."""
    o = layout["xo"][0]
    return (
        scratch[o : o + rows * cols * 2].view(torch.bfloat16).view(rows, cols).float()
    )


def xo_close(xo, ref, live) -> bool:
    """XO within the check's bounds of ``ref``: the cosine over the live rows, and each one's."""
    row = F.cosine_similarity(xo[live], ref[live], dim=1)
    return (
        cos(xo[live], ref[live]) > NUMERICS.bound("k2.attn_out.cosine")
        and row.min().item() > 0.999
    )


def pushed_partials(runner, rows, tp):
    """[tp, rows, 5120] bf16: every rank's wo_b partial as the last K2 pushed it into this
    rank's ATTN region (bf16 pairs next to their tags, ``seam.attn_region_pair``). A K2
    whose TP sum consumes sentinel words (TP2) leaves them there only in an attn_dump
    build (``ATTN_DUMP``: ``main``'s ``dump`` runner)."""
    from sgl_amd_mono.deepseek_v41.gfx950.layer import (
        peer_half_bytes,
    )
    from sgl_amd_mono.deepseek_v41.gfx950.token_par import peer_offsets

    ep = int(runner.epoch[0].item()) - 1  # the K2 launch's epoch (run_ffn moved it on)
    base = (ep & 1) * peer_half_bytes(tp) + peer_offsets(rows, tp)["attn"]
    words = runner.peer.bytes[base : base + tp * rows * HIDDEN // 2 * 8].view(
        torch.int32
    )
    return (
        words.view(tp, rows, HIDDEN // 2, 2)[..., 0].contiguous().view(torch.bfloat16)
    )


def mx_region(scratch, layout, name, rows, cols):
    """A scratch region of MXFP8 rows (e4m3 words, then an i32 E8M0 code a 32) dequantized."""
    qo, so = layout[name][0], layout[name + "s"][0]
    q = (
        scratch[qo : qo + rows * cols]
        .view(torch.float8_e4m3fn)
        .view(rows, cols)
        .float()
    )
    code = scratch[so : so + rows * cols // 32 * 4].view(torch.int32).view(rows, -1)
    return (q.view(rows, -1, 32) * torch.exp2(code.float() - 127)[..., None]).view(
        rows, cols
    )


def k2_timeline(M, tl) -> str:
    """Every mark K2 passed (the back's 0 .., the FFN's 16 ..) in median order, in µs."""
    marks = [k for k in range(28) if bool((tl[:, k] != 0).all())]
    t0 = tl[:, marks[0]].min()
    rel = (tl[:, marks] - t0).double() / 100.0  # 100 MHz ticks
    order = sorted(range(len(marks)), key=lambda i: rel[:, i].median().item())
    last = int(tl[:, 27].argmax()) if 27 in marks else 0
    lines = [f"M={M} K2 timeline (median CTA / last CTA / CTA {last}), us:"]
    for i in order:
        lines.append(
            f"  mark {marks[i]:2d} {rel[:, i].median().item():8.2f}"
            f" {rel[:, i].max().item():8.2f} {rel[last, i].item():8.2f}"
        )
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replays", type=int, default=200)
    ap.add_argument(
        "--timeline", action="store_true", help="print each width's stage timeline"
    )
    ap.add_argument("--widths", default="", help="comma-separated widths to run")
    # K2 reads wo_b in aiter's (16, 16) preshuffle: aiter's own shuffle (as SGLang's MXFP8
    # aiter route leaves it), else the copy the spec makes of a row-major checkpoint's
    # (``preshuffle``); the references keep row-major
    ap.add_argument("--shuffled", action="store_true")
    args = ap.parse_args()
    rank, tp = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl")
    cpu = dist.new_group(backend="gloo")
    from sgl_amd_mono.deepseek_v41.gfx950.attention.plan import (
        Dims,
    )
    from sgl_amd_mono.deepseek_v41.gfx950.layer import (
        scratch_layout,
    )
    from sgl_amd_mono.deepseek_v41.gfx950.runner import (
        DSV41MonoRunner,
        K2Weights,
        preshuffle,
    )
    from sgl_amd_mono.deepseek_v41.gfx950.token_par import token_par

    d = Dims(tp)
    w, _, _ = make_weights(tp, rank, dev)
    mw = mono_weights(w)
    mw.check(tp)
    if args.timeline:  # the runner builds its launches with stage marks
        os.environ["SGLANG_AMD_MONO_TIMELINE"] = "1"
    # the serving builds, whatever the caller's environment holds
    os.environ.pop(ATTN_DUMP, None)
    runner = DSV41MonoRunner(tp, rank, cpu, dev)
    # a TP2 K2 sums its wo_b partials as sentinel words it consumes: a second runner's
    # attn_dump builds also leave them in the tagged ATTN region (``pushed_partials``)
    dump = None
    if tp == 2:
        os.environ[ATTN_DUMP] = "1"
        dump = DSV41MonoRunner(tp, rank, cpu, dev)
        del os.environ[ATTN_DUMP]

    # the KV caches are alike on every rank; the heads, wo_a and wo_b are this rank's
    gc = torch.Generator(device=dev).manual_seed(5)
    swa_raw, swa_keys = make_cache(SWA_PAGES, SWA_BLOCK, gc, dev)
    comp_raw, comp_keys = make_cache(COMP_PAGES, COMP_BLOCK, gc, dev)
    gr = torch.Generator(device=dev).manual_seed(77 + rank)
    o_rows = d.groups * O_RANK

    def e8m0(*shape):
        return torch.randint(
            118, 124, shape, generator=gr, device=dev, dtype=torch.uint8
        )

    woa = (torch.randn(o_rows, d.group_k, generator=gr, device=dev) * 4).clamp(
        -448, 448
    )
    wob = (torch.randn(HIDDEN, o_rows, generator=gr, device=dev) * 4).clamp(-448, 448)
    woa = (woa.to(torch.float8_e4m3fn), e8m0(o_rows // 32, d.group_k // 32))
    wob = (wob.to(torch.float8_e4m3fn), e8m0(HIDDEN // 32, o_rows // 32))
    freqs = torch.outer(
        torch.arange(POSITIONS, device=dev).float(),
        1.0 / 10000 ** (torch.arange(32, device=dev).float() / 32),
    )
    cos_sin = torch.cat([freqs.cos(), freqs.sin()], -1).contiguous()
    sink = torch.randn(d.heads, generator=gr, device=dev)
    if args.shuffled:
        from aiter.ops.shuffle import shuffle_weight

        wob_k = shuffle_weight(wob[0], (16, 16))
    else:
        wob_k = preshuffle(wob[0])
    aw = K2Weights(
        woa=woa[0], woa_s=woa[1], wob=wob_k, wob_s=wob[1], sink=sink, cos_sin=cos_sin
    )
    aw.check(d)
    wa = deq_fp8_block(*woa).reshape(d.groups, O_RANK, -1)
    wb = deq_fp8_block(*wob)

    def consumed(k1_out, pos, kt, klen, comp, outs):
        """Every rank's wo_b partial the step's K2 summed ([tp, M, 5120] bf16), and whether
        the attn_dump build's outputs of the step equal the serving build's ``outs`` (None
        at TP4, whose serving K2 leaves its pushes readable: run right after that K2)."""
        M = k1_out[0]
        if dump is None:
            return pushed_partials(runner, M, tp), None
        load_step(dump, *k1_out, kt, klen)
        got = dump.k2(aw, mw, M, pos, swa_raw, SWA_BLOCK, comp, COMP_BLOCK)
        torch.cuda.synchronize()
        same = all(torch.equal(a, b) for a, b in zip(got, outs))
        return pushed_partials(dump, M, tp), same

    fails, steps = [], []
    widths = tuple(int(w) for w in args.widths.split(",")) if args.widths else WIDTHS
    for M in widths:
        # alike on every rank: the step's metadata
        gk = torch.Generator().manual_seed(1000 + M)
        pad = (M - 1,) if M >= 6 else ()
        kt, klen, lists = key_lists(M, gk, dev, pad_rows=pad)
        pos = torch.randint(0, POSITIONS, (M,), generator=gk).to(dev)
        _, res, post, comb, pre = seam_inputs(M, tp, rank, dev)
        q = (
            torch.randn(M, d.heads, HEAD_DIM, generator=gr, device=dev) * 0.05
        ).bfloat16()
        k1_out = (M, q, res, post, comb, pre)
        load_step(runner, *k1_out, kt, klen)
        outs = runner.k2(aw, mw, M, pos, swa_raw, SWA_BLOCK, comp_raw, COMP_BLOCK)
        out, res_o, post_o, comb_o, pre_o = outs
        torch.cuda.synchronize()
        if args.timeline:
            for _ in range(5):
                runner.k2(aw, mw, M, pos, swa_raw, SWA_BLOCK, comp_raw, COMP_BLOCK)
            torch.cuda.synchronize()
            if rank == 0:
                print(k2_timeline(M, runner.timeline(M).cpu()), flush=True)
        lay, sc = scratch_layout(M, tp, **runner.route_at(M)), runner.scratch(M)
        live = torch.tensor([t not in pad for t in range(M)], device=dev)
        # XO: the attention, combine and inverse RoPE
        o = lay["xo"][0]
        xo = sc[o : o + M * d.q_rows * 2].view(torch.bfloat16).view(M, d.q_rows).float()
        xo_ref = attention_xo(q, swa_keys, comp_keys, lists, sink, pos, cos_sin)
        row_cos = F.cosine_similarity(xo[live], xo_ref[live], dim=1)
        # X8B: wo_a of K2's own XO
        x8b = mx_region(sc, lay, "x8b", M, o_rows)
        x8b_ref = wo_a_ref(xo, wa, d.groups)
        # wo_b: the partial K2 pushed (before the FFN launch below overwrites the region)
        pushed, dump_same = consumed(k1_out, pos, kt, klen, comp_raw, outs)
        own = pushed[rank]
        part_ref = (x8b @ wb.T).bfloat16()
        part_ulps, part_share = bf16_ulps(own[live], part_ref[live])
        gathered = [torch.empty_like(own) for _ in range(tp)]
        dist.all_gather(gathered, own.contiguous())
        # the output: bit for bit the FFN launch fed K2's own partial
        ref = runner.ffn(mw, own.contiguous(), res, post, comb, pre)
        same = all(torch.equal(a, b) for a, b in zip(ref, outs))
        checks = {
            "finite": all(
                torch.isfinite(x).all().item()
                for x in (out, res_o, post_o, comb_o, pre_o)
            ),
            # bf16 p / partials against an exact softmax, then MXFP8 rounding flips: ~1% rel
            "xo": cos(xo[live], xo_ref[live]) > NUMERICS.bound("k2.attn_out.cosine")
            and row_cos.min().item() > 0.999,
            "pad rows read nothing": bool((xo[~live] == 0).all()),
            "x8b": rel(x8b, x8b_ref) < NUMERICS.bound("k2.wo_a.rel"),
            # the GEMV's summation order: few elements apart (a near-cancelling sum by more ulps)
            "wo_b partial": rel(own[live], part_ref[live])
            < NUMERICS.bound("k2.wo_b.rel")
            and part_share <= 0.02,
            "pushes arrive": all(
                torch.equal(g, pushed[src]) for src, g in enumerate(gathered)
            ),
            "ffn stages": same,
        }
        if dump_same is not None:
            # the attn_dump build adds the consumed partials' stores, nothing else
            checks["attn_dump build"] = dump_same
        # an index source's K2 builds the table from K1's slots and top-k: same table and outputs
        slot, keys = source_keys(M, lists, dev)
        runner.kt.fill_(-7)
        runner.klen.fill_(-7)
        got = runner.k2(
            aw, mw, M, pos, swa_raw, SWA_BLOCK, comp_raw, COMP_BLOCK,
            slot=slot, keys=keys, index=True,
        )  # fmt: skip
        torch.cuda.synchronize()
        checks["index source"] = (
            all(torch.equal(a, b) for a, b in zip(got, outs))
            and torch.equal(runner.kt[: M * (WINDOW + TOPK)], kt.reshape(-1))
            and torch.equal(runner.klen[: 2 * M], klen)
        )
        # a window-only K2 (no compressed cache) and the full K2 on a window-keys-only table.
        # The window-only build chunks the keys its own way (two 96-key chunks), so its bf16
        # partials round apart from the full build's: both builds' XO within the XO bounds of
        # the window's attention, pad rows zero. Downstream of XO the builds run the same
        # wo_a, wo_b and FFN stages, so the window-only build's go the main build's path with
        # its bounds: X8B within k2.wo_a.rel of wo_a of its own XO, the wo_b partial within
        # k2.wo_b.rel (at most 2% of the elements apart) of wo_b of its own X8B, the output
        # bit for bit the FFN launch fed that partial.
        kt0, klen0 = window_only(M, lists, dev)
        pair, win_xo = [], []
        for comp in (comp_raw, None):
            runner.kt[: M * (WINDOW + TOPK)] = kt0.reshape(-1)
            runner.klen[: 2 * M] = klen0
            pair.append(runner.k2(aw, mw, M, pos, swa_raw, SWA_BLOCK, comp, COMP_BLOCK))
            torch.cuda.synchronize()
            win_xo.append(read_xo(sc, lay, M, d.q_rows))
        win_same = all(torch.equal(a, b) for a, b in zip(*pair))
        win_lists = [(swa, []) for swa, _ in lists]
        win_ref = attention_xo(q, swa_keys, comp_keys, win_lists, sink, pos, cos_sin)
        checks["window only"] = (
            all(xo_close(x, win_ref, live) for x in win_xo)
            and all(bool((x[~live] == 0).all()) for x in win_xo)
            and all(torch.isfinite(t).all().item() for p in pair for t in p)
        )
        # the window-only launch ran last: its X8B is in the scratch, its pushes in the region
        win_x8b = mx_region(sc, lay, "x8b", M, o_rows)
        win_x8b_ref = wo_a_ref(win_xo[1], wa, d.groups)
        win_pushed, win_dump_same = consumed(k1_out, pos, kt0, klen0, None, pair[1])
        win_own = win_pushed[rank]
        win_part_ref = (win_x8b @ wb.T).bfloat16()
        _, win_share = bf16_ulps(win_own[live], win_part_ref[live])
        win_ffn = runner.ffn(mw, win_own.contiguous(), res, post, comb, pre)
        checks["window only x8b"] = rel(win_x8b, win_x8b_ref) < NUMERICS.bound(
            "k2.wo_a.rel"
        )
        checks["window only wo_b partial"] = (
            rel(win_own[live], win_part_ref[live]) < NUMERICS.bound("k2.wo_b.rel")
            and win_share <= 0.02
        )
        checks["window only ffn stages"] = all(
            torch.equal(a, b) for a, b in zip(win_ffn, pair[1])
        )
        if win_dump_same is not None:
            checks["window only attn_dump build"] = win_dump_same
        if token_par(M, tp):
            # token parallel: this rank's rows of every output, bit for bit
            n = M // tp
            mine = slice(rank * n, (rank + 1) * n)
            for index in (False, True):
                runner.kt[: M * (WINDOW + TOPK)] = kt.reshape(-1)
                runner.klen[: 2 * M] = klen
                extra = dict(slot=slot, keys=keys, index=True) if index else {}
                tpo = runner.k2(
                    aw, mw, M, pos, swa_raw, SWA_BLOCK, comp_raw, COMP_BLOCK,
                    tok_par=True, **extra,
                )  # fmt: skip
                torch.cuda.synchronize()
                checks[f"token parallel{' index' if index else ''}"] = all(
                    torch.equal(a[mine], b[mine]) for a, b in zip(tpo, outs)
                )
        ref0 = out.clone()
        dist.broadcast(ref0, 0)
        checks["ranks agree"] = torch.equal(ref0, out)
        bad = [k for k, v in checks.items() if not v]
        if rank == 0:
            print(
                f"M={M:2d} {'PASS' if not bad else 'FAIL ' + ','.join(bad)} | "
                f"xo cos {cos(xo[live], xo_ref[live]):.6f} rel {rel(xo[live], xo_ref[live]):.4f} "
                f"min-row {row_cos.min().item():.5f} | x8b rel {rel(x8b, x8b_ref):.5f} | "
                f"wo_b partial rel {rel(own[live], part_ref[live]):.2e}, {100 * part_share:.3f}% differ "
                f"(max {part_ulps:.0f} ulp) | "
                f"ffn stages bit for bit {same} | window only bit for bit {win_same}, "
                f"xo cos {cos(win_xo[1][live], win_ref[live]):.6f}, "
                f"x8b rel {rel(win_x8b, win_x8b_ref):.5f}, wo_b partial rel "
                f"{rel(win_own[live], win_part_ref[live]):.2e} ({100 * win_share:.3f}% differ)",
                flush=True,
            )
        fails += [f"M={M} {k}" for k in bad]
        steps.append(
            (M, pos, kt, klen, q, res, post, comb, pre, False, runner._outs(M, res))
        )
        steps.append(
            (
                M,
                pos,
                (slot, keys),
                None,
                q,
                res,
                post,
                comb,
                pre,
                False,
                runner._outs(M, res),
            )
        )
        if token_par(M, tp):
            steps.append(
                (M, pos, kt, klen, q, res, post, comb, pre, True, runner._outs(M, res))
            )

    # the hand-offs under replay: every width's K2 in one graph, bit for bit against eager
    def run_all():
        for M, pos, kt, klen, q, res, post, comb, pre, tok_par, outs in steps:
            runner.q[:M].copy_(q)
            runner.res_mid[:M].copy_(res)
            runner.post_a[:M].copy_(post)
            runner.comb_a[:M].copy_(comb)
            runner.pre_a[:M].copy_(pre)
            if klen is None:  # an index source's K2: it builds the table
                slot, keys = kt
                runner.k2(
                    aw, mw, M, pos, swa_raw, SWA_BLOCK, comp_raw, COMP_BLOCK,
                    outs=outs, slot=slot, keys=keys, index=True,
                )  # fmt: skip
                continue
            runner.kt[: M * (WINDOW + TOPK)].copy_(kt.reshape(-1))
            runner.klen[: 2 * M].copy_(klen)
            runner.k2(
                aw, mw, M, pos, swa_raw, SWA_BLOCK, comp_raw, COMP_BLOCK, outs=outs,
                tok_par=tok_par,
            )  # fmt: skip

    # token-parallel steps write only their rows; a sentinel elsewhere, as NaN never compares equal
    sentinel = -3.25
    for st in steps:
        if st[9]:
            for t in st[-1]:
                t.fill_(sentinel)
    run_all()
    torch.cuda.synchronize()
    eager = [t.clone() for s in steps for t in s[-1]]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_all()
    bad_replays = 0
    for i in range(args.replays):
        graph.replay()
        if i % 50 == 49 or i == args.replays - 1:
            torch.cuda.synchronize()
            got = [t for s in steps for t in s[-1]]
            bad_replays += sum(not torch.equal(a, b) for a, b in zip(got, eager))
    for M, *_, tok_par, outs in steps:
        if tok_par:
            others = torch.ones(M, dtype=torch.bool, device=dev)
            others[rank * (M // tp) : (rank + 1) * (M // tp)] = False
            if any((t[others].float() != sentinel).any().item() for t in outs):
                fails.append(f"M={M} token parallel wrote another rank's rows")
    if rank == 0:
        print(f"replay check: {args.replays} replays of widths {widths} in one graph: "
              f"{bad_replays} mismatching checks", flush=True)  # fmt: skip
    if bad_replays:
        fails.append("replay")
    finish(fails, dev)


if __name__ == "__main__":
    main()
