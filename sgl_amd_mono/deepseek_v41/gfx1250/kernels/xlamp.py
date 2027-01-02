# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa
# fmt: off
"""(x1lamp, xlamp) Lamport-format payload for the two c1 TP exchanges (TP1: attention.tp3_push / tp3_sum_l, TP2:
moe.push_row / recv_owner_sl). Default off; one-pass widths of at most RPG = 6 rows (target TR 6, draft TRD 5).

Format. A pushed 8 B unit is two bf16-pair words {w0, w1}, no tag word (the tagged form is {w0, tag, w1, tag} in 16 B).
The word 0 means "not written yet". The sender maps a real word 0 (two +0.0) to ESC (-1) and a real word ESC (two -NaN
with every payload bit set) to NAN2 (two -NaN), so a sent word is never 0. The reader maps ESC back to 0. Every word
whose two halves are not both 0xFFFF arrives bit for bit, so the sums are the same bits as the tagged form's.
A reader checks each word it uses for != 0: a store torn into its 4 B words cannot pass a half-written unit.

Layout. 8 B units in each (region, source) slot of the receive half, at its start or, where wider steps share the buffer,
in its last rows.XLW words (unit0): TP1 unit b * lstr(TR) + tt (owner b, thread tt < TPG2; lstr rounds TPG2 up to 16 units, so every owner's
units fill 128 B lines of its own), TP2 unit (r * NRC + s) * 32 + lane (one routed CTA's 256 B, two lines).

Reset. The receive words must be 0 before each use. The buffer is zeroed at allocation (PeerBuffer: hipMemset) and by
tp_epoch_begin's clear pass. After a use, the reader sets its own units back to 0 (reset below): owner b clears the TP1
units it read (from the TP - 1 peers) and the TP2 units it read (from all TP sources) of layer L - 1 right after its TP1
pushes of layer L (in the TP1 flight), and those of the segment's last layer right after that layer's attention post.
The clear stores are SCOPE_SYS (a dirty line in this GPU's cache could be written back over a later peer push). They
are drained by the FFN post's s_wait_storecnt 0 before its pflag (every main wave), and any next write to those units
(layer L + 1 on any rank) is causally behind this rank's pflags of layer L. So the two layer-parity regions are enough:
no third region is needed.
"""
from __future__ import annotations

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import range_constexpr

from sgl_amd_mono.deepseek_v41.gfx1250.kernels import device as hx
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import dims as D
from sgl_amd_mono.deepseek_v41.gfx1250.kernels.rows import TPDW, TPTG, XLW

I32, I64 = fx.Int32, fx.Int64

ESC = -1                  # the word sent for a real 0 word (0xFFFFFFFF)
NAN2 = -4128832           # 0xFFC0FFC0: the word sent for a real ESC word (two -NaN, still two NaNs)
NOWN = 160                # the TP1 owners (attention.NOWN)
NRC = 40                  # the routed CTAs a row (moe.NRC)
LINE_UNITS = 16           # 8 B units a 128 B line
MAX_ROWS = 6              # widths the format serves (moe.RPG: one push pass, recv_owner_s, no union down)
SITE_TP1, SITE_TP2 = 1, 2


# ---------------------------------------------------------------- geometry (plain python)
def tpg2(TR):
    """TP1 pushing threads an owner (attention._tp3_geom): ((TR x 16 words) + 1) // 2."""
    return (TR * 16 + 1) // 2


def lstr(TR):
    """TP1 8 B units an owner: tpg2 rounded up to whole 128 B lines (TR 5 / 6: 48)."""
    return -(-tpg2(TR) // LINE_UNITS) * LINE_UNITS


def tp1_unit(b, tt, TR):
    return b * lstr(TR) + tt


def tp2_unit(r, s, lane):
    return (r * NRC + s) * 32 + lane


def tp2_read_unit(r, b, q):
    """The TP2 unit owner b's lane of row r, column group q (cols 4 q .. 4 q + 3 of its 32) reads (moe.recv_owner_s's slot)."""
    return (r * NRC + b // 4) * 32 + 8 * (b % 4) + q


def slot_off(region, src):
    """Byte offset of a (region, source) slot in a receive half (the tagged form's: (region TP + src) TPTG 16 B words)."""
    return ((region * D.TP + src) * TPTG() + unit0()) * 16


def unit0():
    """The slot's first 16 B word of the units: its last XLW words where wider (tagged) steps share the receive buffer."""
    return TPDW() if XLW() else 0


def tp1_bytes(TR):
    return NOWN * lstr(TR) * 8


def tp2_bytes(TR):
    return TR * NRC * 32 * 8


def shares(TR, TRD):
    """(plain python) a build of TR target and TRD draft rows may run on this process's receive buffer: both segments on the
    Lamport units, inside their area, or both on the tagged words with an area of their own for the units."""
    if max(TR, TRD) <= MAX_ROWS:
        return max(tp1_bytes(TR), tp2_bytes(TR)) <= (XLW() or TPTG()) * 16
    return min(TR, TRD) > MAX_ROWS and XLW() > 0


def reset_units(b, rank, TR, sites):
    """(plain python) the 16 B clear stores of owner b, in thread order: [(region kind 1 / 2, source, unit of the store's first
    8 B)]. TP1: the TP - 1 peers' lstr units of owner b; TP2: every source's 8 units of each row r < TR (owner b's columns)."""
    out = []
    if sites & SITE_TP1:
        for oi in range(D.TP - 1):
            o = oi + (1 if oi >= rank else 0)
            for k in range(lstr(TR) // 2):
                out.append((1, o, b * lstr(TR) + 2 * k))
    if sites & SITE_TP2:
        for o in range(D.TP):
            for r in range(TR):
                for k in range(4):
                    out.append((2, o, tp2_read_unit(r, b, 0) + 2 * k))
    return out


def reset_index_py(i, b, rank, TR, sites):
    """(plain python) reset()'s store i of owner b, by the device code's own arithmetic: (region kind, source, first unit)."""
    h1 = lstr(TR) // 2
    n1 = (D.TP - 1) * h1 if sites & SITE_TP1 else 0
    n2 = D.TP * TR * 4 if sites & SITE_TP2 else 0
    if n1 and (i < n1 or not n2):
        oi = min(i // h1, D.TP - 2)
        return (1, oi + (1 if oi >= rank else 0), b * lstr(TR) + 2 * (i % h1))
    j = max(i - n1, 0)
    return (2, j // (TR * 4), ((j // 4) % TR * NRC + b // 4) * 32 + 8 * (b % 4) + 2 * (j % 4))


def reset_count(TR, sites):
    return ((D.TP - 1) * (lstr(TR) // 2) if sites & SITE_TP1 else 0) + (D.TP * TR * 4 if sites & SITE_TP2 else 0)


def enc_py(w):
    """(plain python mirror of enc) a 32-bit word (int, any sign) -> the sent word (unsigned)."""
    w &= 0xFFFFFFFF
    if w == 0:
        return ESC & 0xFFFFFFFF
    if w == (ESC & 0xFFFFFFFF):
        return NAN2 & 0xFFFFFFFF
    return w


def dec_py(w):
    w &= 0xFFFFFFFF
    return 0 if w == (ESC & 0xFFFFFFFF) else w


# ---------------------------------------------------------------- device helpers
def enc(w):
    """The sent form of a payload word: never 0."""
    w = I32(w)
    return (w == I32(0)).select(I32(ESC), (w == I32(ESC)).select(I32(NAN2), w))


def dec(w):
    return (w == I32(ESC)).select(I32(0), w)


def base(rv, region, src):
    """rv (a rank's receive base of this step's half) + the (region, source) slot; region / src may be traced values."""
    return rv + (I64(region * D.TP) + I64(src)) * I64(TPTG() * 16) + I64(unit0() * 16)


def st8_sys(addr, w0, w1):
    """One global_store_b64 scope:SCOPE_SYS of {w0, w1} (gstore_b128_sys's form, 8 B)."""
    v = fx.Vector.from_elements([I32(w0), I32(w1)], I32)
    llvm.inline_asm(None, [hx._v(I64(addr)), hx._v(v)], "global_store_b64 $0, $1, off scope:SCOPE_SYS", "v,v,~{memory}",
                    has_side_effects=True)


@ASTRewriter.transform
def reset(c, r1, r2, TR, sites):
    """Owner b (< NOWN) clears the units it read of TP1 region r1 and TP2 region r2 (reset_units' list, one b128 SCOPE_SYS
    store of zeros a thread a round). No wait here: the FFN post's s_wait_storecnt 0 (before its pflag) drains them."""
    t, b, rank = c["t"], c["b"], c["rank"]
    rv = c["recv"][rank]
    h1 = lstr(TR) // 2
    n1 = (D.TP - 1) * h1 if sites & SITE_TP1 else 0
    n2 = D.TP * TR * 4 if sites & SITE_TP2 else 0
    N = n1 + n2
    zv = fx.Vector.from_elements([I32(0)] * 4, I32)
    for k in range_constexpr((N + 255) // 256):
        i = t + 256 * k
        if i < I32(N):
            if fx.const_expr(n1 == 0):
                j = i
                a = base(rv, r2, j // (TR * 4)) + I64(((j // 4) % TR * NRC + b // 4) * 32 + 8 * (b % 4) + 2 * (j % 4)) * 8
            elif fx.const_expr(n2 == 0):
                oi = i // h1
                a = base(rv, r1, oi + (oi >= I32(rank)).select(I32(1), I32(0))) + I64(b * lstr(TR) + 2 * (i % h1)) * 8
            else:
                oi = fx.min(i // h1, I32(D.TP - 2))
                a1 = base(rv, r1, oi + (oi >= I32(rank)).select(I32(1), I32(0))) + I64(b * lstr(TR) + 2 * (i % h1)) * 8
                j = fx.max(i - I32(n1), I32(0))
                a2 = base(rv, r2, j // (TR * 4)) + I64(((j // 4) % TR * NRC + b // 4) * 32 + 8 * (b % 4) + 2 * (j % 4)) * 8
                a = (i < I32(n1)).select(a1, a2)
            hx.gstore_b128_sys(a, zv)
