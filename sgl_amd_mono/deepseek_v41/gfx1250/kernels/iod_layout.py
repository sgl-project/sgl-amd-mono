# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The die-local ("IOD-aware") layout of the routed experts' weights and the map of their work units to CTAs.

Under SPX + NPS1 the memory is interleaved over the GPU's two halves in 16 KiB granules, so half of a plain weight
layout's reads cross the die link. With the width plan's process constant ``iod`` on (the default), every granule of a routed expert's
weights holds bytes of one *domain*'s work units only and sits on that domain's own side, and each CTA runs the units
of the domain it is on. The home rule, the idea and ``origin_half`` are ROCm/aiter's (MIT; aiter #8728 / #9769,
``ops/flydsl/kernels/iod/compact_math.py`` and ``device.py``); the units and the CTA map are this kernel's.

Plain integer arithmetic on Python ints, numpy arrays or traced Int32 values: the host packer (``iod_place``), the
kernels and the unit test share it. An address depends on the unit alone (never on the CTA that reads it): a wrong
domain costs locality, not values.

Layout (from a 128 MiB aligned, physically contiguous origin): pair q = 32 KiB = one granule of each home; the
granule of domain d in pair q is ``origin_half(q, d)``.

- w13: expert e, 32-column group g (the first half of the groups is domain 0's: an expert's MID row then has one 128 B
  line written from both dies, not nine): 11 pairs from ``w13_pair(e, g, ui)``: pair m < 10 the group's K steps
  4 m .. 4 m + 3 as [4 tiles][4 K steps][1 KiB], pair 10 its scale codes (the group's 10 KiB of the plain layout).
  TP8 has 9 groups an expert: the middle one (4) is stored twice, once for each domain, and domain 0 runs it for the
  even union entries, domain 1 for the odd ones, so two entries give each domain 9 groups. (No extra memory: the K pad
  of the plain layout, 3 groups an expert, is not stored.)
- w2: expert e, block u = tile >> 5 of 32 output tiles (domain u & 1): B_PAIRS pairs of B_GT tiles (TP4: 11 of 3 tiles
  of 5 KiB; TP8: 7 of 5 tiles of 3 KiB), then those tiles' scale codes [K steps][16 rows][4 codes] at W2_SOFF.

CTA map: the step's launch dispatches clusters of 16 CTAs, and *cluster* k of the hardware index runs on domain
((k + c) & 7) >= 4, c = the launch rotation (``device.launch_rotation``; a launch without clusters has that rule on
the CTA index itself). 15 of the 16 clusters are routed: 128 CTAs on one domain and 112 on the other, against 120
jobs of each domain, so 8 CTAs run jobs of the other one.
"""

from sgl_amd_mono.deepseek_v41.gfx1250.kernels import dims as D
from sgl_amd_mono.deepseek_v41.gfx1250.plan import width_plan as WP

NG = D.MOE_I // 32  # 32-column UG groups an expert
HG = NG // 2  # groups an expert each domain has at least; with NG odd, group HG is on both (NG = 2 HG + 1)
MODE = WP.PROC.iod  # 1 on, 0 off and 2 / 3 test controls (2: the CTA map's domains swapped, every read remote)
ON = MODE != 0
MAPS = MODE in (1, 2)  # 3 (test): the layout alone, with the plain work maps (half of the reads remote)

GRAN = 16384
STEPS_G = 4  # K steps of a w13 granule (= a TDM segment of the UG, moe.UGT_S)
G_PAIRS = D.HID // 128 // STEPS_G + 1  # pairs a group: its weights, then its scales
W13_PAIRS = (NG + 1) // 2 * G_PAIRS  # pairs an expert (TP4 99, TP8 55)
B_TILES = 32  # output tiles of a w2 block
W2_BLOCKS = D.HID // 16 // B_TILES  # 10
W2_TB = D.MOE_IPAD // 128 * 1024  # bytes of an output tile's weights
B_GT = GRAN // (W2_TB + W2_TB // 16)  # output tiles a granule (weights + scales): TP4 3, TP8 5
B_PAIRS = -(-B_TILES // B_GT)  # pairs a block (TP4 11, TP8 7)
W2_PAIRS = W2_BLOCKS // 2 * B_PAIRS  # pairs an expert (TP4 55, TP8 35)
W2_SOFF = B_GT * W2_TB  # its scales in the granule: W2_SOFF + W2_SB r, 64 B a K step
W2_SB = D.MOE_IPAD // 128 * 64
_DIV = {3: (11, 5), 5: (13, 6)}  # x // B_GT for x < 32 as (x * m) >> s
if ON:
    assert D.HID // 128 % STEPS_G == 0 and D.HID // 128 * 256 <= GRAN and W2_BLOCKS % 2 == 0
    assert W2_BLOCKS * B_TILES * 16 == D.HID and W2_SOFF + B_GT * W2_SB <= GRAN
    assert B_GT in _DIV and all(x * _DIV[B_GT][0] >> _DIV[B_GT][1] == x // B_GT for x in range(B_TILES))

NJ = 240  # jobs = routed CTAs (moe.CTAS_R), half of each domain
CLUSTER = 16
SC0, NSC = 144, 16  # the shared CTAs' roles (moe.SC0, moe.NSC)


def origin_half(q, d):
    """Which granule of pair q is homed on the die of domain d: home(offset) = a14 ^ a17 ^ a20 ^ a23 ^ a26, and
    domain d is on home d ^ 1 (aiter ``compact_math.origin_half``)."""
    return (d ^ 1 ^ (q >> 2) ^ (q >> 5) ^ (q >> 8) ^ (q >> 11)) & 1


def _group_dom(g, ui):
    """Domain of an expert's group g when union entry ui uses it (NG odd: the middle group's follows the entry's parity)."""
    if NG % 2 == 0:
        return g // HG
    return (g + (ui & 1) + HG) // NG


def w13_pair(e, g, ui):
    """(first pair, domain) of expert e's group g, in the copy union entry ui reads (one copy but for the middle group of an odd NG)."""
    d = _group_dom(g, ui)
    return e * W13_PAIRS + (g - d * HG) * G_PAIRS, d


def ug_group(n, d):
    """Union group (entry x NG + g) of domain d's group number n, rising with n: entry by entry, NG / 2 each (NG odd: HG + 1 and
    HG in turn, domain 0 the more on the even entries)."""
    if NG % 2 == 0:
        ui = n // HG
        return n + (ui + d) * HG
    p = n // NG   # two entries hold NG groups of each domain
    r = n - p * NG
    return p * (2 * NG) + r + d * (HG + 1) + (r + d + HG) // NG * HG


def ug_count(U, d):
    """Domain d's groups of the U = entries x NG union groups."""
    return U // 2 if NG % 2 == 0 else (U + 1 - d) // 2


def group_domain(G):
    """Domain of union group G."""
    if NG % 2 == 0:
        return (G // HG) & 1
    ui = G // NG
    return _group_dom(G - ui * NG, ui)


def w2_place(e, tt):
    """(pair, domain, r) of expert e's output tile tt: tile r < B_GT of its granule."""
    u = tt >> 5
    x = tt & 31
    m, s = _DIV[B_GT]
    xg = (x * m) >> s   # x // B_GT
    return e * W2_PAIRS + (u >> 1) * B_PAIRS + xg, u & 1, x - xg * B_GT


# ---- the CTA map
def cta_domain(k, c):
    """Domain (die) of hardware cluster k in a launch of rotation c."""
    return ((k + c) >> 2) & 1


def role_domain(b, c, rot):
    """The same for role index b of a launch whose clusters are shifted by rot (``device.rot_bid``: role cluster =
    hardware cluster + rot)."""
    return cta_domain((b >> 4) - rot + 16, c)


def job_prio(b, late):
    """Role b's order among its domain's routed CTAs (a low one gets the extra units when they do not divide): CTA by
    CTA over the clusters, so extra units spread over the XCCs; ``late`` (0 / 1): this CTA also runs a shared tile."""
    return (late << 8) + ((b & 15) << 4) + (b >> 4)


def job_of(dom, rank):
    """Job of the routed CTA number ``rank`` of its domain: jobs 2 q + d (q < 120) are domain d's; the larger domain's
    CTAs 120 .. 127 take the other's jobs 112 .. 119 (it has 112 CTAs)."""
    over = (rank + 128 - NJ // 2) >> 7   # rank >= 120 (rank <= 127)
    return ((rank - 8 * over) << 1) + (dom ^ over)


def slice_of(job):
    """(row group, 128-column slice) of a job's per-row down: the slice's tiles are the job's domain's."""
    q = job >> 1
    s = q % 20
    return q // 20, ((s >> 2) << 3) + ((job & 1) << 2) + (s & 3)


def dtile(y, d):
    """Output tile of domain d's tile number y of an entry (160 a domain)."""
    return ((y >> 5) << 6) + (d << 5) + (y & 31)


def jobs_host(c, rot, workers=0):
    """(test) every routed role's job as the kernel derives it: {b: (job, domain)}; the last ``workers`` routed CTAs run a shared tile."""
    out = {}
    routed = [b for b in range(256) if not SC0 <= b < SC0 + NSC]
    late = {b: int(i >= NJ - workers) for i, b in enumerate(routed)}
    for b in routed:
        d = role_domain(b, c, rot)
        r = sum(role_domain(x, c, rot) == d and job_prio(x, late[x]) < job_prio(b, late[b]) for x in routed)
        out[b] = (job_of(d, r), d)
    return out
