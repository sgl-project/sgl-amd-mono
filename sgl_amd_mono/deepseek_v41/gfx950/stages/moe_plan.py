# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/models/deepseek_v41/mono/moe_plan.py
"""Which MoE ug flags (UGF) and MID rows the ug stage writes and the down stage reads, defined once."""

from sgl_amd_mono.common.plan import BLOCKS, cdiv, imin, sel

TILE = 16  # picks a pick tile: an MFMA's N


def pick_tiles(count):
    """A slot's pick tiles: its ``count`` picks, ``TILE`` a tile."""
    return cdiv(count, TILE)


def ug_parts(groups, ug_groups):
    """Return a unit's ug parts; a part wholly in the padding is not run."""
    return cdiv(groups, ug_groups)


def ug_flag(unit, part, ug_parts):
    """The UGF pair of ug task (``unit``, ``part``), ``ug_parts`` parts a unit."""
    return unit * ug_parts + part


def ug_tasks(units, ug_parts):
    """A step's ug tasks: every part of each of its ``units``."""
    return units * ug_parts


def tile_pick0(slot_first, tile, tile_first):
    """Return pick tile ``tile``'s first pick."""
    return slot_first + (tile - tile_first) * TILE


def polled_tile(tile_first, tiles, j):
    """Return the pick tile a down round polls as a slot's ``j``-th."""
    return tile_first + imin(j, tiles - 1)


def ug_priority(shared0, shared_units, gate0, own_n, bid):
    """Return CTA ``bid``'s static arrival priority at the multi-tile ug stage.

    0 is the earliest arrival and ``BLOCKS - 1`` the latest.  The stages before ug are
    ordered per CTA: the free CTAs (no shared unit) reach ug first, then the CTAs whose
    shared unit runs (the shared stage is the last thing before ug, one task a CTA), and
    the gate CTAs last, because ``before_ug`` runs the seam gate after the shared unit.
    Within a class the placement order (the CTA offset of the stage) decides.
    """
    off = (shared0 + shared_units) % BLOCKS
    r = (bid - off) & (BLOCKS - 1)  # free CTAs 0 .. BLOCKS - shared_units - 1
    gg = (gate0 - off) % BLOCKS  # the gate CTAs: [gg, gg + own_n) mod BLOCKS
    wrap = max(0, gg + own_n - BLOCKS)
    # gate CTAs strictly below r in the r order
    below = sel(r > gg, imin(r - gg + wrap, own_n), imin(r, wrap))
    is_gate = ((r - gg) & (BLOCKS - 1)) < own_n
    return sel(is_gate, BLOCKS - own_n + below, r - below)
