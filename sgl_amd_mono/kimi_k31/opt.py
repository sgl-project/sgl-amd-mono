# SPDX-License-Identifier: Apache-2.0
"""Option bits of the wide launches (``gfx950.layer.kda_layer(opt=)``, ``gfx950.dsa_post.dsa_post(opt=)``;
wide.py: ``SGLANG_AMD_MONO_K31_WIDE_OPT``): bits 1, 2 and 4 for buckets of up to ``OPT_SMALL_ROWS`` rows, bits
8, 16, 32, 256 and 512 for the buckets past them, bit 64 for every bucket; the outputs are the same. A bit that does
not apply to a bucket is dropped from its build: the kernel is the one built without it."""

OPT_SDOWN_PLACE = (
    1  # shared down tasks from CTA m on: not behind the route rows of CTAs 0 .. m - 1
)
OPT_TOPK_SLIM = 2  # a route row's top-k on 3 words a candidate and the 14 real wires of the lane sort
OPT_SMALL_ROWS = 64
OPT_KDA_AHEAD = 4  # a KDA head's f_b rows and state issued before the in_proj task its CTA runs first
OPT_TOPK_SLIM_WIDE = 8  # OPT_TOPK_SLIM for the buckets past OPT_SMALL_ROWS rows
# more (request, head) tasks than CTAs: the heads that would run second on a CTA run first instead, on in_proj
# column tiles split in two row halves over the CTAs in_proj left idle (kda_layer only)
OPT_HEADS_EARLY = 16
# wide.py's tile configs: row tiles cut to the bucket (wide.FIT_*; same K pieces, same sums); the bit selects
# configs, the launches themselves do not read it
OPT_ROW_FIT = 32
# a seam's Gram entries among the bank snapshots come from the row's cache when an earlier seam of the step
# exchanged them (``attnres.attnres_row(gcache=)``; the caller says how many snapshots: ``gram_cached=``)
OPT_GRAM_CACHE = 64
# wide.py's tile configs: narrower MoE front column tiles at 97 .. 128 rows (wide.FIT_FRONT; same row tile, same K
# slices, same sums: more tasks, each with less weight to read a K step)
OPT_FRONT_COLS = 256
# the tail of an aux16 sort build at OPT_SMALL_ROWS + 1 .. moe_front.GROUP_MAX_ROWS rows on group CTAs
# (``moe_front.route_group``): four rows' top-k a CTA, one a wave, from sorted lists in LDS, started on the router
# tiles alone; the rows' copies on the CTA's other waves; the sort made by the groups together; the shared down
# tasks on the CTAs past the groups (not behind route rows). Same picks, weights and outputs; the sort is the
# order-free one (an expert's pairs in the order their atomics land), as ``sort_rows`` past 64 rows
OPT_TAIL_GROUPS = 512

# what a server runs: every bit (each leaves the launches' outputs bit for bit the same). SGLANG_AMD_MONO_K31_WIDE_OPT
# replaces the word, for debugging: 0 is the launches before the bits
WIDE_OPT = (
    OPT_SDOWN_PLACE
    | OPT_TOPK_SLIM
    | OPT_KDA_AHEAD
    | OPT_TOPK_SLIM_WIDE
    | OPT_HEADS_EARLY
    | OPT_ROW_FIT
    | OPT_GRAM_CACHE
)
