# SPDX-License-Identifier: Apache-2.0
"""Option bits of the wide launches (``gfx950.layer.kda_layer(opt=)``, ``gfx950.dsa_post.dsa_post(opt=)``;
wide.py: ``SGLANG_AMD_MONO_K31_WIDE_OPT``), for buckets of up to ``OPT_SMALL_ROWS`` rows; the outputs are the
same. A bit that does not apply to a bucket is dropped from its build: the kernel is the one built without it."""

OPT_SDOWN_PLACE = (
    1  # shared down tasks from CTA m on: not behind the route rows of CTAs 0 .. m - 1
)
OPT_TOPK_SLIM = 2  # a route row's top-k on 3 words a candidate and the 14 real wires of the lane sort
OPT_SMALL_ROWS = 64
OPT_KDA_AHEAD = 4  # a KDA head's f_b rows and state issued before the in_proj task its CTA runs first
