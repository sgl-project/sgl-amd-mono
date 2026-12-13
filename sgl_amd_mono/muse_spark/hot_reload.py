# SPDX-License-Identifier: Apache-2.0
"""Muse Spark FP8 TP-expert builder for the forward reload plugin."""

BUILDERS = {"tpx_fp8x.py": ("tpx_fp8x", "build_fused")}


def layout(plan):
    # The builder returns peer byte offsets and the total allocation size.
    return plan
