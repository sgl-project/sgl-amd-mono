# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.1 wide builders for the forward reload plugin."""

BUILDERS = {
    "layer.py": ("gfx950.layer", "kda_layer"),
    "dsa_post.py": ("gfx950.dsa_post", "dsa_post"),
}


def layout(plan):
    return plan.regions


if __name__ == "__main__":
    from sgl_amd_mono.common.hot_reload import main

    main("kimi_k31")
