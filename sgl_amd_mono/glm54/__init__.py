# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 (GLM LoopLM) on the GLM-5.3 layer launches: ``spec`` runs its 106 passes over
78 layers of weights. The kernel is ``glm53/gfx950``'s, with its two-bank form for the
second pass (``Glm53Build.window``) and a row's own rotary factors (``rope_rows``)."""
