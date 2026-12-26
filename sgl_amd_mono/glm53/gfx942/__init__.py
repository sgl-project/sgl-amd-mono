# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3's gfx942 (MI300X) decoder-layer launch: the gfx950 FlyDSL kernel
(``kernel``), its layouts and the host runner that binds weights and caches
(``runner``), with the instructions gfx942 lacks replaced (``common.ops``, and
``isa`` for what only this kernel does) and FP8 as FNUZ.
A launch must fit gfx942's 64 KB of LDS a workgroup. At TP8 the launches do at 2, 4,
8, 12 and 16 rows (a layer that reuses the previous top-k, a layer that runs its
indexer, the tail); the builder refuses one that does not, a rank's at TP4 among
them. ``glm53/spec.py`` takes this directory on gfx942 and serves the layers and the
tail from it (``admission``, ``glm53/mixed.py``)."""
