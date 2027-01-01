# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 monokernels (RFC #43949): the spec and its SGLang glue in ``spec``, and
each ISA's kernel and host runner in its directory: ``gfx950`` (MI355X), where every
layer is a launch from the step's tokens, and ``gfx942`` (MI300X), where every layer
is a launch too, from the step's tokens or from SGLang's embedding rows
(``gfx942/forward``). A process runs one of them, picked once in ``target`` (``ISA``).

The kernel comes from ROCm/aiter#6173 at 56d6390def (Apache-2.0, Copyright (c)
2025 FlyDSL Project Contributors); each file names its origin.
"""
