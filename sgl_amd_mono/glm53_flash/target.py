# SPDX-License-Identifier: Apache-2.0
"""The target this process's GLM-5.3-Flash launches are built for, picked once at
import: the ISA directory ``gfx942`` (MI300X) or ``gfx950`` (MI355X).
``common/arch.py`` names the target (the device's, or SGLANG_AMD_MONO_ARCH for a
build without it); the spec and its check read their ISA's modules through
``isa_module``."""

import importlib

from sgl_amd_mono.common.arch import GFX942

ISA = "gfx942" if GFX942 else "gfx950"


def isa_module(name: str):
    """This process's ISA directory's module ``name`` (``gfx950/`` or ``gfx942/``)."""
    return importlib.import_module(f"sgl_amd_mono.glm53_flash.{ISA}.{name}")
