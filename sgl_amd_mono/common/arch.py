# SPDX-License-Identifier: Apache-2.0
"""The target the kernels build for, read once at import: its name, wave size, LDS
and the resident grid (one CTA a compute unit).

``SGLANG_AMD_MONO_ARCH`` / ``SGLANG_AMD_MONO_BLOCKS`` override what the device reports
(a compile-only build on a host without the GPU); otherwise the arch comes from
FlyDSL's compile target or the current device, and the grid from the device's
compute unit count. gfx950 keeps its fixed grid of 256, and so does gfx942: the
kernels place their tasks on a power-of-two grid, so an MI300X runs the 256 CTAs on
256 of its 304 compute units.
"""

import functools
import os

GFX950_BLOCKS = 256  # gfx942 too


@functools.cache
def _device():
    try:
        import torch

        if torch.cuda.is_available() and torch.version.hip:
            return torch.cuda.get_device_properties(torch.cuda.current_device())
    # no torch or GPU device: overrides decide; other errors propagate
    except (ImportError, RuntimeError, AttributeError):
        pass
    return None


def _arch() -> str:
    for var in ("SGLANG_AMD_MONO_ARCH", "FLYDSL_COMPILE_ARCH", "FLYDSL_GPU_ARCH"):
        v = os.environ.get(var)
        if v:
            return v.split(":")[0]
    d = _device()
    return d.gcnArchName.split(":")[0] if d is not None else "gfx950"


ARCH = _arch()
GFX1250 = ARCH == "gfx1250"
# MI300X: wave64 as gfx950, without its K 32 bf16 and scaled MFMAs, lane swaps and
# scaled conversions (``ops`` holds what stands in for them); FP8 there is FNUZ
GFX942 = ARCH == "gfx942"
WAVE = 32 if GFX1250 else 64
# A workgroup's LDS in bytes, by ISA. LLVM reports "local memory (N) exceeds limit"
# for a kernel past it; FlyDSL up to 0.5.0 still hands the code back and 0.5.5 aborts
# the process, so a builder holds its layout to its ISA's entry before it compiles
# (``lds_plan`` in ``glm53_flash/gfx942/layout.py``); ``check_lds`` is that
# comparison for a caller that has the byte count alone.
LDS_BYTES_BY_ISA = {"gfx942": 64 << 10, "gfx950": 160 << 10, "gfx1250": 320 << 10}
# the process's target's
LDS_BYTES = LDS_BYTES_BY_ISA["gfx1250" if GFX1250 else "gfx942" if GFX942 else "gfx950"]


def check_lds(nbytes: int, isa: str | None = None) -> None:
    """Refuse a workgroup that needs ``nbytes`` of LDS when the target has less.
    ``isa``: the ISA the builder is written for (a key of ``LDS_BYTES_BY_ISA``),
    whatever the process's target; without it, the process's target."""
    name, limit = (ARCH, LDS_BYTES) if isa is None else (isa, LDS_BYTES_BY_ISA[isa])
    if nbytes > limit:
        raise ValueError(
            f"{name}: a workgroup needs {nbytes} bytes of LDS, the target has {limit}"
        )


def _no_retry() -> bool:
    """The GPU driver runs with retry (XNACK) off: a page fault is fatal, never replayed."""
    try:
        with open("/sys/module/amdgpu/parameters/noretry") as f:
            return f.read().strip() == "1"
    except OSError:
        return False


# SGLANG_AMD_MONO_NO_XCNT=1 (opt-in): build gfx1250 code without XNACK replay safety, i.e.
# no ``s_wait_xcnt`` before each register reuse, when the driver runs with retry off and
# HSA_XNACK is not set. FlyDSL's LLVM reads LLVM_GFX1250_ANY_XNACK_CODEGEN when it builds
# the gfx1250 subtarget; the setting is process-wide (every FlyDSL kernel of the process).
NO_XCNT = (
    GFX1250
    and os.environ.get("SGLANG_AMD_MONO_NO_XCNT", "0") == "1"
    and os.environ.get("HSA_XNACK", "0") != "1"
    and _no_retry()
)
if NO_XCNT:
    os.environ.setdefault("LLVM_GFX1250_ANY_XNACK_CODEGEN", "0")


def _blocks() -> int:
    v = os.environ.get("SGLANG_AMD_MONO_BLOCKS")
    if v:
        return int(v)
    if not GFX1250:
        return GFX950_BLOCKS
    d = _device()
    if d is None:
        raise RuntimeError(
            f"{ARCH}: no device to size the resident grid; set SGLANG_AMD_MONO_BLOCKS"
        )
    return d.multi_processor_count


BLOCKS = _blocks()
