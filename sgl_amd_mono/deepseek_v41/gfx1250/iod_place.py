# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Host side of the die-local routed expert layout (``kernels/iod_layout.py``): the physically contiguous allocation
and the packing of plain experts (``ckpt.routed_w13`` / ``routed_w2``) into it.

The layout is the kernel's only one while the width plan's ``iod`` is on, so nothing here falls back to the plain
layout: a runtime, partition or heap on which the address -> die rule does not hold costs the gain, not the values.
The rules are ROCm/aiter's (``ops/flydsl/iod_locality.py``, MIT)."""

from __future__ import annotations

import ctypes
import functools
import logging
import weakref

import torch

from sgl_amd_mono.common.peer import _DeviceBytes, hip_runtime

from .kernels import iod_layout as L

logger = logging.getLogger(__name__)

PERIOD = 128 << 20  # the home rule's period, and the smallest allocation it holds for
_CONTIGUOUS = 0x4  # hipExtMallocWithFlags: physically contiguous (best effort)
_MIN_HIP = (7, 17, 26405)  # older runtimes map contiguous memory uncached


@functools.cache
def _contiguous_ok(index: int) -> bool:
    """Whether contiguous memory is worth asking for on this device (else the layout sits in ordinary memory)."""
    hip = hip_runtime()
    v = ctypes.c_int()
    why = None
    if hip.hipRuntimeGetVersion(ctypes.byref(v)):
        why = "the HIP runtime version is unknown"
    else:
        ver = (v.value // 10**7, v.value // 10**5 % 100, v.value % 10**5)
        if ver < _MIN_HIP:
            why = f"HIP {ver} maps contiguous memory uncached"
    buf = ctypes.create_string_buffer(64)
    if why is None and not hip.hipDeviceGetPCIBusId(buf, 64, index):
        try:
            d = f"/sys/bus/pci/devices/{buf.value.decode().strip().lower()}"
            part = tuple(
                open(f"{d}/current_{k}_partition").read().strip().upper()
                for k in ("compute", "memory")
            )
            if part != ("SPX", "NPS1"):
                why = f"the GPU runs {' + '.join(part)}, not SPX + NPS1"
        except OSError:
            pass  # not readable (a container): as on SPX + NPS1
    if why:
        logger.warning("die-local expert weights: %s; no locality gain", why)
    return why is None


def _free(hip, ptr: int) -> None:
    hip.hipFree(ctypes.c_void_p(ptr))


def alloc(nbytes: int, device) -> torch.Tensor:
    """[nbytes] uint8, zeroed; on a GPU in a physically contiguous allocation when the runtime has one."""
    device = torch.device(device)
    if device.type != "cuda":
        return torch.zeros(nbytes, dtype=torch.uint8, device=device)
    index = device.index if device.index is not None else torch.cuda.current_device()
    if _contiguous_ok(index):
        hip = hip_runtime()
        ptr = ctypes.c_void_p()
        with torch.cuda.device(index):
            err = hip.hipExtMallocWithFlags(
                ctypes.byref(ptr), max(PERIOD, nbytes), _CONTIGUOUS
            )
        if not err and ptr.value:
            holder = _DeviceBytes(ptr.value, nbytes)
            weakref.finalize(holder, _free, hip, ptr.value).atexit = False
            return torch.as_tensor(holder, device=torch.device("cuda", index)).zero_()
        hip.hipGetLastError()
        logger.warning(
            "die-local expert weights: contiguous allocation of %d bytes failed (%d); no locality gain for it",
            nbytes,
            err,
        )
    return torch.zeros(nbytes, dtype=torch.uint8, device=device)


def empty_stack(experts: int, device) -> dict[str, torch.Tensor]:
    """A layer's tensors: weights and scales share an allocation, so ``ms13`` is ``mw13`` and ``ms2`` is ``mw2`` (the
    kernel counts pairs from either pointer)."""
    w13 = alloc(experts * L.W13_PAIRS * 2 * L.GRAN, device)
    w2 = alloc(experts * L.W2_PAIRS * 2 * L.GRAN, device)
    return {"mw13": w13, "ms13": w13, "mw2": w2, "ms2": w2}


def _slots(first, domain, pairs):
    """Granule indices of pairs ``first[.., None] + 0 .. pairs - 1`` on each one's domain."""
    q = first[..., None] + torch.arange(pairs)
    return 2 * q + L.origin_half(q, domain[..., None])


def pack_w13(dst: torch.Tensor, e0: int, w13: torch.Tensor, s13: torch.Tensor) -> None:
    """Experts e0 .. of the plain ``w13 [n, 2 PAD, H / 2]`` / ``s13 [n, 2 PAD / 32, H]`` into ``dst`` (the K pad's groups past NG are dropped)."""
    n, ng, m, s = w13.shape[0], L.NG, L.G_PAIRS - 1, L.STEPS_G
    w = w13.reshape(n, -1, m * s, 1024)[:, : 4 * ng].reshape(n, ng, 4, m, s, 1024)
    src = torch.zeros((n, ng, m + 1, L.GRAN), dtype=torch.uint8, device=dst.device)
    src[:, :, :m] = w.permute(0, 1, 3, 2, 4, 5).reshape(n, ng, m, L.GRAN)
    nb = m * s * 256
    src[:, :, m, :nb] = s13.reshape(n, -1, nb)[:, :ng]
    # an odd group count: the copy the odd union entries read too (it differs in the middle group alone)
    for ui, g in ((0, torch.arange(ng)), (1, torch.arange(L.HG, L.HG + ng % 2))):
        first, d = L.w13_pair(torch.arange(e0, e0 + n)[:, None], g, ui)
        at = _slots(first, d.expand(first.shape), m + 1)
        part = src[:, g.to(dst.device)] if ui else src
        dst.view(-1, L.GRAN)[at.reshape(-1).to(dst.device)] = part.reshape(-1, L.GRAN)


def pack_w2(dst: torch.Tensor, e0: int, w2: torch.Tensor, s2: torch.Tensor) -> None:
    """Experts e0 .. of the plain ``w2 [n, H, PAD / 2]`` / ``s2 [n, H / 32, PAD]`` into ``dst``."""
    n, nu, nt, tb, sb = w2.shape[0], L.W2_BLOCKS, L.B_TILES, L.W2_TB, L.W2_SB
    u = torch.arange(nu)
    first = torch.arange(e0, e0 + n)[:, None] * L.W2_PAIRS + (u >> 1) * L.B_PAIRS
    at = _slots(first, (u & 1).expand(n, nu), L.B_PAIRS)
    w = w2.reshape(n, nu, nt, tb)
    # [32-row group][K step][2 tiles][16 rows][4 codes] -> a tile's K steps together
    s = s2.reshape(n, nu * nt // 2, sb // 64, 2, 64).permute(0, 1, 3, 2, 4)
    s = s.reshape(n, nu, nt, sb)
    src = torch.zeros((n, nu, L.B_PAIRS, L.GRAN), dtype=torch.uint8, device=dst.device)
    for r in range(L.B_GT):
        k = len(range(r, nt, L.B_GT))
        src[:, :, :k, r * tb : (r + 1) * tb] = w[:, :, r :: L.B_GT]
        src[:, :, :k, L.W2_SOFF + r * sb : L.W2_SOFF + (r + 1) * sb] = s[
            :, :, r :: L.B_GT
        ]
    dst.view(-1, L.GRAN)[at.reshape(-1).to(dst.device)] = src.view(-1, L.GRAN)


def place(plain: dict[str, torch.Tensor], chunk: int = 32) -> dict[str, torch.Tensor]:
    """A whole layer's plain tensors (``ckpt.ExpertStack``'s keys and shapes) in the die-local layout."""
    E = plain["mw13"].shape[0]
    out = empty_stack(E, plain["mw13"].device)
    for e in range(0, E, chunk):
        pack_w13(
            out["mw13"], e, plain["mw13"][e : e + chunk], plain["ms13"][e : e + chunk]
        )
        pack_w2(out["mw2"], e, plain["mw2"][e : e + chunk], plain["ms2"][e : e + chunk])
    return out
