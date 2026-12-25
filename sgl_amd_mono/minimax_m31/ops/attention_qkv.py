# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Dispatch row-major MXFP8 QKV with fused normalization and NVFP4 cache writes.

Counter storage is separated by device, stream and graph capture."""

import ctypes
import functools
import struct
import sys
import threading

import torch

from . import attention_qkv_kernel as _kernel
from . import attention_qkv_kernel_cooperative as _cooperative
from . import attention_qkv_kernel_fused_large as _fused_large
from . import attention_qkv_kernel_k_waves as _k_waves
from . import attention_qkv_reduce_insert as _reduce_insert
from . import gemm as _gemm
from .common_tensor_shim import _run_compiled

N, K = _kernel.N, _kernel.K
# One launch through 64 rows: the last arriver at 1-16, cooperative eight-row owners at 17-64.
FUSED_MAX_ROWS = 64


@functools.cache
def _fused_launcher(pairs: int, sglang_layout: bool = False):
    return _kernel.compile_qkv_insert(pairs, sglang_layout=sglang_layout)


@functools.cache
def _cooperative_launcher(rows: int, sglang_layout: bool = False):
    return _cooperative.compile_qkv_cooperative(rows, sglang_layout=sglang_layout)


@functools.cache
def _k_wave_launcher(rows: int, sglang_layout: bool = False):
    return _k_waves.compile_qkv_k_waves(rows, sglang_layout=sglang_layout)


_COUNTER_SETS = 512  # eager streams and retained graph captures per device; each graph shares its set serially
_COUNTER_WORDS = (
    3 * _kernel.HEADS * _kernel.CNT_STRIDE
)  # up to three row blocks at 129-192
_COUNTER_LOCK = (
    threading.Lock()
)  # pool initialization and slice reservation may release the GIL
_POOL: dict[torch.device, torch.Tensor] = {}
_COUNTERS: dict[tuple[torch.device, tuple], torch.Tensor] = {}


@functools.cache
def _capture_info_api():
    """The HIP capture ID distinguishes graphs built on the same stream (stdlib ctypes, no device launch)."""
    lib = ctypes.CDLL("libamdhip64.so")
    fn = lib.hipStreamGetCaptureInfo
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_ulonglong),
    ]
    fn.restype = ctypes.c_int
    return lib, fn


def _counter_key(device):
    stream = torch.cuda.current_stream(device).cuda_stream
    if not torch.cuda.is_current_stream_capturing():
        return device, ("stream", stream)
    _, fn = _capture_info_api()
    status, capture_id = ctypes.c_int(), ctypes.c_ulonglong()
    rc = fn(ctypes.c_void_p(stream), ctypes.byref(status), ctypes.byref(capture_id))
    if rc or status.value != 1:
        raise RuntimeError(
            f"hipStreamGetCaptureInfo failed: rc={rc}, status={status.value}"
        )
    return device, ("capture", capture_id.value, stream)


def _counters(device: torch.device) -> torch.Tensor:
    """One counter set per eager stream or (capture ID, stream); epoch counters (each call adds 16 to every counter
    it uses, so a set stays a multiple of 16 between calls and needs no re-arm).

    Separate graphs can be captured on the same stream and replayed concurrently on different streams. Their
    capture IDs must select different storage. Calls on separate streams within one capture also stay disjoint.
    Pool initialization and slice reservation are serialized across host threads. The pool is zeroed and
    acknowledged outside capture; no captured call allocates or zero-fills device state.
    """
    key = _counter_key(device)
    cnt = _COUNTERS.get(key)
    if cnt is not None:
        return cnt
    # Tensor allocation, slicing and event waits can release the GIL. Serialize first-use publication and
    # reservation, or two host threads can select the same ``used`` index for different streams/captures.
    # Established keys keep the lock-free fast path above (including CUDA graph replay setup).
    with _COUNTER_LOCK:
        cnt = _COUNTERS.get(key)
        if cnt is not None:
            return cnt
        pool = _POOL.get(device)
        if pool is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "mxfp8_qkv_norm_rope_nvfp4_insert: first call inside CUDA graph capture; call it "
                    "once eagerly on the device first (the entry's warm-up does)"
                )
            pool = torch.zeros(
                _COUNTER_SETS * _COUNTER_WORDS, dtype=torch.int32, device=device
            )
            # A future stream must not race this initialization. Wait only for this stream's zero fill, once.
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(device))
            ready.synchronize()
            _POOL[device] = (
                pool  # publish only initialized storage to another Python thread
            )
        used = sum(1 for d, _ in _COUNTERS if d == device)
        if used >= _COUNTER_SETS:
            raise RuntimeError(
                f"mxfp8_qkv_norm_rope_nvfp4_insert: more than {_COUNTER_SETS} stream/capture counter sets on {device}"
            )
        cnt = _COUNTERS[key] = pool[used * _COUNTER_WORDS : (used + 1) * _COUNTER_WORDS]
        return cnt


def _fused(
    activation,
    activation_scale,
    weight,
    weight_scale,
    m,
    q_norm_weight,
    k_norm_weight,
    index_q_norm_weight,
    index_k_norm_weight,
    cos_sin_cache,
    positions,
    slot_mapping,
    index_slot_mapping,
    kv_cache,
    index_cache,
    k_scale,
    v_scale,
    q_out,
    index_q_out,
    eps,
    *,
    sglang_layout: bool = False,
):
    slab = torch.empty(
        (2 if m >= 129 else _kernel.KS, m, N),
        dtype=torch.float32,
        device=activation.device,
    )
    _run_compiled(
        (
            _fused_launcher(4 if m <= 8 else 8, sglang_layout)
            if m <= 16
            else _cooperative_launcher((m + 15) // 16 * 16, sglang_layout)
            if m <= 64
            else _k_wave_launcher(144 if m <= 144 else 192, sglang_layout)
        ),
        activation.data_ptr(),
        weight.data_ptr(),
        activation_scale.data_ptr(),
        weight_scale.data_ptr(),
        slab.data_ptr(),
        _counters(activation.device).data_ptr(),
        q_out.data_ptr(),
        index_q_out.data_ptr(),
        q_norm_weight.data_ptr(),
        k_norm_weight.data_ptr(),
        index_q_norm_weight.data_ptr(),
        index_k_norm_weight.data_ptr(),
        cos_sin_cache.data_ptr(),
        positions.data_ptr(),
        slot_mapping.data_ptr(),
        index_slot_mapping.data_ptr(),
        kv_cache.data_ptr(),
        index_cache.data_ptr(),
        k_scale.data_ptr(),
        v_scale.data_ptr(),
        m,
        activation_scale.numel() * activation_scale.element_size(),
        index_q_out.stride(0),
        kv_cache.stride(0),
        index_cache.stride(0),
        cos_sin_cache.shape[0],
        struct.unpack("<i", struct.pack("<f", eps))[0],
        torch.cuda.current_stream(),
    )


@functools.cache
def _reduce_launcher(tp: int, sk: int, sglang_layout: bool = False):
    return _reduce_insert.compile_reduce_insert(tp, sk, sglang_layout=sglang_layout)


def _reduce(qkv, ins, eps, *, sglang_layout: bool = False):
    slab, sk = qkv.tmp, qkv.split_k
    (qw, kw, iqw, ikw, cs, pos, slot, islot, kv, idx, ks, vs, q, iq) = ins
    m = slab.shape[1]
    # One pair per norm wave complements the split-3 V halo/CTA join (65-128 rows).
    # Split-2 retains one pair above 176, two at 129-176.
    tp = 1 if sk == 3 or m > 176 else 2
    _run_compiled(
        _reduce_launcher(tp, sk, sglang_layout),
        slab.data_ptr(),
        q.data_ptr(),
        iq.data_ptr(),
        qw.data_ptr(),
        kw.data_ptr(),
        iqw.data_ptr(),
        ikw.data_ptr(),
        cs.data_ptr(),
        pos.data_ptr(),
        slot.data_ptr(),
        islot.data_ptr(),
        kv.data_ptr(),
        idx.data_ptr(),
        ks.data_ptr(),
        vs.data_ptr(),
        m,
        iq.stride(0),
        kv.stride(0),
        idx.stride(0),
        cs.shape[0],
        struct.unpack("<i", struct.pack("<f", eps))[0],
        torch.cuda.current_stream(),
    )


@functools.cache
def _fused_large_launcher(rt: int, kw: int, sb: bool):
    return _fused_large.compile_qkv_fused_kw(
        rt=rt,
        kw=kw,
        wcm=0,
        head_major=False,
        q_nt=False,
        owner_lds=True,
        sched_bar=sb,
    )


def _fused_large_cfg(m: int):
    """V25/V46 empirically optimal 1-launch KW-wave fused QKV+insert config for M=289..1152 (SGLang layout)."""
    if 289 <= m <= 384:
        return (2, 3, True)
    if 385 <= m <= 576:
        return (3, 3, True)
    if 577 <= m <= 768:
        return (4, 4, True)
    if 769 <= m <= 960:
        return (5, 4, False)
    if 961 <= m <= 1152:
        return (6, 4, False)
    return None


def _fused_large_run(
    activation, activation_scale, weight, weight_scale, m, ins, eps, cfg
):
    (qw, kw, iqw, ikw, cs, pos, slot, islot, kv, idx, ks, vs, q, iq) = ins
    rt, kw_n, sb = cfg
    _run_compiled(
        _fused_large_launcher(rt, kw_n, sb),
        activation.data_ptr(),
        weight.data_ptr(),
        activation_scale.data_ptr(),
        weight_scale.data_ptr(),
        q.data_ptr(),
        iq.data_ptr(),
        qw.data_ptr(),
        kw.data_ptr(),
        iqw.data_ptr(),
        ikw.data_ptr(),
        cs.data_ptr(),
        pos.data_ptr(),
        slot.data_ptr(),
        islot.data_ptr(),
        kv.data_ptr(),
        idx.data_ptr(),
        ks.data_ptr(),
        vs.data_ptr(),
        m,
        activation_scale.numel() * activation_scale.element_size(),
        iq.stride(0),
        kv.stride(0),
        idx.stride(0),
        cs.shape[0],
        struct.unpack("<i", struct.pack("<f", eps))[0],
        torch.cuda.current_stream(),
    )


def warmup_sglang(device: torch.device) -> None:
    """Eagerly initialize counter pool and compile all SGLang row-major fused/reduce launchers."""
    _counters(device)
    for pairs in (4, 8):
        _fused_launcher(pairs, True)
    for rows in (32, 48, 64):
        _cooperative_launcher(rows, True)
    for rows in (144, 192):
        _k_wave_launcher(rows, True)
    for tp, sk in ((1, 3), (2, 2), (1, 2)):
        _reduce_launcher(tp, sk, True)
    for cfg in ((2, 3, True), (3, 3, True), (4, 4, True), (5, 4, False), (6, 4, False)):
        _fused_large_launcher(*cfg)


def mxfp8_qkv_norm_rope_nvfp4_insert_sglang(
    activation: torch.Tensor,
    activation_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    m: int,
    ins: tuple,
    eps: float,
) -> bool:
    """SGLang row-major NVFP4 KV layout 1-launch fused QKV+insert (1..64, 129..192, 289..1152) and defer+reduce (65..128, 193..288).
    Returns True if handled, False if caller should fall back to unfused GEMM + writer."""
    if not (1 <= m <= 1152):
        return False
    if not _gemm.prequant_code_tile_rows(m, N, K, torch.bfloat16):
        return False
    if m <= FUSED_MAX_ROWS or 129 <= m <= 192:
        _fused(
            activation,
            activation_scale,
            weight,
            weight_scale,
            m,
            *ins,
            eps,
            sglang_layout=True,
        )
        return True
    if m <= 288:
        qkv = _gemm.mxfp8_gemm_shuffled(
            activation,
            activation_scale,
            weight,
            weight_scale,
            torch.bfloat16,
            m,
            defer_reduce=True,
        )
        if isinstance(qkv, _gemm.SkPartials):
            _reduce(qkv, ins, eps, sglang_layout=True)
            return True
        return False
    cfg = _fused_large_cfg(m)
    if cfg is not None:
        _fused_large_run(
            activation, activation_scale, weight, weight_scale, m, ins, eps, cfg
        )
        return True
    return False


# API v2 also exposes the projection entry points through qkv.host.
host = sys.modules[__name__]
