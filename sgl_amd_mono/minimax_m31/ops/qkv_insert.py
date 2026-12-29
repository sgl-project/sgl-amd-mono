# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Dispatch row-major MXFP8 QKV with fused normalization and NVFP4 cache writes.

Counter storage is separated by device, stream and graph capture."""

import ctypes
import functools
import struct
import threading

import torch

from . import mxfp8_linear as _gemm
from .attention import pages
from .attention.kernels import qkv as _kernel
from .attention.kernels import qkv_fused_large as _fused_large
from .attention.kernels import qkv_reduce_insert as _reduce_insert
from .attention.kernels import qkv_writer as writer
from .common.hip_runtime import load_hip_runtime
from .common.launch import run_compiled

N, K = _kernel.N, _kernel.K
# One launch through 64 rows: the last arriver at 1-16, cooperative eight-row owners at 17-64.
FUSED_MAX_ROWS = 64


@functools.cache
def _fused_launcher(rows: int):
    return _kernel.compile_qkv_insert(rows)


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
    lib = load_hip_runtime()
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
):
    slab = torch.empty(
        (2 if m >= 129 else 3, m, N),
        dtype=torch.float32,
        device=activation.device,
    )
    if m <= 16:
        launcher = _fused_launcher(8 if m <= 8 else 16)
    elif m <= 64:
        launcher = _fused_launcher((m + 15) // 16 * 16)
    else:
        launcher = _fused_launcher(144 if m <= 144 else 192)
    run_compiled(
        launcher,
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
def _reduce_launcher(tp: int, sk: int):
    return _reduce_insert.compile_reduce_insert(tp, sk)


def _reduce(qkv, ins, eps):
    slab, sk = qkv.tmp, qkv.split_k
    (qw, kw, iqw, ikw, cs, pos, slot, islot, kv, idx, ks, vs, q, iq) = ins
    m = slab.shape[1]
    # One pair per norm wave for three K partitions (65-128 rows).
    # Split-2 retains one pair above 176, two at 129-176.
    tp = 1 if sk == 3 or m > 176 else 2
    run_compiled(
        _reduce_launcher(tp, sk),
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
    return _fused_large.compile_qkv_fused_kw(rt, kw, sb)


def _fused_large_cfg(m: int):
    """The fused QKV + insert launch's configuration for 289 to 1152 rows (SGLang layout)."""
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
    run_compiled(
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
    for rows in (8, 16, 32, 48, 64, 144, 192):
        _fused_launcher(rows)
    for tp, sk in ((1, 3), (2, 2), (1, 2)):
        _reduce_launcher(tp, sk)
    for cfg in ((2, 3, True), (3, 3, True), (4, 4, True), (5, 4, False), (6, 4, False)):
        _fused_large_launcher(*cfg)


def _try_insert(
    activation: torch.Tensor,
    activation_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    m: int,
    ins: tuple,
    eps: float,
) -> bool | torch.Tensor:
    """SGLang row-major NVFP4 KV layout 1-launch fused QKV+insert (1..64, 129..192, 289..1152) and defer+reduce (65..128, 193..288).
    Return True for a completed insert, the projection for the unfused writer, or False before launching."""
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
            _reduce(qkv, ins, eps)
            return True
        return qkv
    cfg = _fused_large_cfg(m)
    if cfg is not None:
        _fused_large_run(
            activation, activation_scale, weight, weight_scale, m, ins, eps, cfg
        )
        return True
    return False


def _main_pages(k, v):
    slab = pages.main_slab(k, v)
    if slab is None or not slab.is_cuda:
        return None
    return slab.view(-1, 2, 128, 72)


def _index_pages(index, main):
    if (
        index.payload.size(0) != main.size(0)
        or index.payload.device != main.device
        or index.payload.data_ptr() % 16
    ):
        return None
    try:
        return pages.index_pages(index)
    except ValueError:
        return None


def prepare(cos_sin):
    """Project QKV, normalize and rotate, then write NVFP4 pages.

    attention/mxfp8_qkv_norm_rope_insert_n2560_k6144_rot64_p128 checks
    exact query values and packed KV bytes for the BF16 writer."""
    if (
        cos_sin.ndim != 2
        or cos_sin.shape[1] != 64
        or cos_sin.dtype not in (torch.bfloat16, torch.float32)
        or not cos_sin.is_contiguous()
    ):
        return "expected a contiguous BF16 or FP32 cosine/sine table with 64 columns"
    return QkvInsert(cos_sin)


class QkvInsert:
    """Pair one rotary table with a fused projection or its unfused writer."""

    def __init__(self, cos_sin):
        self.trig = cos_sin.to(torch.bfloat16)
        self.unit = torch.ones(1, device=cos_sin.device, dtype=torch.float32)

    def warm_up(self):
        warmup_sglang(self.trig.device)
        writer.compile_writer(True)
        writer.compile_writer(False)

    @staticmethod
    def _pages(caches):
        k, v, index = caches
        main = _main_pages(k, v)
        if main is None:
            return None, None
        return main, _index_pages(index, main)

    def blocker(self, linear, x, pos, slots, weights, eps, caches):
        main, index = self._pages(caches)
        if main is None or index is None or main.device != self.trig.device:
            return "expected contiguous main and index NVFP4 pages"
        return self._metadata(linear, x, pos, slots, weights)

    def _metadata(self, linear, x, pos, slots, weights):
        if linear.weight.shape != (2560, 6144) or any(
            t.device != self.trig.device or not t.is_contiguous()
            for t in (linear.weight, linear.scales)
        ):
            return "unsupported QKV weight layout"
        n = x[2] if isinstance(x, tuple) else x.shape[0]
        return self._writer_blocker(n, pos, slots, weights) or linear.blocker(x)

    def _writer_blocker(self, n, pos, slots, weights):
        if (
            slots is None
            or pos.shape != (n,)
            or slots.shape != (n,)
            or pos.dtype not in (torch.int32, torch.int64)
            or slots.dtype not in (torch.int32, torch.int64)
            or len(weights) != 4
            or any(w.shape != (128,) or w.dtype != torch.bfloat16 for w in weights)
            or any(
                t.device != self.trig.device or not t.is_contiguous()
                for t in (*weights, pos, slots)
            )
        ):
            return "unsupported positions, slots or QKV weights"
        return None

    def _targets(self, pos, slots, weights, caches):
        main, index = self._pages(caches)
        if main is None or index is None or main.device != self.trig.device:
            return None
        slots = slots.long()
        return (
            *weights,
            self.trig,
            pos.long(),
            slots,
            slots,
            main,
            index,
            self.unit,
            self.unit,
        )

    def write_projected(
        self, projected, pos, slots, weights, eps, caches, *, fp8_index
    ):
        """Use the same post-GEMM writer on the prefill or sequence-parallel projection."""
        if (
            projected.ndim != 2
            or projected.shape[1] != 2560
            or projected.dtype != torch.bfloat16
            or projected.device != self.trig.device
            or not 0 < projected.shape[0] <= 262144
            or self._writer_blocker(projected.shape[0], pos, slots, weights)
        ):
            return None
        targets = self._targets(pos, slots, weights, caches)
        if targets is None:
            return None
        return writer.run_writer(
            projected.contiguous(), targets, eps, fp8_index=fp8_index
        )

    def __call__(self, linear, x, pos, slots, weights, eps, caches):
        if self._metadata(linear, x, pos, slots, weights):
            return None
        targets = self._targets(pos, slots, weights, caches)
        if targets is None:
            return None
        raw = False
        if (
            isinstance(x, tuple)
            and 1 <= x[2] <= 1152
            and x[0].shape[0] >= 16
            and eps >= 2.0**-126
        ):
            q = torch.empty((x[2], 2048), device=self.trig.device, dtype=torch.bfloat16)
            iq = torch.empty(
                (x[2], 128), device=self.trig.device, dtype=torch.float8_e4m3fn
            )
            raw = _try_insert(
                x[0],
                x[1],
                linear.weight,
                linear.scales,
                x[2],
                (*targets, q, iq),
                eps,
            )
            if raw is True:
                # The fused cache insert makes all three BF16 side outputs dead.
                placeholder = q.new_empty((x[2], 128))
                return q, placeholder, placeholder, iq, placeholder
        if raw is False:
            raw = linear(x)
        return writer.run_writer(raw, targets, eps)
