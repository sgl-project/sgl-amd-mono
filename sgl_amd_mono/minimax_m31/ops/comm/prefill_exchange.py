# SPDX-License-Identifier: Apache-2.0
"""One eager prefill lane and an optional pair with disjoint SDMA engines."""

import torch
import torch.distributed as dist

from ...gfx950.stages.prefill_exchange import warmup_qkv_peer_slab
from .sequence import SdmaSeqParallelHandoffs
from .sequence_handoffs import H, SeqParallelHandoffs, shard


def _runtime_error(group, device, paired):
    """Check all ranks before allocating shared buffers or waiting on peers."""
    import ctypes
    import os

    from ...gfx950 import launch
    from ...gfx950.launch import exchange
    from . import sdma_hsa_runtime

    def address(symbol):
        return ctypes.cast(symbol, ctypes.c_void_p).value

    error = None
    try:
        torch_lib = ctypes.CDLL(torch._C.__file__, mode=os.RTLD_NOLOAD)
        handles = [launch.ipc_runtime()]
        if paired:
            handles.append(sdma_hsa_runtime.hip())
            if address(sdma_hsa_runtime.hsa().hsa_init) != address(torch_lib.hsa_init):
                raise RuntimeError("SDMA and PyTorch selected different HSA runtimes")

        stream = torch.cuda.Stream(device=device)
        stream.synchronize()
        for lib in handles:
            # Ordinal alone can match even with the wrong runtime on device 0.
            if address(lib.hipGetDevice) != address(torch_lib.hipGetDevice):
                raise RuntimeError("IPC and PyTorch selected different HIP runtimes")
            ordinal = ctypes.c_int(-1)
            rc = lib.hipGetDevice(ctypes.byref(ordinal))
            stream_rc = lib.hipStreamQuery(ctypes.c_void_p(stream.cuda_stream))
            if rc or ordinal.value != device.index or stream_rc:
                raise RuntimeError(
                    f"HIP IPC verification failed {rc=} {stream_rc=} "
                    f"ordinal={ordinal.value} expected={device.index}"
                )
    except Exception as exc:
        error = repr(exc)
    errors = exchange(error, dist.get_rank(group), group)
    return next((error for error in errors if error), None)


class PrefillExchange:
    def __init__(self, group, projection, experts, max_rows, paired):
        self.rank = dist.get_rank(group)
        self.projection, self.experts = projection, experts
        self.args = (self.rank, group, projection.weight.device)
        self.max_rows, self.paired = max_rows, paired
        self.single = SeqParallelHandoffs(*self.args, max_rows)
        self.dual = []

    def warm_up(self):
        self.single.warm_up(
            self.projection.weight, self.projection.scales, self.experts
        )
        warmup_qkv_peer_slab(self.projection.weight.device)
        if self.paired and not self.dual:
            for engines in ((2, 4, 6), (3, 5, 7)):
                self.dual.append(
                    SdmaSeqParallelHandoffs(
                        *self.args, self.max_rows // 2, preferred_engines=engines
                    )
                )

    def blocker(self, x):
        if x.dtype != torch.bfloat16 or x.ndim != 2 or x.shape[1] != H:
            return f"expected a BF16 activation with {H} columns"
        if torch.cuda.is_current_stream_capturing():
            return "sequence-parallel handoffs require eager execution"
        return None

    def __call__(self, x):
        return shard(x, self.rank)

    def close(self):
        for lane in reversed(self.dual):
            lane.close()
        self.single.close()
