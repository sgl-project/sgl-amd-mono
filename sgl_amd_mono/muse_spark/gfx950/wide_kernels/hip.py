# SPDX-License-Identifier: Apache-2.0
"""Build and load the gfx950 code objects used by Muse Spark verify.

Each kernel takes one packed argument struct. The device kernels need no torch registration or C++ extension.
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import torch
from filelock import FileLock

from sgl_amd_mono.common.hip_ext import cache_dir
from sgl_amd_mono.common.peer import hip_runtime as _peer_hip_runtime

_HIP_LAUNCH_PARAM_BUFFER_POINTER = ctypes.c_void_p(1)
_HIP_LAUNCH_PARAM_BUFFER_SIZE = ctypes.c_void_p(2)
_HIP_LAUNCH_PARAM_END = ctypes.c_void_p(3)


@functools.lru_cache(maxsize=1)
def _hip_rt():
    lib = _peer_hip_runtime()
    lib.hipModuleLoad.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
    lib.hipModuleLoad.restype = ctypes.c_int
    lib.hipModuleGetFunction.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_char_p,
    ]
    lib.hipModuleGetFunction.restype = ctypes.c_int
    lib.hipModuleLaunchKernel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.hipModuleLaunchKernel.restype = ctypes.c_int
    return lib


@functools.cache
def _compiler():
    return subprocess.check_output(["hipcc", "--version"])


def _compile(source: Path, flags: tuple[str, ...], headers: tuple[Path, ...]) -> Path:
    flags = ("--genco", "--offload-arch=gfx950", "-O3", *flags)
    key = hashlib.sha256(_compiler())
    key.update(repr(flags).encode())
    key.update(source.read_bytes())
    for path in headers:
        key.update(hashlib.sha256(path.read_bytes()).digest())
    root = cache_dir() / "muse_spark" / "gfx950"
    root.mkdir(parents=True, exist_ok=True)
    co = root / f"{source.stem}_{key.hexdigest()[:20]}.hsaco"
    with FileLock(str(co) + ".lock"):
        if not co.is_file():
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                target = Path(tmp) / co.name
                cmd = ["hipcc", *flags, str(source), "-o", str(target)]
                result = subprocess.run(cmd, capture_output=True, text=True)
                if result.returncode:
                    raise RuntimeError(f"{source.name}: hipcc failed: {result.stderr}")
                os.replace(target, co)
    return co


@functools.cache
def load(device: int, source: Path, names: tuple[str, ...], *, flags=(), headers=()):
    """Load once per device, outside graph capture, and retain the module."""
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"first load of {source.name} during capture")
        co = _compile(source, flags, headers)
        lib = _hip_rt()
        mod = ctypes.c_void_p()
        err = lib.hipModuleLoad(ctypes.byref(mod), os.fsencode(co))
        if err:
            raise RuntimeError(f"hipModuleLoad({co}) failed: {err}")
        functions = {}
        for name in names:
            fn = ctypes.c_void_p()
            err = lib.hipModuleGetFunction(ctypes.byref(fn), mod, name.encode())
            if err:
                raise RuntimeError(f"hipModuleGetFunction({name}) failed: {err}")
            functions[name] = fn
        return mod, functions


def launch_struct(fn, grid, block, args_struct, stream_ptr: int) -> None:
    lib = _hip_rt()
    size = ctypes.c_size_t(ctypes.sizeof(args_struct))
    extra = (ctypes.c_void_p * 5)(
        _HIP_LAUNCH_PARAM_BUFFER_POINTER,
        ctypes.cast(ctypes.byref(args_struct), ctypes.c_void_p),
        _HIP_LAUNCH_PARAM_BUFFER_SIZE,
        ctypes.cast(ctypes.byref(size), ctypes.c_void_p),
        _HIP_LAUNCH_PARAM_END,
    )
    err = lib.hipModuleLaunchKernel(
        fn,
        grid[0],
        grid[1],
        grid[2],
        block[0],
        block[1],
        block[2],
        0,
        ctypes.c_void_p(stream_ptr),
        None,
        extra,
    )
    if err != 0:
        raise RuntimeError(f"hipModuleLaunchKernel failed: {err}")
