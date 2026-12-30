# SPDX-License-Identifier: Apache-2.0
"""Device address and size of loaded GPU kernels via ROCr's loader extension.

Reads each in-memory agent code object's ELF symbol table plus its ROCr load
delta so layer launches can prefetch kernel code.
"""

from __future__ import annotations

import ctypes
import functools
import struct

_CB_EXE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p)
_CB_LCO = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p
)


@functools.cache
def _hsa() -> ctypes.CDLL:
    return ctypes.CDLL("libhsa-runtime64.so.1")


@functools.cache
def _table() -> ctypes.Array[ctypes.c_void_p]:
    table = (ctypes.c_void_p * 7)()
    rc = _hsa().hsa_system_get_major_extension_table(
        ctypes.c_uint16(0x201),
        ctypes.c_uint16(1),
        ctypes.c_size_t(ctypes.sizeof(table)),
        table,
    )
    assert rc == 0, f"hsa_system_get_major_extension_table failed with rc={rc}"
    return table


def _elf_funcs(elf: bytes) -> dict[str, tuple[int, int]]:
    if elf[:4] != b"\x7fELF":
        return {}
    shoff = struct.unpack_from("<Q", elf, 0x28)[0]
    shentsize, shnum, _ = struct.unpack_from("<HHH", elf, 0x3A)
    secs = [
        struct.unpack_from("<IIQQQQIIQQ", elf, shoff + i * shentsize)
        for i in range(shnum)
    ]
    out: dict[str, tuple[int, int]] = {}
    for s in secs:
        if s[1] == 2:  # SHT_SYMTAB
            st = secs[s[6]]
            for j in range(s[5] // 24):
                nm, info, _, _, val, sz = struct.unpack_from(
                    "<IBBHQQ", elf, s[4] + j * 24
                )
                if info & 0xF == 2 and sz:  # STT_FUNC
                    end = elf.index(b"\0", st[4] + nm)
                    out[elf[st[4] + nm : end].decode()] = (val, sz)
    return out


def all_kernels() -> dict[str, list[tuple[int, int]]]:
    """Return ``{symbol: [(device_addr, size_bytes), ...]}`` for all loaded code objects."""
    t = _table()
    it_exe = ctypes.CFUNCTYPE(ctypes.c_int, _CB_EXE, ctypes.c_void_p)(t[6])
    it_lco = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, _CB_LCO, ctypes.c_void_p)(
        t[3]
    )
    info = ctypes.CFUNCTYPE(
        ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.c_void_p
    )(t[4])
    found: dict[str, list[tuple[int, int]]] = {}
    callback_error: list[BaseException] = []

    def lco_cb(exe: int, lco: int, data: int) -> int:
        try:
            kind, stype = ctypes.c_uint32(), ctypes.c_uint32()
            base, size, delta = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_int64()
            info(lco, 2, ctypes.byref(kind))
            info(lco, 4, ctypes.byref(stype))
            if kind.value != 2 or stype.value != 2:  # in-memory agent code objects only
                return 0
            info(lco, 5, ctypes.byref(base))
            info(lco, 6, ctypes.byref(size))
            info(lco, 8, ctypes.byref(delta))
            elf = ctypes.string_at(base.value, size.value)
            try:
                funcs = _elf_funcs(elf)
            # skip non-ELF or truncated code objects
            except (struct.error, ValueError, UnicodeDecodeError, IndexError):
                pass
            else:
                for name, (val, sz) in funcs.items():
                    found.setdefault(name, []).append((val + delta.value, sz))
            return 0
        except (
            BaseException
        ) as exc:  # ctypes swallows exceptions escaping CFUNCTYPE callbacks
            callback_error.append(exc)
            return 1

    lcb = _CB_LCO(lco_cb)

    def exe_cb(exe: int, data: int) -> int:
        if callback_error:
            return 1
        rc_lco = it_lco(exe, lcb, None)
        return 1 if callback_error else rc_lco

    ecb = _CB_EXE(exe_cb)
    rc = it_exe(ecb, None)
    if callback_error:
        raise callback_error[0]
    assert rc == 0, f"hsa executable iterator failed with rc={rc}"
    return found
