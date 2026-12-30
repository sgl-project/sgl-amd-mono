# SPDX-License-Identifier: Apache-2.0
"""Unit tests for sgl_amd_mono.common.code_addr (CPU import safety and ELF symbol parsing)."""

from __future__ import annotations

import ctypes
import struct
import unittest
from unittest import mock

import sgl_amd_mono.common.code_addr as code_addr


def _build_minimal_elf64(symbols: list[tuple[str, int, int, int]]) -> bytes:
    """Build a minimal 64-bit little-endian ELF with .strtab and .symtab sections."""
    strtab = bytearray(b"\x00")
    symtab = bytearray(24)  # STN_UNDEF
    for name, info, value, size in symbols:
        name_off = len(strtab)
        strtab.extend(name.encode("utf-8") + b"\x00")
        symtab.extend(struct.pack("<IBBHQQ", name_off, info, 0, 1, value, size))

    ehdr_size = 64
    strtab_off = ehdr_size
    symtab_off = strtab_off + len(strtab)
    shoff = symtab_off + len(symtab)

    ehdr = bytearray(ehdr_size)
    ehdr[0:4] = b"\x7fELF"
    struct.pack_into("<Q", ehdr, 0x28, shoff)
    struct.pack_into("<HHH", ehdr, 0x3A, 64, 3, 0)  # shentsize=64, shnum=3

    null_sec = struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    # section 1: SHT_STRTAB (type 3)
    str_sec = struct.pack(
        "<IIQQQQIIQQ", 0, 3, 0, 0, strtab_off, len(strtab), 0, 0, 1, 0
    )
    # section 2: SHT_SYMTAB (type 2), sh_link=1 (.strtab)
    sym_sec = struct.pack(
        "<IIQQQQIIQQ", 0, 2, 0, 0, symtab_off, len(symtab), 1, 0, 8, 24
    )
    return bytes(ehdr + strtab + symtab + null_sec + str_sec + sym_sec)


class TestCodeAddr(unittest.TestCase):
    def test_elf_funcs_extracts_only_nonzero_stt_func_symbols(self):
        """Non-function, zero-size, and non-ELF entries must be skipped rather than corrupting lookup."""
        self.assertEqual(code_addr._elf_funcs(b"not-an-elf-object"), {})
        elf = _build_minimal_elf64(
            [
                ("kernel_alpha", (1 << 4) | 2, 0x1000, 0x240),  # STB_GLOBAL | STT_FUNC
                ("zero_size_fn", (1 << 4) | 2, 0x2000, 0),  # ignored: size == 0
                ("global_data", (1 << 4) | 1, 0x3000, 0x80),  # ignored: STT_OBJECT
                ("kernel_beta", (0 << 4) | 2, 0x4000, 0x100),  # STB_LOCAL | STT_FUNC
            ]
        )
        self.assertEqual(
            code_addr._elf_funcs(elf),
            {"kernel_alpha": (0x1000, 0x240), "kernel_beta": (0x4000, 0x100)},
        )

    def test_all_kernels_propagates_unexpected_callback_errors(self):
        """Unexpected errors inside the ctypes callback must propagate to the caller rather than being swallowed."""
        elf = _build_minimal_elf64([("kernel_alpha", (1 << 4) | 2, 0x1000, 0x240)])
        buf = ctypes.create_string_buffer(elf, len(elf))
        buf_addr = ctypes.addressof(buf)
        delta = 0x50000

        it_lco_t = ctypes.CFUNCTYPE(
            ctypes.c_int, ctypes.c_uint64, code_addr._CB_LCO, ctypes.c_void_p
        )
        info_t = ctypes.CFUNCTYPE(
            ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.c_void_p
        )
        it_exe_t = ctypes.CFUNCTYPE(ctypes.c_int, code_addr._CB_EXE, ctypes.c_void_p)

        @it_exe_t
        def fake_it_exe(cb, data):
            return cb(1, data)

        @it_lco_t
        def fake_it_lco(exe, cb, data):
            return cb(exe, 2, data)

        @info_t
        def fake_info(lco, attr, out_ptr):
            if attr in (2, 4):
                ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_uint32))[0] = 2
            elif attr == 5:
                ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_uint64))[0] = buf_addr
            elif attr == 6:
                ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_uint64))[0] = len(elf)
            elif attr == 8:
                ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_int64))[0] = delta
            return 0

        table = (ctypes.c_void_p * 7)()
        table[3] = ctypes.cast(fake_it_lco, ctypes.c_void_p)
        table[4] = ctypes.cast(fake_info, ctypes.c_void_p)
        table[6] = ctypes.cast(fake_it_exe, ctypes.c_void_p)

        with mock.patch.object(code_addr, "_table", return_value=table):
            self.assertEqual(
                code_addr.all_kernels(),
                {"kernel_alpha": [(0x1000 + delta, 0x240)]},
            )
            with (
                mock.patch.object(
                    code_addr, "_elf_funcs", side_effect=RuntimeError("boom")
                ),
                self.assertRaisesRegex(RuntimeError, "boom"),
            ):
                code_addr.all_kernels()


if __name__ == "__main__":
    unittest.main()
