# SPDX-License-Identifier: Apache-2.0
"""What GLM-5.3's gfx942 kernel has beyond ``common.ops``
(``sgl_amd_mono/glm53/gfx942/isa.py``), one device function at a time on one gfx942
GPU, against references computed with torch on the CPU. No weights, no TP group. The
helpers the kernel takes from ``common.ops`` (the two matrix products, ``xred``, the
FP8 decode, ``fp8_pack4``, ``fp8_roundtrip``) are ``test_common_gfx942.py``'s. The
CI's nodes are gfx950: run both by hand on a gfx942 card.

  pack     ``fp8_pack2`` on every FNUZ value, the value half-way between two
           neighbours and its two f32 neighbours, and zeros and tiny values of both
           signs: the bytes of torch's ``float8_e4m3fnuz`` cast (round to nearest
           even, no 0x80 for a finite value), and a zero high half.
  edges    what the conversion stores past the largest FNUZ value (240), for
           infinities and for NaN, printed byte by byte: alone, and after
           ``fp8_saturate``, which the kernel applies to the MLA cache rows it packs
           without a scale. After it a finite value never becomes the NaN byte; an
           infinity and a NaN do.
  cache    ``fp8_saturate`` and the conversion on every bf16 value against SGLang's
           FP8 MLA cache writer (``set_mla_kv_buffer_triton_fp8_quant``), which casts
           a bf16 row without a scale: the same byte for each of the 65,536.
  head     ``head_sums``, the indexer's sum of a row's two head halves over the lane
           rows, for one row and for two: the documented order of additions, bit for
           bit.
"""

import sys
from pathlib import Path

import pytest
import torch

if not (
    torch.cuda.is_available()
    and torch.version.hip
    and "gfx942" in torch.cuda.get_device_properties(0).gcnArchName
):
    pytest.skip("needs a gfx942 GPU", allow_module_level=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from glm53_gfx942 import isa_kernels as K  # noqa: E402

FNUZ = torch.float8_e4m3fnuz
NAN_BYTE = 0x80
# the FNUZ value of every byte; byte 0x80 is NaN
VALUES = torch.arange(256, dtype=torch.uint8).view(FNUZ).float()
FNUZ_MAX = 240.0


def _u32(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.int64) & 0xFFFFFFFF


def _bytes(words: torch.Tensor, n: int) -> torch.Tensor:
    """The low ``n`` bytes of each int32 word, lowest first: [..., n] int64."""
    w = _u32(words)
    return torch.stack([(w >> (8 * k)) & 0xFF for k in range(n)], dim=-1)


def _same_floats(got: torch.Tensor, ref: torch.Tensor) -> bool:
    """Bit for bit, any NaN equal to any NaN."""
    nan = torch.isnan(ref)
    return bool(
        torch.equal(torch.isnan(got), nan)
        and torch.equal(
            got[~nan].contiguous().view(torch.int32),
            ref[~nan].contiguous().view(torch.int32),
        )
    )


def _run_conv(probes: torch.Tensor):
    """The conversion kernel on f32 ``probes``: per probe i the kernel packs probes
    i, i + 1, as they are and saturated. Returns ([n, CONV_WORDS] int32, the probes
    padded with zeros to whole waves)."""
    n = -(-probes.numel() // 64) * 64
    p = torch.zeros(n, dtype=torch.float32)
    p[: probes.numel()] = probes
    f = torch.stack([p, torch.roll(p, -1)], dim=1).contiguous()
    out = torch.zeros(n * K.CONV_WORDS, dtype=torch.int32, device="cuda")
    fd = f.cuda()
    K.build_conv(n // 64)(fd.data_ptr(), out.data_ptr())
    torch.cuda.synchronize()
    return out.cpu().view(n, K.CONV_WORDS), p


def _in_range_probes() -> torch.Tensor:
    v = VALUES[~torch.isnan(VALUES)]
    pos = torch.sort(v[v >= 0]).values.double()
    mid = (pos[:-1] + pos[1:]) / 2
    midf = mid.float()
    up = torch.nextafter(midf, torch.tensor(float("inf")))
    down = torch.nextafter(midf, torch.tensor(-float("inf")))
    tiny = torch.tensor(
        [0.0, 1e-12, 2.0**-12, 2.0**-11, 1.5 * 2.0**-11, 2.0**-10, 1e-30, 1e-45]
    )
    mags = torch.cat([pos.float(), midf, up, down, tiny])
    return torch.cat([mags, -mags])


def test_fp8_pack2_rounds_to_nearest_even_and_never_writes_nan():
    probes = _in_range_probes()
    out, p = _run_conv(probes)
    ref = p.to(FNUZ).view(torch.uint8).to(torch.int64)
    assert not (ref == NAN_BYTE).any()  # torch's own cast of these finite values
    got2 = _bytes(out[:, 0], 4)
    bad = (got2[:, 0] != ref).nonzero().flatten()[:8].tolist()
    assert not bad, [(float(p[i]), hex(int(got2[i, 0])), hex(int(ref[i]))) for i in bad]
    assert torch.equal(got2[:, 1], torch.roll(ref, -1)), "fp8_pack2: second byte"
    held = _bytes(out[:, 1], 2)
    assert torch.equal(held, got2[:, :2]), "fp8_saturate changes nothing in range"
    assert not got2[:, 2:].any(), "fp8_pack2: the high half is zero"


def test_unscaled_conversion_is_saturated():
    inf = float("inf")
    mags = [240.0, 241.0, 244.0, 247.9, 248.0, 248.1, 250.0, 256.0, 448.0, 1e3, 1e30]
    mags += [3.0e38, inf]
    probes = torch.tensor(mags + [-m for m in mags] + [float("nan")])
    out, p = _run_conv(probes)
    n = probes.numel()
    raw = _bytes(out[:, 0], 1)[:n, 0]
    held = _bytes(out[:, 1], 1)[:n, 0]
    cast = probes.to(FNUZ).view(torch.uint8).to(torch.int64)
    print("\nFP8 conversion past the FNUZ range on this card")
    print("  value: the instruction alone | after fp8_saturate | torch's cast")
    for x, r, h, t in zip(probes.tolist(), raw.tolist(), held.tolist(), cast.tolist()):
        print(f"  {x!r:>24}: 0x{r:02x} | 0x{h:02x} | 0x{t:02x}")
    finite = torch.isfinite(probes)
    # a finite value never becomes the NaN byte: it is the largest FNUZ value of its
    # sign from 240 on
    edge = torch.where(probes > 0, torch.tensor(0x7F), torch.tensor(0xFF))
    assert torch.equal(held[finite], edge[finite]), "fp8_saturate, then fp8_pack2"
    # an infinity and a NaN are left to the conversion, which stores the NaN byte
    assert (held[~finite] == NAN_BYTE).all(), "an infinity and a NaN: the NaN byte"
    # why fp8_saturate exists: the instruction alone turns a finite value into the
    # NaN byte once it rounds past 240. Not asserted (it is the card's behaviour),
    # only reported with the table above
    lost = [
        x
        for x, r in zip(probes[finite].tolist(), raw[finite].tolist())
        if r == NAN_BYTE
    ]
    print(f"  the instruction alone stores the NaN byte for: {lost}")


def _bf16_bits() -> torch.Tensor:
    """Every bf16 bit pattern, in order, as int16."""
    bits = torch.arange(1 << 16, dtype=torch.int64)
    return torch.where(bits >= 1 << 15, bits - (1 << 16), bits).to(torch.int16)


def test_an_unscaled_cache_row_is_written_as_sglang_writes_it():
    mla = pytest.importorskip("sglang.kernels.ops.kvcache.mla_buffer")
    write = getattr(mla, "set_mla_kv_buffer_triton_fp8_quant", None)
    if write is None:
        pytest.skip("this SGLang has no set_mla_kv_buffer_triton_fp8_quant")
    bits = _bf16_bits()
    n = bits.numel()
    # a bf16 is the top half of the f32 that holds its value: the bits as they are
    values = (bits.to(torch.int32) * 65536).view(torch.float32)
    out, _ = _run_conv(values)
    ours = _bytes(out[:, 1], 1)[:n, 0]
    # SGLang's writer on rows of a 512-wide NoPE part and a 64-wide RoPE part, as
    # its memory pool calls it (slot 0 is the reserved one): every value 8 times in
    # the first, once in the second
    nope, rope = 512, 64
    rows = n // rope
    k = bits.view(torch.bfloat16)
    k_nope = k.repeat(rows * nope // n).view(rows, nope).contiguous().cuda()
    k_rope = k.view(rows, rope).contiguous().cuda()
    cache = torch.zeros(rows + 1, 1, nope + rope, dtype=torch.uint8, device="cuda")
    loc = torch.arange(1, rows + 1, device="cuda")
    write(cache, loc, k_nope, k_rope, FNUZ)
    torch.cuda.synchronize()
    got = cache[1:, 0].cpu().to(torch.int64)
    theirs = got[:, nope:].reshape(-1)
    assert torch.equal(got[:, :nope].reshape(-1), theirs.repeat(rows * nope // n))
    # what SGLang stores: a finite value past 240 as the largest FNUZ value of its
    # sign, an infinity and a NaN as the NaN byte, either zero as 0x00
    past = torch.isfinite(values) & (values.abs() > FNUZ_MAX)
    edge = torch.where(values > 0, torch.tensor(0x7F), torch.tensor(0xFF))
    assert torch.equal(theirs[past], edge[past])
    assert (theirs[~torch.isfinite(values)] == NAN_BYTE).all()
    assert (theirs[values == 0] == 0).all()
    # and the launch's bytes are the same, for every bf16 value
    bad = (ours != theirs).nonzero().flatten()
    assert not bad.numel(), (
        f"{bad.numel()} of {n} bf16 values differ, the first: "
        + ", ".join(
            f"0x{int(bits[i]) & 0xFFFF:04x} ours 0x{int(ours[i]):02x} "
            f"SGLang 0x{int(theirs[i]):02x}"
            for i in bad[:8].tolist()
        )
    )


@pytest.mark.parametrize("rows", [1, 2])
def test_head_sums_is_the_documented_sum(rows):
    g = torch.Generator().manual_seed(11 + rows)
    v = torch.randn(rows, 2, 64, generator=g)
    out = torch.zeros(64, dtype=torch.int32, device="cuda")
    vd = v.cuda()
    K.build_head_sums(rows)(vd.data_ptr(), out.data_ptr())
    torch.cuda.synchronize()
    got = out.cpu().view(torch.float32)
    q = v.view(rows, 2, 4, 16)  # [row, head half, lane row, lane of the row]
    half = (q[:, :, 0] + q[:, :, 1]) + (q[:, :, 2] + q[:, :, 3])
    score = half[:, 0] + half[:, 1]
    want = torch.stack([score[0], score[0], score[-1], score[-1]]).reshape(64)
    assert _same_floats(got, want)
