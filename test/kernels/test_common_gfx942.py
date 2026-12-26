# SPDX-License-Identifier: Apache-2.0
"""The ``common.ops`` / ``common.mx`` helpers a gfx942 kernel takes in place of the
gfx950 instructions it lacks, one device function at a time on one gfx942 GPU
(MI300X), against references computed on the CPU. No weights, no TP group. The CI's
nodes are gfx950: run this by hand on a gfx942 card.

  arch      what ``common.arch`` reads from the card, and that its grid fits.
  decode    ``fp8_to_bf16x8``, ``fp8_words_to_bf16`` and ``fp8_roundtrip`` on all 256
            bytes: the FNUZ value of each (0x80 is NaN), bit for bit.
  pack      ``fp8_pack4`` and ``fp8_roundtrip`` on every FNUZ value, the value half-way
            between two neighbours and its two f32 neighbours, zeros and tiny values of
            both signs: round to nearest even, no NaN byte for a value in range.
  edges     what the conversion alone stores past the largest FNUZ value (240), for
            the infinities and for NaN, printed byte by byte; after ``fnuz_saturate``
            no value but a NaN becomes the NaN byte, and after ``mx.clamp_fp8`` every
            byte is one OCP E4M3 holds too.
  products  ``mfma_bf16`` (two K 16 MFMAs), ``mfma_fp8`` and ``mfma_fp8_k128`` (four K
            32 FP8 MFMAs): on small exactly representable values the float64 product
            bit for bit, so every K is multiplied exactly once; on random values
            within f32 summation error (the order of the sum is the instructions').
  lanes     ``xred``, ``wave_sum`` and ``butterfly`` against the same operations in
            the same order, bit for bit, in every wave of a CTA; ``permlane_swap`` and
            the two scans that take it stop the trace of a gfx942 kernel.
"""

import sys
import traceback
from pathlib import Path

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.version.hip
        and "gfx94" in torch.cuda.get_device_properties(0).gcnArchName
    ),
    reason="needs a gfx942 GPU",
)

NAN_BYTE = 0x80
FNUZ_MAX = 240.0
THREADS, WAVE = 512, 64


def _fnuz_values() -> torch.Tensor:
    """The value of each FNUZ byte, from the format: sign, 4 exponent bits (bias 8),
    3 mantissa bits; 0x80 is NaN and there is no -0."""
    b = np.arange(256)
    e, m = (b >> 3) & 0xF, b & 7
    mag = np.where(e == 0, m * 2.0**-10, (1 + m / 8) * 2.0 ** (e - 8.0))
    v = np.where(b >= 128, -mag, mag)
    v[NAN_BYTE] = np.nan
    return torch.from_numpy(v).float()


VALUES = _fnuz_values()


def _fnuz_bytes(x: torch.Tensor) -> torch.Tensor:
    """The FNUZ byte of each finite f32 no larger than 240 in magnitude: the nearest
    value, a tie to the even byte; a value that rounds to zero is byte 0."""
    pos = VALUES[:128].double()
    mag = x.double().abs()
    hi = torch.searchsorted(pos, mag).clamp(max=127)
    lo = (hi - 1).clamp(min=0)
    dlo, dhi = mag - pos[lo], pos[hi] - mag
    pick = torch.where((dlo < dhi) | ((dlo == dhi) & (lo % 2 == 0)), lo, hi)
    return torch.where((x < 0) & (pick != 0), pick + 128, pick)


def _k():
    sys.path.insert(0, str(Path(__file__).resolve().parent / "common"))
    import gfx942_kernels

    return gfx942_kernels


def _run(name: str, src: torch.Tensor, words: int, blocks: int = 1) -> torch.Tensor:
    """Kernel ``name`` on int32 words ``src``: its ``words`` output words."""
    assert src.dtype == torch.int32
    out = torch.zeros(words, dtype=torch.int32, device="cuda")
    dev = src.contiguous().cuda()
    launch = _k().build(name, blocks)
    launch(dev.data_ptr(), out.data_ptr(), stream=torch.cuda.current_stream())
    torch.cuda.synchronize()
    return out.cpu()


def _i32(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int32).reshape(-1)


def _bytes(words: torch.Tensor) -> torch.Tensor:
    """The four bytes of each int32 word, lowest first: [..., 4] int64."""
    return words.contiguous().view(torch.uint8).reshape(*words.shape, 4).long()


def _same_floats(got: torch.Tensor, ref: torch.Tensor) -> bool:
    """Bit for bit, any NaN equal to any NaN."""
    nan = torch.isnan(ref)
    return bool(
        torch.equal(torch.isnan(got), nan)
        and torch.equal(_i32(got[~nan].float()), _i32(ref[~nan].float()))
    )


def _probes(values: torch.Tensor, per: int):
    """``values`` padded with zeros to whole waves of ``per`` f32 a probe: (the padded
    f32 [n, per], the blocks they take)."""
    n = -(-values.numel() // (per * WAVE)) * WAVE
    p = torch.zeros(n * per, dtype=torch.float32)
    p[: values.numel()] = values
    return p.view(n, per), n // WAVE


def _in_range_probes() -> torch.Tensor:
    pos = torch.sort(VALUES[:128]).values.double()
    midf = ((pos[:-1] + pos[1:]) / 2).float()
    up = torch.nextafter(midf, torch.tensor(float("inf")))
    down = torch.nextafter(midf, torch.tensor(-float("inf")))
    tiny = torch.tensor(
        [0.0, 1e-12, 2.0**-12, 2.0**-11, 1.5 * 2.0**-11, 2.0**-10, 1e-30, 1e-45]
    )
    mags = torch.cat([pos.float(), midf, up, down, tiny])
    return torch.cat([mags, -mags])


# ---------------------------------------------------------------- arch
def test_arch_reads_the_card_and_its_grid_fits():
    from sgl_amd_mono.common import arch

    props = torch.cuda.get_device_properties(0)
    print(f"\n{props.name}: {props.gcnArchName}, {props.multi_processor_count} CUs")
    assert arch.ARCH == props.gcnArchName.split(":")[0]
    assert arch.GFX942 and not arch.GFX1250
    assert (arch.WAVE, arch.BLOCKS) == (64, 256)
    # one CTA a compute unit: SGLang refuses a card with fewer than the grid
    assert props.multi_processor_count >= arch.BLOCKS


# ---------------------------------------------------------------- FP8 conversions
def test_the_reference_table_is_torchs_fnuz():
    cast = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fnuz).float()
    assert _same_floats(cast, VALUES)
    assert float(VALUES[~torch.isnan(VALUES)].max()) == FNUZ_MAX


def test_fp8_decode_is_fnuz():
    n = 4 * WAVE  # 8 bytes a probe; each pass over the 256 bytes starts one later,
    j = torch.arange(8 * n)  # so every byte takes every position of a probe
    stream = ((j + j // 256) % 256).to(torch.uint8)
    ref = VALUES[stream.long()].view(n, 8)
    for name in ("fp8_to_bf16x8", "fp8_words_to_bf16"):
        out = _run(name, _i32(stream), 4 * n, blocks=n // WAVE)
        got = out.view(torch.bfloat16).float().view(n, 8)
        assert _same_floats(got, ref), name
    # fp8_roundtrip decodes what it packed: the values come back
    vals, blocks = _probes(VALUES[~torch.isnan(VALUES)], 2)
    back = _run("fp8_roundtrip", _i32(vals), vals.numel(), blocks)
    assert _same_floats(back.view(torch.float32), vals.reshape(-1))


def test_fp8_pack_rounds_to_nearest_even_and_writes_no_nan():
    probes = _in_range_probes()
    vals, blocks = _probes(probes, 4)
    ref = _fnuz_bytes(vals)
    assert not (ref == NAN_BYTE).any()
    got = _bytes(_run("fp8_pack4", _i32(vals), vals.shape[0], blocks))
    bad = (got != ref).nonzero()[:8].tolist()
    assert not bad, [
        (float(vals[i, j]), hex(int(got[i, j])), hex(int(ref[i, j]))) for i, j in bad
    ]
    # torch's own cast of these values agrees with the reference
    cast = vals.to(torch.float8_e4m3fnuz).view(torch.uint8).long()
    assert torch.equal(cast, ref)
    two, blocks = _probes(probes, 2)
    back = _run("fp8_roundtrip", _i32(two), two.numel(), blocks)
    want = VALUES[_fnuz_bytes(two)]
    assert _same_floats(back.view(torch.float32).view(-1, 2), want)


def _edge_probes():
    inf = float("inf")
    mags = [224.0, 232.0, 240.0, 241.0, 244.0, 247.9, 248.0, 248.1, 250.0, 256.0]
    mags += [448.0, 1e3, 1e30, 3.0e38, inf]
    return torch.tensor(mags + [-m for m in mags] + [float("nan")])


def test_the_conversion_alone_does_not_saturate_and_fnuz_saturate_holds_it():
    probes = _edge_probes()
    n = probes.numel()
    vals, blocks = _probes(probes, 4)
    raw = _bytes(_run("fp8_pack4", _i32(vals), vals.shape[0], blocks)).view(-1)[:n]
    out = _run("fnuz_saturate", _i32(vals), 8 * vals.shape[0], blocks).view(-1, 8)
    held = out[:, :4].contiguous().view(torch.float32).view(-1)[:n]
    packed = _bytes(out[:, 4]).view(-1)[:n]
    cast = probes.to(torch.float8_e4m3fnuz).view(torch.uint8).long()
    print("\nFP8 conversion past the FNUZ range on this card")
    print("  value: the instruction alone | fnuz_saturate, its byte | torch's cast")
    for x, r, h, p, t in zip(
        probes.tolist(), raw.tolist(), held.tolist(), packed.tolist(), cast.tolist()
    ):
        print(f"  {x!r:>10}: 0x{r:02x} | {h!r:>6}, 0x{p:02x} | 0x{t:02x}")
    nan = torch.isnan(probes)
    past = probes.abs() > FNUZ_MAX
    # fnuz_saturate: a value in range unchanged, one past it the largest of its sign
    edge = torch.where(probes > 0, FNUZ_MAX, -FNUZ_MAX)
    assert _same_floats(held, torch.where(past, edge, probes))
    assert torch.equal(packed[~nan], _fnuz_bytes(held[~nan]))
    assert not (packed[~nan] == NAN_BYTE).any() and (packed[nan] == NAN_BYTE).all()
    # why it exists: alone, the conversion stores the NaN byte for every finite value
    # that rounds past 240 (248 and up) and for the infinities
    lost = (raw == NAN_BYTE) & ~nan
    assert torch.equal(lost, probes.abs() >= 248.0), probes[lost].tolist()
    assert torch.equal(raw[~lost & ~nan], _fnuz_bytes(probes[~lost & ~nan]))


def test_clamp_fp8_holds_to_the_bytes_e4m3_shares():
    from sgl_amd_mono.common import mx

    assert mx.FP8_MAX == 224.0
    probes = torch.cat([_in_range_probes(), _edge_probes()[:-1]])
    vals, blocks = _probes(probes, 4)
    out = _run("clamp_fp8", _i32(vals), 8 * vals.shape[0], blocks).view(-1, 8)
    held = out[:, :4].contiguous().view(torch.float32)
    assert _same_floats(held, vals.clamp(-mx.FP8_MAX, mx.FP8_MAX))
    packed = _bytes(out[:, 4])
    assert torch.equal(packed, _fnuz_bytes(held))
    # 0x7e is 224 here and 448 in OCP E4M3, whose 0x7f is NaN
    assert int((packed & 0x7F).max()) == 0x7E


# ---------------------------------------------------------------- matrix products
def _lanes(m: torch.Tensor, k: int) -> torch.Tensor:
    """A [16, 4 k] operand as the 64 lanes hold it: lane l has row l % 16 and K
    k (l // 16) .. + k. Returns [64, k]."""
    return m.view(16, 4, k).permute(1, 0, 2).reshape(64, k)


def _acc(c: torch.Tensor) -> torch.Tensor:
    """A [16, 16] accumulator (row, column) as the lanes hold it: lane l has rows
    4 (l // 16) .. + 4 of column l % 16. Returns [64, 4]."""
    return c.view(4, 4, 16).permute(0, 2, 1).reshape(64, 4)


def _unacc(words: torch.Tensor) -> torch.Tensor:
    return words.view(torch.float32).view(4, 16, 4).permute(0, 2, 1).reshape(16, 16)


def _product(name, a, b, c0):
    """Kernel ``name`` on operands [16, K] (bf16, or FP8 bytes) and ``c0`` [16, 16]."""
    k = a.shape[1] // 4
    src = torch.cat([_i32(_lanes(a, k)), _i32(_lanes(b, k)), _i32(_acc(c0))])
    return _unacc(_run(name, src, 256))


def _fp8_codes(table):
    codes = _fnuz_bytes(table).to(torch.uint8)
    assert torch.equal(VALUES[codes.long()], table)
    return codes


SMALL = torch.tensor([0.0, 0.25, 0.5, 1.0, 2.0, 4.0, -0.25, -0.5, -1.0, -2.0, -4.0])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_products_multiply_every_k_once(seed):
    g = torch.Generator().manual_seed(seed)
    c0 = torch.randint(-8, 9, (16, 16), generator=g).float()
    a = torch.randint(-4, 5, (16, 32), generator=g).float().bfloat16()
    b = torch.randint(-4, 5, (16, 32), generator=g).float().bfloat16()
    got = _product("mfma_bf16", a, b, c0)
    assert torch.equal(got.double(), c0.double() + a.double() @ b.double().t())
    codes = _fp8_codes(SMALL)
    for name, k in (("mfma_fp8", 32), ("mfma_fp8_k128", 128)):
        a8 = codes[torch.randint(0, SMALL.numel(), (16, k), generator=g)]
        b8 = codes[torch.randint(0, SMALL.numel(), (16, k), generator=g)]
        ref = c0.double() + VALUES[a8.long()].double() @ VALUES[b8.long()].double().t()
        assert torch.equal(_product(name, a8, b8, c0).double(), ref), name


def test_products_on_random_values():
    g = torch.Generator().manual_seed(7)
    c0 = torch.randn(16, 16, generator=g)

    def close(got, ad, bd, name):
        err = (got.double() - (c0.double() + ad @ bd.t())).abs().max()
        assert err <= 1e-5 * (ad.abs() @ bd.abs().t()).max(), (name, float(err))

    a = torch.randn(16, 32, generator=g).bfloat16()
    b = torch.randn(16, 32, generator=g).bfloat16()
    close(_product("mfma_bf16", a, b, c0), a.double(), b.double(), "mfma_bf16")
    for name, k in (("mfma_fp8", 32), ("mfma_fp8_k128", 128)):
        a8 = torch.randint(0, 256, (16, k), generator=g, dtype=torch.uint8)
        b8 = torch.randint(0, 256, (16, k), generator=g, dtype=torch.uint8)
        a8[a8 == NAN_BYTE] = 0
        b8[b8 == NAN_BYTE] = 0
        ad, bd = VALUES[a8.long()].double(), VALUES[b8.long()].double()
        close(_product(name, a8, b8, c0), ad, bd, name)


# ---------------------------------------------------------------- lane exchange
LANE = torch.arange(THREADS) % WAVE
WAVE0 = torch.arange(THREADS) - LANE  # a thread's first lane


def _partner(off):
    return WAVE0 + (LANE ^ off)


@pytest.mark.parametrize("name", ["permlane_swap", "wave_incl_scan", "block_excl_scan"])
def test_the_lane_swap_and_the_scans_refuse_gfx942(name):
    # gfx942 has neither swap; no kernel is built and nothing is launched
    with pytest.raises(Exception) as stopped:
        _run(name, torch.zeros(2 * THREADS, dtype=torch.int32), 4 * THREADS)
    said = "".join(traceback.format_exception(stopped.value))
    assert "NotImplementedError: gfx942 has no lane swap" in said, said[-2000:]


def test_xred_reads_the_partner_lane():
    g = torch.Generator().manual_seed(3)
    v = torch.randn(THREADS, generator=g)
    i = torch.randint(-(2**31), 2**31, (THREADS,), generator=g).int()
    out = _run("xred", torch.cat([_i32(v), i]), 6 * THREADS).view(6, THREADS)
    row = 0
    for op in (torch.add, torch.maximum):
        for off in (16, 32):
            got = out[row].contiguous().view(torch.float32)
            assert _same_floats(got, op(v, v[_partner(off)])), (off, op.__name__)
            row += 1
    for off in (16, 32):
        assert torch.equal(out[row], i + i[_partner(off)]), off
        row += 1


def _butterfly(v, offsets, op):
    for off in offsets:
        v = op(v, v[_partner(off)])
    return v


def test_wave_sum_and_butterfly_add_in_the_documented_order():
    g = torch.Generator().manual_seed(9)
    v = torch.randn(THREADS, generator=g) * torch.logspace(-3, 3, THREADS)
    out = _run("wave_sum", _i32(v), 3 * THREADS).view(3, THREADS)
    got = out.contiguous().view(torch.float32).view(3, THREADS)
    down, up = (32, 16, 8, 4, 2, 1), (1, 2, 4, 8, 16, 32)
    assert _same_floats(got[0], _butterfly(v, down, torch.add)), "wave_sum"
    assert _same_floats(got[1], _butterfly(v, up, torch.add)), "butterfly, narrow first"
    assert _same_floats(got[2], _butterfly(v, down, torch.maximum)), "butterfly, max"
    # every lane of a wave holds its wave's result
    assert torch.equal(got, got[:, WAVE0])
