# SPDX-License-Identifier: Apache-2.0
"""``minimax_m31.qkv_insert`` against PyTorch on one GPU: the BF16 writer used when the
fused projection declines. Equal magnitudes in each block and quarter-turn rotations make
the query values and the packed KV bytes exact."""

import pytest
import torch

pytest.importorskip("flydsl")
if (
    not torch.cuda.is_available()
    or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName
):
    pytest.skip("gfx950 only", allow_module_level=True)

from sgl_amd_mono.minimax_m31.gfx950.stages.qkv_insert import run_writer  # noqa: E402

GUARD = 0xAB
# (rows, whether the index queries are E4M3)
CASES = {
    "odd_pair": (129, True),
    "verify_60": (480, True),
    "verify_68": (544, True),
    "prefill": (2049, False),
}


def reference(qkv, inputs, eps, *, fp8_index):
    qw, kw, iqw, ikw, cs, pos, slots, islots, main, index, _, _ = inputs
    m = qkv.size(0)
    cos, sin = cs[pos].float().unsqueeze(1).chunk(2, dim=-1)

    def norm(x, weight):
        x = x.reshape(m, -1, 128).float()
        x = (
            x
            * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
            * (1 + weight.float())
        )
        a, b, tail = x.split([32, 32, 64], dim=-1)
        return (
            torch.cat((a * cos - b * sin, b * cos + a * sin, tail), -1)
            .to(qkv.dtype)
            .flatten(1)
        )

    q, k, v, iq, ik = qkv.split((2048, 128, 128, 128, 128), dim=1)
    q, k, iq, ik = norm(q, qw), norm(k, kw), norm(iq, iqw), norm(ik, ikw)
    want_main = torch.full_like(main, GUARD)
    want_idx = torch.full_like(index, GUARD)

    def store(pages, ids, rows):
        # Every group has one nonzero magnitude. Its nearest normalized
        # E2M1 value is six (code 7). The high bit carries each sign.
        values = rows.reshape(-1, 8, 16).float()
        mag = values.abs().amax(-1)
        assert (mag > 0).all() and (
            (values == 0) | (values.abs() == mag[..., None])
        ).all()
        scales = (mag / 6).to(torch.float8_e4m3fn).view(torch.uint8)
        codes = torch.where(rows == 0, 0, 7 | (rows.signbit().byte() << 3))
        page_id, offset = ids // 128, ids % 128
        payload = pages[:, :8192].view(-1, 128, 64)
        payload[page_id, offset] = codes[:, 0::2] | (codes[:, 1::2] << 4)
        pages[:, 8192:].view(-1, 128, 8)[page_id, offset] = scales

    active = slots > 0
    store(want_main[:, :9216], slots[active], k[active])
    store(want_main[:, 9216:], slots[active], v[active])
    store(want_idx, islots, ik)
    if fp8_index:
        iq = iq.to(torch.float8_e4m3fn)
    return (q, k, v, iq, ik), want_main, want_idx


@pytest.mark.parametrize("rows,fp8_index", CASES.values(), ids=CASES)
def test_matches_pytorch(rows, fp8_index):
    gen = torch.Generator(device="cuda").manual_seed(692)
    qkv = torch.randint(2, (rows, 2560), device="cuda", generator=gen)
    qkv = (2 * qkv - 1).to(torch.bfloat16)
    # Signed zero in V must use the canonical zero nibble, including on replay.
    qkv[:, 2176] = -0.0
    # a distinct RMS gain for each type of head
    weights = tuple(qkv.new_full((128,), w) for w in (0.0, -0.5, 0.5, 1.0))
    cs = qkv.new_tensor([[1, 0], [0, 1]]).repeat_interleave(32, dim=1)
    slots = torch.arange(rows, device="cuda")
    # the last page and the untouched tail keep the guard byte
    pages = (rows + 127) // 128 + 1
    main = torch.full((pages, 18432), GUARD, device="cuda", dtype=torch.uint8)
    index = torch.full((pages, 9216), GUARD, device="cuda", dtype=torch.uint8)
    unit = torch.ones(1, device="cuda")
    args = (*weights, cs, slots % 2, slots, slots.flip(0), main, index, unit, unit)

    def verify(outputs):
        expected, kv, idx = reference(qkv, args, 1e-6, fp8_index=fp8_index)
        for actual, want in zip(outputs, expected, strict=True):
            assert torch.equal(
                actual.view(torch.uint8), want.contiguous().view(torch.uint8)
            )
        assert torch.equal(main, kv)
        assert torch.equal(index, idx)

    verify(run_writer(qkv, args, 1e-6, fp8_index=fp8_index))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = run_writer(qkv, args, 1e-6, fp8_index=fp8_index)
    qkv.neg_()
    graph.replay()
    verify(outputs)
