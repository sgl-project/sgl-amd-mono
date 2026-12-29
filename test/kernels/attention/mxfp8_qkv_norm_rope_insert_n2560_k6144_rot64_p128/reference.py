# SPDX-License-Identifier: Apache-2.0
"""TP4 writer oracle for equal-magnitude blocks and quarter-turn rotations."""


def reference(qkv, inputs, eps, *, fp8_index):
    import torch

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
    want_main = torch.full_like(main, 0xAB)
    want_idx = torch.full_like(index, 0xAB)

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
