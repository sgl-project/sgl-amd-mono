# SPDX-License-Identifier: Apache-2.0
"""Independent one-group top-4 reference and a bounded-input check."""


def route(x, gate, bias):
    import torch

    logits = (x.float() @ gate.T).sigmoid()
    selected = (logits + bias).topk(4, dim=-1).indices
    weights = torch.gather(logits, 1, selected)
    return weights * 2 / weights.sum(dim=1, keepdim=True), selected.to(torch.int32)


def constant_output():
    # Every expert's two positive unit projections use exponent -12. The
    # routed path sums four equal experts scaled to 2. The shared path adds
    # a third copy. Quantizing the SwiGLU product to MXFP4 and MXFP8 is the
    # only lossy operation. Each input is a power of two.
    import math

    gate = 6144 * 2**-12
    swiglu = gate / (1 + math.exp(-1.702 * gate)) * (1 + gate)

    def scaled_round(values):
        # Normalize the maximum to a representable E2M1 or E4M3 binade.
        scale = 2 ** (
            math.floor(math.log2(swiglu)) - math.floor(math.log2(max(values)))
        )
        return scale * min(values, key=lambda x: abs(x - swiglu / scale))

    e2m1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    e4m3 = [
        (1 + i / 8) * 2**k for k in range(-6, 9) for i in range(8) if (k, i) != (8, 7)
    ]
    return (2 * scaled_round(e2m1) + scaled_round(e4m3)) * 768 * 2**-12
