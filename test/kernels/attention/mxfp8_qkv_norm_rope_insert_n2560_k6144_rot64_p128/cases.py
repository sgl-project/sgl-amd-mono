# SPDX-License-Identifier: Apache-2.0
"""Exercise the BF16 writer used when a fused TP4 projection declines."""

CASES = {
    "odd_pair": (129, True),
    "verify_60": (480, True),
    "verify_68": (544, True),
    "prefill": (2049, False),
}


def check(case):
    rows, fp8_index = case
    import torch

    from sgl_amd_mono.minimax_m31.ops.attention.kernels.qkv_writer import run_writer

    from .reference import reference

    device = "cuda"
    gen = torch.Generator(device=device).manual_seed(692)
    qkv = torch.randint(2, (rows, 2560), device=device, generator=gen)
    qkv = (2 * qkv - 1).to(torch.bfloat16)
    # Signed zero in V must use the canonical zero nibble, including on replay.
    qkv[:, 2176] = -0.0
    # Keep a distinct RMS gain for each type of head.
    weights = tuple(qkv.new_full((128,), w) for w in (0.0, -0.5, 0.5, 1.0))
    cs = qkv.new_tensor([[1, 0], [0, 1]]).repeat_interleave(32, dim=1)
    slots = torch.arange(rows, device=device)
    islots = slots.flip(0)
    positions = slots % 2
    # Leave the last page and the untouched tail filled with a guard byte.
    pages = (rows + 127) // 128 + 1
    main = torch.full((pages, 18432), 0xAB, device=device, dtype=torch.uint8)
    index = torch.full((pages, 9216), 0xAB, device=device, dtype=torch.uint8)
    unit = torch.ones(1, device=device)
    args = (*weights, cs, positions, slots, islots, main, index, unit, unit)
    eps = 1e-6

    def run():
        return run_writer(qkv, args, eps, fp8_index=fp8_index)

    def verify(outputs):
        expected, kv, idx = reference(qkv, args, eps, fp8_index=fp8_index)
        for actual, want in zip(outputs, expected, strict=True):
            assert torch.equal(
                actual.view(torch.uint8), want.contiguous().view(torch.uint8)
            )
        assert torch.equal(main, kv)
        assert torch.equal(index, idx)

    verify(run())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = run()
    qkv.neg_()
    graph.replay()
    verify(outputs)
