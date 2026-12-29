# SPDX-License-Identifier: Apache-2.0
"""Draft the same tokens as SGLang, eagerly and on graph replay."""

WORLD_SIZE = 4
CASES = {"greedy": (3, 0.0), "sampled": (12, 0.8)}


def check(case):
    import torch
    import torch.distributed as dist

    from sgl_amd_mono.minimax_m31.ops.comm import prepare_draft_walk

    from .reference import walk as reference

    requests, temperature = case
    vocab, width, key = 200064, 50016, 0x1234_5678_9ABC
    start = dist.get_rank() * width
    gen = torch.Generator(device="cuda").manual_seed(31)

    def integers(high, *shape):
        # Small integers keep every product and sum exact in FP32.
        return torch.randint(
            -high, high + 1, shape, device="cuda", generator=gen, dtype=torch.int8
        ).bfloat16()

    w1, w2 = integers(1, vocab, 256), integers(1, vocab, 256)
    base = integers(8, requests, 7, vocab)
    local = base[..., start : start + width].contiguous()
    anchor = torch.arange(requests, device="cuda") * 7919
    temperatures = torch.full((requests,), temperature, device="cuda")
    offset = torch.zeros(1, dtype=torch.int64, device="cuda")
    out = torch.empty((requests, 7), dtype=torch.int64, device="cuda")
    corrected = torch.empty_like(local)

    walk = prepare_draft_walk(dist.group.WORLD, key, w1, w2)
    assert not isinstance(walk, str), walk
    assert walk.blocker(12) is None and walk.blocker(13)
    args = (local, anchor, temperatures, offset, out, corrected)

    def verify(run):
        tokens, logits = reference(w1, w2, base, anchor, temperatures, key, offset)
        before = int(offset)
        run()
        assert torch.equal(out, tokens)
        assert torch.equal(corrected, logits[..., start : start + width])
        assert int(offset) == before + 1

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    try:
        with torch.cuda.stream(stream):
            walk.warm_up()
            verify(lambda: walk(*args))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                walk(*args)
            walk.reset_after_capture()
            for _ in range(3):
                anchor.add_(1)
                verify(graph.replay)
    finally:
        walk.close()
