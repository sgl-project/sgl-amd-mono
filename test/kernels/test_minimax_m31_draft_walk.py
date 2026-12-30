# SPDX-License-Identifier: Apache-2.0
"""``minimax_m31.draft_walk`` against PyTorch on four GPUs: the drafted tokens and the
corrected logits, eagerly and on graph replay. The logits are small integers, so every sum
is exact in fp32. One test ties the reference to SGLang's own draft step."""

import pytest
import torch
import torch.distributed as dist

pytest.importorskip("flydsl")
if (
    not torch.cuda.is_available()
    or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName
):
    pytest.skip("gfx950 only", allow_module_level=True)

from minimax_m31.ranks import WORLD, run_ranks  # noqa: E402

from sgl_amd_mono.minimax_m31.gfx950 import draft_walk  # noqa: E402

VOCAB, STEPS, KEY = 200064, 7, 0x1234_5678_9ABC
# (requests, temperature)
CASES = {"greedy": (3, 0.0), "sampled": (12, 0.8)}


def reference_philox(key, c0, c1, c2, c3):
    """Philox4x32-10 on int64 tensors that hold 32-bit words."""

    def multiply(a, b):
        # (high, low) words of a * b. b splits in halves so int64 never overflows.
        low, high = a * (b & 0xFFFF), a * (b >> 16)
        carry = high + (low >> 16)
        return carry >> 16, ((carry & 0xFFFF) << 16) | (low & 0xFFFF)

    k0, k1 = key & 0xFFFFFFFF, key >> 32
    for _ in range(10):
        high0, low0 = multiply(c0, 0xD2511F53)
        high2, low2 = multiply(c2, 0xCD9E8D57)
        c0, c1, c2, c3 = high2 ^ c1 ^ k0, low2, high0 ^ c3 ^ k1, low0
        k0, k1 = (k0 + 0x9E3779B9) & 0xFFFFFFFF, (k1 + 0xBB67AE85) & 0xFFFFFFFF
    return c0, c1, c2, c3


def reference_step(logits, bias, temperatures, key, offset, step):
    """(token, corrected logits): the lowest argmax, of Gumbel-perturbed logits if the
    temperature is not zero. Word k of a Philox call belongs to token 4 * call + k."""
    rows, vocab = logits.shape
    logits = (logits.float() + bias.float()).bfloat16()
    calls = torch.arange(vocab // 4, device=logits.device)[None, :]
    row = torch.arange(rows, device=logits.device)[:, None]
    words = reference_philox(
        key, calls, row, torch.full_like(row, step), offset.view(1, 1) & 0xFFFFFFFF
    )
    bits = torch.stack(torch.broadcast_tensors(*words), dim=-1).flatten(1)
    uniform = (bits.float() + 0.5) * 2.0**-32
    gumbel = -torch.log(-torch.log1p(-uniform))
    t = temperatures[:, None]
    keys = torch.where(t != 0, logits / torch.where(t != 0, t, 1.0) + gumbel, logits)
    return keys.argmax(dim=1), logits


def reference(w1, w2, base, anchor, temperatures, key, offset):
    """Each step adds the bias of the token drafted before it."""
    tokens, corrected, prev = [], [], anchor
    for step in range(base.shape[1]):
        bias = (w1[prev].float() @ w2.float().T).bfloat16()
        prev, logits = reference_step(
            base[:, step], bias, temperatures, key, offset, step
        )
        tokens.append(prev)
        corrected.append(logits)
    return torch.stack(tokens, dim=1), torch.stack(corrected, dim=1)


def _integers(gen, high, *shape):
    return torch.randint(
        -high, high + 1, shape, device="cuda", generator=gen, dtype=torch.int8
    ).bfloat16()


def _check(requests, temperature):
    width = VOCAB // WORLD
    start = dist.get_rank() * width
    gen = torch.Generator(device="cuda").manual_seed(31)
    w1, w2 = _integers(gen, 1, VOCAB, 256), _integers(gen, 1, VOCAB, 256)
    base = _integers(gen, 8, requests, STEPS, VOCAB)
    local = base[..., start : start + width].contiguous()
    anchor = torch.arange(requests, device="cuda") * 7919
    temperatures = torch.full((requests,), temperature, device="cuda")
    offset = torch.zeros(1, dtype=torch.int64, device="cuda")
    out = torch.empty((requests, STEPS), dtype=torch.int64, device="cuda")
    corrected = torch.empty_like(local)

    walk = draft_walk.prepare(dist.group.WORLD, KEY, w1, w2)
    assert not isinstance(walk, str), walk
    assert walk.blocker(12) is None and walk.blocker(13)
    args = (local, anchor, temperatures, offset, out, corrected)

    def verify(run):
        tokens, logits = reference(w1, w2, base, anchor, temperatures, KEY, offset)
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


@pytest.mark.parametrize("requests,temperature", CASES.values(), ids=CASES)
def test_matches_pytorch(requests, temperature, tmp_path):
    run_ranks(tmp_path, _check, requests, temperature)


@pytest.mark.parametrize("requests,temperature", CASES.values(), ids=CASES)
def test_reference_drafts_as_sglang_does(requests, temperature):
    from sglang.kernels.ops.speculative.dspark.markov_sample import MarkovSampleStep

    gen = torch.Generator(device="cuda").manual_seed(37)
    base, bias = (_integers(gen, 8, requests, VOCAB) for _ in range(2))
    temperatures = torch.full((requests,), temperature, device="cuda")
    offset = torch.full((1,), 2**32 + 5, dtype=torch.int64, device="cuda")
    for step in range(STEPS):
        logits = torch.empty_like(base)
        token = MarkovSampleStep.execute(
            base_logits=base,
            bias=bias,
            temperatures=temperatures,
            key=KEY,
            offset=offset,
            step=step,
            step_dtype=torch.bfloat16,
            logits_out=logits,
        )
        expected = reference_step(base, bias, temperatures, KEY, offset, step)
        assert torch.equal(token, expected[0]) and torch.equal(logits, expected[1])
