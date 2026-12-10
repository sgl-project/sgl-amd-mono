# SPDX-License-Identifier: Apache-2.0
"""The M3.1 FFN launch against native ops on one GPU (TP=1 build): o_proj (AITER's
per-token FP8 quant, SGLang's rowwise-FP8 weight), the seam residual, Gemma
post-attention norm, FP32 router, top-4, the routed A16W4 experts against AITER on
SGLang's post-load MXFP4 layout (AITER (16, 16) shuffle, shuffled E8M0 group-32 scales,
separated gate / up), and the MXFP8 shared expert against torch. Each rank layout runs
(``LAYOUTS``): TP4's, and a TP8 rank's 384-wide experts as SGLang stores them, padded to
512 with zeros or with garbage (a read of the padding shows) and unpadded under
``SGLANG_AITER_K3_OPT``; the routed experts are checked against torch on their real
values, and against AITER at TP4. ``test_check_tp`` runs each layout across TP ranks
(``minimax_m31/check_tp.py`` under torchrun) where the node has the GPUs. Adapted from
vLLM's tests/models/minimax_m3/amd_specialized_decode/test_ops.py (Apache-2.0)."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("flydsl")
if (
    not torch.cuda.is_available()
    or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName
):
    pytest.skip("gfx950 only", allow_module_level=True)

from sgl_amd_mono.common import guard  # noqa: E402
from sgl_amd_mono.minimax_m31 import a16w8, ffn  # noqa: E402
from sgl_amd_mono.minimax_m31.runner import FfnRunner  # noqa: E402

R = ffn.EXPERTS
H = ffn.HIDDEN
# a rank's widths and what fills SGLang's padding past them
LAYOUTS = {
    "tp4": (ffn.TP4_DIMS, "zero"),
    "tp8": (ffn.rank_dims(8, 512), "zero"),
    "tp8-garbage-pad": (ffn.rank_dims(8, 512), "garbage"),
    "tp8-k3opt": (ffn.rank_dims(8, 384), "garbage"),
}
# E2M1 codes 0 .. 7; codes 8 .. 15 are their negatives
FP4 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _metrics(got, want):
    got, want = got.float().flatten(), want.float().flatten()
    cos = torch.nn.functional.cosine_similarity(got, want, dim=0).item()
    rel = ((got - want).norm() / want.norm()).item()
    return cos, rel


def make_weights(dims=ffn.TP4_DIMS, pad="zero", seed=0):
    """A rank's weights as SGLang leaves them: routed experts ``dims.inter`` wide,
    stored ``dims.inter_stored`` wide (each w13 half's rows, w2's K) and their scales'
    columns padded to 8 groups, the padding ``pad`` ("zero", as SGLang's loader fills
    it, or "garbage", from its own generator: the real values are the same). ``raw``:
    the real codes and scales. TP4's are the values this test has always drawn."""
    from aiter.ops.shuffle import shuffle_weight
    from aiter.utility.fp4_utils import e8m0_shuffle

    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(seed)
    junk = torch.Generator(device=dev).manual_seed(seed + 1)
    inter, stored = dims.inter, dims.inter_stored

    def codes(*shape):
        return torch.randint(0, 256, shape, dtype=torch.uint8, device=dev, generator=g)

    def scales(*shape):
        # e8m0 codes around 2^-7: gate / up pre-activations of a few units
        return torch.randint(
            119, 123, shape, dtype=torch.uint8, device=dev, generator=g
        )

    def padded(t, dim, size):
        shape = list(t.shape)
        shape[dim] = size - shape[dim]
        if pad == "zero":
            fill = torch.zeros(shape, dtype=t.dtype, device=dev)
        else:
            fill = torch.randint(
                0, 256, shape, dtype=t.dtype, device=dev, generator=junk
            )
        return torch.cat([t, fill], dim)

    def halves(t):
        # w13's gate and up halves, each padded to the stored rows
        gate, up = t.split(inter, 1)
        return torch.cat([padded(gate, 1, stored), padded(up, 1, stored)], 1)

    def kernel_format(w, s):
        # what SGLang's process_requantized_weights leaves for aiter's fused MoE
        rows = w.shape[1]
        s = e8m0_shuffle(s.view(R * rows, -1)).view(R, rows, -1)
        w = shuffle_weight(w.contiguous(), (16, 16)).view(torch.float4_e2m1fn_x2)
        w.is_shuffled = True
        return w, s

    raw = SimpleNamespace(w13=codes(R, 2 * inter, H // 2))
    raw.s13 = scales(R, 2 * inter, H // 32)
    raw.w2 = codes(R, H, inter // 2)
    raw.s2 = scales(R, H, inter // 32)
    w13, s13 = kernel_format(halves(raw.w13), halves(raw.s13))
    w2, s2 = kernel_format(
        padded(raw.w2, 2, stored // 2), padded(raw.s2, 2, -(-stored // 256) * 8)
    )

    def mxfp8(rows, k):
        q = torch.randn(rows, k, device=dev, generator=g).mul(2).to(torch.float8_e4m3fn)
        return q, scales(rows, k // 32)

    gate_up, gate_up_scale = mxfp8(2 * inter, H)
    down, down_scale = mxfp8(H, inter)
    w13s, s13s = a16w8.layout(gate_up, gate_up_scale)
    w2s, s2s = a16w8.layout(down, down_scale)
    w = SimpleNamespace(
        dims=dims,
        raw=raw,
        w13=w13,
        w2=w2,
        s13=s13,
        s2=s2,
        w13s=w13s,
        s13s=s13s,
        w2s=w2s,
        s2s=s2s,
        shared=SimpleNamespace(
            gate_up=gate_up,
            gate_up_scale=gate_up_scale,
            down=down,
            down_scale=down_scale,
        ),
        post_norm=torch.randn(H, device=dev, generator=g).mul(0.1).bfloat16(),
        router=torch.randn(ffn.EXPERTS, H, device=dev, generator=g).mul(0.02),
        router_bias=torch.randn(ffn.EXPERTS, device=dev, generator=g).mul(0.01),
    )
    # o_proj as SGLang keeps it for decode on gfx950: rowwise FP8, (16, 16) shuffled
    dense = torch.randn(H, dims.attn_k, device=dev, generator=g).mul(0.02)
    w.wos = dense.abs().amax(1, keepdim=True).clamp(min=1e-12) / 448.0
    w.oproj = (dense / w.wos).clamp(-448, 448).to(torch.float8_e4m3fn)
    w.wo = shuffle_weight(w.oproj, (16, 16))
    return w


@pytest.fixture(scope="module")
def weights():
    return make_weights()


@pytest.fixture(scope="module", params=list(LAYOUTS))
def layout_weights(request):
    return make_weights(*LAYOUTS[request.param])


def _native_experts(x, w, ids, wts):
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe

    return fused_moe(
        x,
        w.w13,
        w.w2,
        wts,
        ids,
        activation=ActivationType.Swiglu,
        quant_type=QuantType.per_1x32,
        w1_scale=w.s13,
        w2_scale=w.s2,
        gate_mode="separated",
        swiglu_limit=ffn.LIMIT,
    )


def _scaled(values, scale):
    """Values [rows, K] times their E8M0 group-32 scales [rows, K / 32]."""
    return values * torch.exp2(scale.float() - 127).repeat_interleave(32, -1)


def _mid(h, inter):
    """SwiGLU-OAI of gate / up ``h`` [*, 2 inter], in bf16 as the launch keeps MID."""
    gate = h[:, :inter].clamp(max=ffn.LIMIT)
    up = h[:, inter:].clamp(-ffn.LIMIT, ffn.LIMIT)
    return (gate * torch.sigmoid(gate * ffn.ALPHA) * (up + ffn.BETA)).bfloat16().float()


def _native_shared(x, w):
    """The shared expert on its MXFP8 values, MID in bf16 as the launch keeps it."""
    h = x.float() @ _scaled(w.gate_up.float(), w.gate_up_scale).T
    return _mid(h, w.down.shape[1]) @ _scaled(w.down.float(), w.down_scale).T


def _fp4(codes, scale):
    """MXFP4 codes [rows, K / 2] (low nibble first) -> f32 [rows, K]."""
    lut = torch.tensor(FP4 + tuple(-v for v in FP4), device=codes.device)
    values = lut[torch.stack([codes & 15, codes >> 4], -1).long()].flatten(-2)
    return _scaled(values, scale)


def _torch_experts(x, w, ids, wts):
    """The routed experts on their real MXFP4 values (``w.raw``, no padding), in f32
    with MID in bf16, each pick weighted by its routing weight."""
    out = torch.zeros(x.shape[0], H, device=x.device)
    for e in ids.unique().tolist():
        rows, k = (ids == e).nonzero(as_tuple=True)
        h = x[rows].float() @ _fp4(w.raw.w13[e], w.raw.s13[e]).T
        down = _mid(h, w.dims.inter) @ _fp4(w.raw.w2[e], w.raw.s2[e]).T
        out.index_add_(0, rows, wts[rows, k, None] * down)
    return out


def _native_oproj(attn, w):
    """AITER's per-token FP8 quant, then the rowwise-FP8 GEMM in f32."""
    import aiter

    q, xs = aiter.per_token_quant_hip(attn, quant_dtype=aiter.dtypes.fp8)
    return ((q.float() @ w.oproj.float().T) * xs * w.wos.T).bfloat16()


def _rounding_misses(got, q, xs, w, rounds=256):
    """How many elements of bf16 ``got`` are NaN or further from the exact o_proj
    product of the quantized rows, (q @ w.T) * xs * ws in f64, than half their bf16 ulp
    plus ``rounds`` f32 roundings of a partial sum (2^-24 sum_k |q_k w_k| xs ws each):
    the bound for any f32 order of the K products and the two scale multiplies with at
    most ``rounds`` roundings on a product's path."""
    qd, wd, g = q.double(), w.oproj.double(), got.double()
    sc = xs.double() * w.wos.double().T
    slack = rounds * 2.0**-24 * (qd.abs() @ wd.abs().T) * sc
    half_ulp = torch.ldexp(torch.ones_like(g), torch.frexp(g).exponent - 9) * (g != 0)
    return int(((qd @ wd.T) * sc - g).abs().le(slack + half_ulp).logical_not().sum())


def _native_norm(part, residual, weight):
    total = part.float() + residual.float()
    var = total.pow(2).mean(-1, keepdim=True)
    x = total * torch.rsqrt(var + ffn.EPS) * (1.0 + weight.float())
    return x.bfloat16(), total.bfloat16()


def _native_route(logits, bias):
    scores = logits.sigmoid()
    ids = (scores + bias).topk(ffn.TOPK, dim=-1).indices
    wts = scores.gather(1, ids)
    wts = wts / wts.sum(-1, keepdim=True) * ffn.ROUTED_SCALE
    return ids.int(), wts


def _clear_choices(logits, bias, margin):
    top = (logits.sigmoid() + bias).topk(ffn.TOPK + 1, dim=-1).values
    return (top[:, ffn.TOPK - 1] - top[:, ffn.TOPK]) > margin


def _pairs(region, n):
    return region[: n * 8].view(torch.int32).view(n, 2)[:, 0].contiguous()


def _pushed(runner, s):
    """The launch's o_proj partial, from the triples it pushed (the first launch's
    parity half, this rank's rows)."""
    triples = runner.peer_bufs[0][: s * ffn.TRIPLES * 8].view(torch.int64)
    bits = torch.stack([(triples >> (16 * k)) & 0xFFFF for k in range(3)], -1)
    return bits.to(torch.int16).view(torch.bfloat16).view(s, H)


def _runner(weights, s):
    dev = torch.device("cuda")
    buf = torch.zeros(ffn.peer_bytes(1), dtype=torch.uint8, device=dev)
    peers = torch.tensor([buf.data_ptr()], dtype=torch.int64, device=dev)
    runner = FfnRunner(1, 0, buf.data_ptr(), peers, dev, (s,), dims=weights.dims)
    runner.warm(weights)
    runner.peer_bufs = [buf]
    return runner


def _run(weights, s, seed=1):
    g = torch.Generator(device="cuda").manual_seed(seed)
    k = weights.dims.attn_k
    attn = torch.randn(s, k, device="cuda", generator=g).mul(3).bfloat16()
    residual = torch.randn(s, H, device="cuda", generator=g).mul(4).bfloat16()
    runner = _runner(weights, s)
    slots = torch.arange(s, dtype=torch.int64, device="cuda")
    out, res_out = runner(attn, residual, weights, slots)
    torch.cuda.synchronize()
    err = runner.epoch[list(guard.ERROR_WORDS)].tolist()
    assert not any(err), err
    return SimpleNamespace(
        attn=attn,
        part=_pushed(runner, s),
        residual=residual,
        out=out,
        res_out=res_out,
        **vars(_scratch_state(runner, s)),
    )


def _scratch_state(runner, s):
    """What the last launch of width ``s`` left in its scratch: XN, the router's
    logits, and each row's picked experts and routing weights."""
    x = runner.region(s, "xn")[: s * H * 2].view(torch.bfloat16).view(s, H)
    parts = _pairs(runner.region(s, "logit"), s * ffn.EXPERTS * ffn.ROUTER_PARTS)
    parts = parts.view(torch.float32).view(s, ffn.EXPERTS, ffn.ROUTER_PARTS)
    route = _pairs(runner.region(s, "route"), s * 2 * ffn.TOPK).view(s, 2 * ffn.TOPK)
    return SimpleNamespace(
        x=x,
        logits=parts.sum(-1),
        ids=route[:, : ffn.TOPK].contiguous(),
        wts=route[:, ffn.TOPK :].contiguous().view(torch.float32),
    )


@pytest.mark.parametrize("s", [1, 3, 8, 16])
def test_ffn_stages_match_native(layout_weights, s):
    w = layout_weights
    r = _run(w, s)
    cos, rel = _metrics(r.part, _native_oproj(r.attn, w))
    assert cos > 0.99999 and rel < 2e-3, (cos, rel)
    want_x, want_res = _native_norm(r.part, r.residual, w.post_norm)
    torch.testing.assert_close(r.res_out, want_res, rtol=0, atol=0)
    cos, rel = _metrics(r.x, want_x)
    assert cos > 0.99999 and rel < 4e-3, (cos, rel)

    want_logits = r.x.float() @ w.router.T
    torch.testing.assert_close(r.logits, want_logits, rtol=1e-4, atol=1e-4)

    ids, wts = _native_route(r.logits, w.router_bias)
    clear = _clear_choices(r.logits, w.router_bias, 1e-4)
    assert clear.any()
    got_ids, order = r.ids.sort(-1)
    want_ids, want_order = ids.sort(-1)
    assert torch.equal(got_ids[clear], want_ids[clear])
    torch.testing.assert_close(
        r.wts.gather(1, order)[clear],
        wts.gather(1, want_order)[clear],
        rtol=1e-5,
        atol=1e-6,
    )

    shared = _native_shared(r.x, w.shared)
    want = _torch_experts(r.x, w, r.ids, r.wts) + shared
    cos, rel = _metrics(r.out, want)
    assert cos > 0.9999 and rel < 1e-2, (cos, rel)
    if w.dims == ffn.TP4_DIMS:
        # and against AITER's fused MoE, which computes a padded expert's padding too
        want = _native_experts(r.x, w, r.ids, r.wts).float() + shared
        cos, rel = _metrics(r.out, want)
        assert cos > 0.9999 and rel < 1e-2, (cos, rel)


@pytest.mark.parametrize("s", [1, 16])
def test_tp8_padding_is_never_read(s):
    """A TP8 rank's output is the same to the bit whether SGLang's padding holds zeros
    or garbage (E8M0 codes up to 0xFF, NaN): the launch reads no padding row, K step or
    scale."""
    outs = []
    for pad in ("zero", "garbage"):
        w = make_weights(ffn.rank_dims(8, 512), pad)
        r = _run(w, s)
        outs.append((r.out, r.res_out))
        del w
    assert outs[0][0].isfinite().all()
    assert torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[0][1], outs[1][1])


@pytest.mark.parametrize("s", [8, 16])
def test_o_proj_is_sglangs_to_rounding(layout_weights, s):
    """The launch's o_proj partial against SGLang's (``apply_fp8_ptpc_linear`` on the
    rowwise-FP8 weight: AITER's per-token FP8 quant, then ``gemm_a8w8_bpreshuffle``,
    which runs the kernel AITER's tables pick for the shape). That kernel sums K and
    applies the two scales in its own f32 order, which need not be the launch's, so
    the two can round to different bf16: each must be the exact product to within its
    bf16 rounding and 256 f32 roundings of a partial sum (``_rounding_misses``; on
    gfx950 the FP8 MFMA leaves AITER's GEMMs and the launch alike up to 52.3 off)."""
    import aiter

    w = layout_weights
    r = _run(w, s)
    q, xs = aiter.per_token_quant_hip(r.attn, quant_dtype=aiter.dtypes.fp8)
    want = aiter.gemm_a8w8_bpreshuffle(q, w.wo, xs, w.wos, dtype=torch.bfloat16)
    misses = _rounding_misses(r.part, q, xs, w), _rounding_misses(want, q, xs, w)
    assert misses == (0, 0), (misses, int((r.part != want).sum()))


@pytest.mark.parametrize(
    "tp, args",
    [(4, ()), (8, ("--pad", "zero")), (8, ()), (8, ("--stored", "384"))],
    ids=list(LAYOUTS),
)
def test_check_tp(tp, args):
    """``minimax_m31/check_tp.py`` on ``tp`` GPUs at each layout of ``LAYOUTS`` (its
    default padding is garbage): both all-reduces to the bit across the ranks. The PR
    test (``MONO_CI_QUICK_KERNELS=1``) runs the first and last width."""
    import os
    import signal
    import subprocess
    import sys

    if torch.cuda.device_count() < tp:
        pytest.skip(f"needs {tp} GPUs")
    if os.environ.get("MONO_CI_QUICK_KERNELS"):
        args = (*args, "--widths", "1,16")
    here = os.path.dirname(__file__)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([here, *sys.path])}
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        f"--nproc-per-node={tp}",
        f"--master-port={29640 + tp}",
        os.path.join(here, "minimax_m31", "check_tp.py"),
        *args,
    ]
    # its own session, so that a hung run's timeout stops every rank with the launcher
    proc = subprocess.Popen(cmd, env=env, start_new_session=True)
    try:
        rc = proc.wait(timeout=600)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        raise
    assert rc == 0, f"check_tp at TP{tp} {' '.join(args)}"


_STALLED_LAUNCH = """
import torch
import test_minimax_m31_ffn as t
from sgl_amd_mono.minimax_m31 import ffn
from sgl_amd_mono.minimax_m31.runner import FfnRunner

w = t.weights._get_wrapped_function()()
dev = torch.device("cuda")
buf = torch.zeros(ffn.peer_bytes(1), dtype=torch.uint8, device=dev)
peers = torch.tensor([buf.data_ptr()], dtype=torch.int64, device=dev)
runner = FfnRunner(1, 0, buf.data_ptr(), peers, dev, (1,), drop_mark=5)
runner.set_deadline(0.2)
runner.warm(w)
attn = torch.randn(1, ffn.ATTN_K, device=dev).bfloat16()
res = torch.randn(1, ffn.HIDDEN, device=dev).bfloat16()
runner(attn, res, w, torch.zeros(1, dtype=torch.int64, device=dev))
torch.cuda.synchronize()
print("LAUNCH_RETURNED", flush=True)
"""


def test_a_timed_out_wait_stops_the_launch():
    """A CTA that never marks the epoch barrier must stop the launch at the deadline
    (the guard's store to the null page), not let the step return."""
    import os
    import subprocess
    import sys

    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([os.path.dirname(__file__), *sys.path]),
        # the stop faults the GPU on purpose: no core dump of its VRAM
        "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1",
    }
    proc = subprocess.run(
        [sys.executable, "-c", _STALLED_LAUNCH],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    log = proc.stdout + proc.stderr
    assert "LAUNCH_RETURNED" not in log and proc.returncode != 0, log[-2000:]


def test_a_tag_cycle_ends_with_its_receive_half_cleared(weights):
    """Across the 16-bit triple tags' wrap every launch matches one at epoch 0, and
    the last launch of each parity's cycle leaves that parity's receive half zero
    (a stale pair there could otherwise carry the next cycle's tags)."""
    s = 16
    g = torch.Generator(device="cuda").manual_seed(3)
    attn = torch.randn(s, ffn.ATTN_K, device="cuda", generator=g).bfloat16()
    residual = torch.randn(s, H, device="cuda", generator=g).mul(4).bfloat16()
    slots = torch.arange(s, dtype=torch.int64, device="cuda")
    want, want_res = _runner(weights, s)(attn, residual, weights, slots)

    runner = _runner(weights, s)
    half = ffn.peer_half_bytes(1)
    last = 2 * (ffn.TAG16_CYCLE - 1)  # parity 0's last launch of the first cycle
    runner.epoch[0] = last
    for ep in range(last, last + 4):
        out, res_out = runner(attn, residual, weights, slots)
        torch.cuda.synchronize()
        assert torch.equal(out, want) and torch.equal(res_out, want_res), ep
        if ep < last + 2:  # a cycle's end: the parity's half was cleared
            p = ep & 1
            assert not runner.peer_bufs[0][p * half : (p + 1) * half].any(), ep
    assert runner.epoch[0].item() == last + 4
