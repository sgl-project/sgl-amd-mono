# SPDX-License-Identifier: Apache-2.0
"""What the hosts of two requests a step refuse (``gfx950/span/``, the launches written by
hand for 14 rows and for the draft's 12), on CPU.

``post_host.PostHost`` keeps the glue's host protocol as ``span_host.SpanHost`` does:
one runtime a device and one compile a kernel however many layers' hosts ask, no run
before the attach, and none once a failed check turned the family off; it takes a layer's
tensors and a step's inputs only in the types and shapes its launch reads. The draft's FFN
launch (``draft_ffn.py``) takes a stage's MoE tensors only as its kernel reads them
(``stage_tensors``), and only a peer buffer of the geometry it was built for
(``DraftFfn``). Both families hand their first epoch to the test fault injection
(``fault.py``) and show its record of their kernel's guard sites.

The kernel modules are stood in for, as in ``test_deepseek_v4_compiled.py`` (they
import AITER, which a CPU job does not have): nothing is built, compiled or launched.
"""

from types import SimpleNamespace as NS

import pytest
import test_deepseek_v4_compiled as CT
import torch

from sgl_amd_mono.deepseek_v4 import span_host

BASE = CT.BASE
SPAN = f"{BASE}.gfx950.span"
DRAFT_ROWS = 12  # the draft's rows of two requests a step: the FFN launch's
POST_SPAN = (60, 109)  # the ``post`` span of the segment table, as a key carries it
BF16, F32 = torch.bfloat16, torch.float32
ATTACH = dict(tp_rank=3, tp_size=8, group="the group", device="cuda:3", deadline_s=20.0)


def _ints(n=8):
    return torch.zeros(n, dtype=torch.int32)


# ---------------------------------------------------------------------------------
# the post launch's host
# ---------------------------------------------------------------------------------
@pytest.fixture
def post(monkeypatch):
    """``span/post_host.py`` with its launch's builder stood in for: two hosts of the
    gate-routed layers' kernel, a prepared handle and a step's inputs; and what was
    built (the builder's arguments), compiled and launched."""
    from sgl_amd_mono.common import precompile

    built, compiled, launched, sites = [], [], [], {}

    def build_post2(hash_route, bias_bf16, tp):
        built.append((hash_route, bias_bf16, tp))

        def launcher(*args, stream=None):
            launched.append(args)

        return launcher, "the kernel"

    ph = CT._load(
        monkeypatch,
        "gfx950/span/post_host.py",
        f"{SPAN}.post_host",
        {
            f"{SPAN}.fault": dict(sites=lambda name: sites.setdefault(name, {})),
            f"{SPAN}.post_launch": dict(
                build_post2=build_post2, kernel_name=lambda *a: "dsv4_span_post2"
            ),
        },
    )
    # the launcher as it was built (its compiled dispatch: test_deepseek_v4_compiled.py)
    monkeypatch.setattr(ph, "compiled", NS(Launch=lambda launcher: launcher))
    monkeypatch.setattr(precompile, "compile_only", compiled.append)
    monkeypatch.setattr(span_host, "BAD", {})
    key = NS(hash_route=False, span=POST_SPAN, batch=2, tp=8)
    hosts = ph.PostHost(key), ph.PostHost(key)
    names = (
        "woa woa_s wob wob_s hc_fn hc_scale hc_base norm_w B.residual B.x B.post "
        "B.comb gate_w bias route.ids route.weights w13 w13s w2 w2s ffn_out"
    ).split()
    handle = span_host.Handle(
        static={name: 100 + i for i, name in enumerate(names)},
        outs={"ffn_out": torch.zeros(1)},
        held=[],
    )
    R, HC, H = ph.ROWS, ph.HC, ph.H
    ins = {
        "in.input_ids": torch.zeros(R, dtype=torch.int64),
        "xq": torch.zeros(R * 2 * 4096, dtype=torch.uint8),
        "xs": torch.zeros(R * 2 * 32, dtype=torch.uint8),
        "A.residual": torch.zeros(R, HC, H, dtype=BF16),
        "A.post": torch.zeros(R, HC, dtype=F32),
        "A.comb": torch.zeros(R, HC, HC, dtype=F32),
    }
    return NS(
        ph=ph,
        hosts=hosts,
        run=lambda host: host.run("post", handle, ins, {}),
        handle=handle,
        ins=ins,
        outs=handle.outs,
        built=built,
        compiled=compiled,
        launched=launched,
        sites=sites,
    )


def test_the_post_hosts_of_a_family_share_one_runtime_and_a_kernel_one_compile(
    monkeypatch, post
):
    ph, (a, b) = post.ph, post.hosts
    assert a.launch is b.launch and post.built == [(False, True, 8)]
    # the guard sites a fault-injection build records, by the kernel's name
    assert a.built.sites is post.sites["dsv4_span_post2"] is b.built.sites
    made = []

    def runtime(device, rank, tp, group, deadline_s):
        made.append((device, rank, tp, group, deadline_s))
        return NS(epoch=_ints())

    monkeypatch.setattr(ph, "_runtime", runtime)
    for host in (a, b, a):
        host.attach(**ATTACH)
        host.compile()
    # the runtime is made once a device (it is collective: the epoch's broadcast, the
    # peer buffer's exchange), and a kernel compiled once
    assert made == [("cuda:3", 3, 8, "the group", 20.0)] and a.rt is b.rt
    assert post.compiled == [a.launch]
    # the layers routed by the token id have a kernel of their own: built and compiled
    # once more, on the family's runtime
    c = ph.PostHost(NS(hash_route=True, span=POST_SPAN, batch=2, tp=8))
    c.attach(**ATTACH)
    c.compile()
    assert post.built == [(False, True, 8), (True, False, 8)]
    assert c.launch is not a.launch and c.rt is a.rt and len(made) == 1
    assert post.compiled == [a.launch, c.launch]
    # a kernel is built for its key's TP size and kept by it (``layer_host.build`` lets
    # TP 8 alone through; the host follows its key)
    d = ph.PostHost(NS(hash_route=False, span=POST_SPAN, batch=2, tp=4))
    assert post.built[2:] == [(False, True, 4)] and d.launch is not a.launch


def test_a_post_host_launches_nothing_before_its_attach_nor_once_its_family_is_off(
    post,
):
    a, b = post.hosts
    # before the attach: no run, no error word read (it reads the device), no check
    assert a.rt is None and a.errors() == [] and a.verify(None) == []
    with pytest.raises(RuntimeError, match="dsv4_span_post2: run before attach"):
        post.run(a)
    assert not post.launched
    a.rt = b.rt = NS(epoch=_ints(), scratch=_ints(), sym=11, peers=12, rank=3)
    assert a.errors() == [] and a.verify(None) == [] and a.bad() is None
    assert post.run(a) == post.outs and len(post.launched) == 1
    # a peer's flag among the family's error words: the check turns the family off,
    # for every host of it, and a run then refuses
    a.rt.epoch[4] = 9
    (reason,) = a.verify(None)
    assert reason == "this rank: a peer flagged an error (word 9)"
    assert a.bad() == b.bad() == reason and b.verify(None) == [reason]
    for host in (a, b):
        with pytest.raises(RuntimeError, match="dsv4_span_post2: the family is off"):
            post.run(host)
    assert len(post.launched) == 1


def _layer(hashed: bool = False) -> dict:
    """A layer's tensors by SGLang's names as the post launch reads them: the attention's
    back end and boundary B in the served shapes (the launch is built for them), the MoE's
    by name alone. ``hashed``: a layer routed by the token id (its table, no gate bias)."""
    u8 = torch.uint8
    state = {
        "mlp.gate.weight": torch.zeros(4, 8, dtype=BF16),
        "mlp.experts.w13_weight": torch.zeros(4, 8, dtype=u8),
        "mlp.experts.w13_weight_scale_inv": torch.zeros(4, 2, dtype=F32),
        "mlp.experts.w2_weight": torch.zeros(4, 8, dtype=u8),
        "mlp.experts.w2_weight_scale_inv": torch.zeros(4, 2, dtype=F32),
        "self_attn.wo_a.weight": torch.zeros(2048, 4096, dtype=u8),
        "self_attn.wo_a.weight_scale_inv": torch.zeros(2, 8, 32, dtype=u8),
        "self_attn.wo_b.weight": torch.zeros(7168, 2048, dtype=u8),
        "self_attn.wo_b.weight_scale_inv": torch.zeros(56, 16, dtype=F32),
        "hc_ffn_fn": torch.zeros(24, 4 * 7168, dtype=F32),
        "hc_ffn_scale": torch.zeros(3, dtype=F32),
        "hc_ffn_base": torch.zeros(3, dtype=F32),
        "post_attention_layernorm.weight": torch.zeros(7168, dtype=BF16),
    }
    if hashed:
        state["mlp.topk.tid2eid"] = torch.zeros(8, 6, dtype=torch.int32)
    else:
        state["mlp.gate.e_score_correction_bias"] = torch.zeros(4, dtype=BF16)
    return state


def test_a_post_host_reads_a_layers_tensors_in_place(post):
    host = post.hosts[0]
    state = _layer()
    handle = host.prepare(state, {})
    # every kernel argument of the layer is an address of SGLang's own tensor, but what
    # the launch reads in another precision (a copy, kept with the handle)
    by_arg = {
        "gate_w": "mlp.gate.weight",
        "bias": "mlp.gate.e_score_correction_bias",
        "w13": "mlp.experts.w13_weight",
        "w2s": "mlp.experts.w2_weight_scale_inv",
        "woa": "self_attn.wo_a.weight",
        "wob_s": "self_attn.wo_b.weight_scale_inv",
        "hc_fn": "hc_ffn_fn",
        "norm_w": "post_attention_layernorm.weight",
    }
    for arg, name in by_arg.items():
        assert handle.static[arg] == state[name].data_ptr(), arg
    # the 14 tensors a gate-routed layer's launch reads (no id table), kept for the build
    assert "tid" not in handle.static and len(handle.held) == 14
    # and its outputs are the launch's own buffers, at the step's 14 rows
    assert {name: tuple(t.shape) for name, t in handle.outs.items()} == {
        "ffn_out": (14, 7168),
        "route.ids": (14, 7),
        "route.weights": (14, 7),
        "B.residual": (14, 4, 7168),
        "B.x": (14, 7168),
        "B.post": (14, 4),
        "B.comb": (14, 4, 4),
    }


# a layer the launch was not built for: (routed by the token id, the change, what is said)
LAYERS = {
    "an id table that is not int32": (
        True,
        lambda s: s.update({"mlp.topk.tid2eid": torch.zeros(8, 6, dtype=torch.int64)}),
        "topk.tid2eid torch.int64: the launch reads int32",
    ),
    "a gate bias in float32": (
        False,
        lambda s: s.update({"mlp.gate.e_score_correction_bias": torch.zeros(4)}),
        "gate.e_score_correction_bias torch.float32: the launch reads bf16",
    ),
    "wo_a of another shape": (
        False,
        lambda s: s.update(
            {"self_attn.wo_a.weight": torch.zeros(2048, 4095, dtype=torch.uint8)}
        ),
        r"self_attn.wo_a.weight \(2048, 4095\) torch.uint8, want \(2048, 4096\) x 1 B",
    ),
    "wo_b in two bytes an element": (
        False,
        lambda s: s.update(
            {"self_attn.wo_b.weight": torch.zeros(7168, 2048, dtype=BF16)}
        ),
        r"self_attn.wo_b.weight \(7168, 2048\) torch.bfloat16, want \(7168, 2048\) x 1 B",
    ),
    "wo_b's scale in int32": (
        False,
        lambda s: s.update(
            {"self_attn.wo_b.weight_scale_inv": torch.zeros(56, 16, dtype=torch.int32)}
        ),
        "wo_b scale torch.int32, want float32",
    ),
    "boundary B's fn in float64": (
        False,
        lambda s: s.update({"hc_ffn_fn": torch.zeros(24, 28672, dtype=torch.float64)}),
        r"hc_ffn_fn torch.float64 \(24, 28672\)",
    ),
    "boundary B's fn of another shape": (
        False,
        lambda s: s.update({"hc_ffn_fn": torch.zeros(24, 28671, dtype=F32)}),
        r"hc_ffn_fn torch.float32 \(24, 28671\)",
    ),
    "a gate that is not contiguous": (
        False,
        lambda s: s.update({"mlp.gate.weight": torch.zeros(8, 4, dtype=BF16).t()}),
        "gate_w is not contiguous",
    ),
    "an expert scale that is not contiguous": (
        True,
        lambda s: s.update(
            {"mlp.experts.w2_weight_scale_inv": torch.zeros(4, 4)[:, ::2]}
        ),
        "w2s is not contiguous",
    ),
    "no boundary B scale": (
        False,
        lambda s: s.pop("hc_ffn_scale"),
        "hc_ffn_scale is not in the layer's state",
    ),
}


@pytest.mark.parametrize("case", LAYERS, ids=lambda case: case.replace(" ", "_"))
def test_a_layer_the_post_launch_was_not_built_for_is_refused(post, case):
    hashed, change, why = LAYERS[case]
    host = post.ph.PostHost(NS(hash_route=hashed, span=POST_SPAN, batch=2, tp=8))
    state = _layer(hashed)
    assert host.prepare(state, {}).static["gate_w"]  # the layer as made is taken
    change(state)
    with pytest.raises(ValueError, match=f"post host: {why}"):
        host.prepare(state, {})


# a step's input the launch does not read as it is: (the input, its change, what is said).
# A case makes one condition of the input's check false and leaves the others true
STEPS = {
    "token ids in int32": (
        "in.input_ids",
        lambda t: t.to(torch.int32),
        r"the rows' token ids \(\(14,\), torch.int32\)",
    ),
    "token ids of another row count": (
        "in.input_ids",
        lambda t: t[:13],
        r"the rows' token ids \(\(13,\), torch.int64\)",
    ),
    "no token ids": ("in.input_ids", lambda t: None, "the rows' token ids None"),
    "the attention's rows in two bytes a value": (
        "xq",
        lambda t: torch.zeros(t.numel(), dtype=BF16),
        r"xq \(\(114688,\), torch.bfloat16\)",
    ),
    "the attention's rows of another count": (
        "xq",
        lambda t: t[:-1],
        r"xq \(\(114687,\), torch.uint8\)",
    ),
    "the attention's rows not contiguous": (
        "xq",
        lambda t: torch.zeros(2 * t.numel(), dtype=torch.uint8)[::2],
        r"xq \(\(114688,\), torch.uint8\)",
    ),
    "no attention rows": ("xq", lambda t: None, "xq None"),
    "the rows' scales in two bytes a value": (
        "xs",
        lambda t: torch.zeros(t.numel(), dtype=BF16),
        r"xs \(\(896,\), torch.bfloat16\)",
    ),
    "the rows' scales of another count": (
        "xs",
        lambda t: t[:-1],
        r"xs \(\(895,\), torch.uint8\)",
    ),
    "the rows' scales not contiguous": (
        "xs",
        lambda t: torch.zeros(2 * t.numel(), dtype=torch.uint8)[::2],
        r"xs \(\(896,\), torch.uint8\)",
    ),
    "no scales": ("xs", lambda t: None, "xs None"),
    "the residual streams of another shape": (
        "A.residual",
        lambda t: t.reshape(14 * 4, 7168),
        "A.residual",
    ),
    "the residual streams in float32": (
        "A.residual",
        lambda t: t.float(),
        "A.residual",
    ),
    "the residual streams not contiguous": (
        "A.residual",
        lambda t: torch.zeros(14, 4, 2 * 7168, dtype=BF16)[:, :, ::2],
        "A.residual",
    ),
    "no residual streams": ("A.residual", lambda t: None, "A.residual"),
    "boundary A's post in bf16": ("A.post", lambda t: t.to(BF16), "A.post"),
    "boundary A's post of another count": ("A.post", lambda t: t[:13], "A.post"),
    "boundary A's post not contiguous": (
        "A.post",
        lambda t: torch.zeros(14, 8)[:, ::2],
        "A.post",
    ),
    "no boundary A post": ("A.post", lambda t: None, "A.post"),
    "boundary A's comb of another count": ("A.comb", lambda t: t[:13], "A.comb"),
    "boundary A's comb in bf16": ("A.comb", lambda t: t.to(BF16), "A.comb"),
    "boundary A's comb not contiguous": (
        "A.comb",
        lambda t: torch.zeros(14, 4, 8)[:, :, ::2],
        "A.comb",
    ),
    "no comb": ("A.comb", lambda t: None, "A.comb"),
}


@pytest.mark.parametrize("case", STEPS, ids=lambda case: case.replace(" ", "_"))
def test_a_step_input_the_post_launch_does_not_read_is_refused(post, case):
    name, change, why = STEPS[case]
    host = post.hosts[0]
    host.rt = NS(epoch=_ints(), scratch=_ints(), sym=11, peers=12, rank=3)
    ins = dict(post.ins)
    ins[name] = change(ins[name])
    with pytest.raises(ValueError, match=f"post host: {why}"):
        host.run("post", post.handle, ins, {})
    assert not post.launched  # refused before the launch
    # the step as made launches
    assert host.run("post", post.handle, post.ins, {}) == post.outs
    assert len(post.launched) == 1


def test_the_post_familys_runtime_hands_its_first_epoch_to_the_fault_injection(
    monkeypatch,
):
    armed = []
    half, flags = 64, 16
    peer = NS(
        bytes=torch.zeros(2 * half + flags, dtype=torch.uint8),
        local=11,
        addresses=_ints(),
    )
    ph = CT._load(
        monkeypatch,
        "gfx950/span/post_host.py",
        f"{SPAN}.post_host",
        {
            "sgl_amd_mono.common.guard": dict(
                deadline_ticks=lambda seconds: int(seconds * 10),
                GUARD_DEADLINE=1,
                FLAG_BYTES=flags,
            ),
            "sgl_amd_mono.common.peer": dict(
                PeerBuffer=lambda nbytes, group, rank, tp, dev: peer
            ),
            f"{SPAN}.fault": dict(arm=lambda epoch, e0: armed.append((epoch, e0))),
            f"{SPAN}.post_launch": dict(
                plan=lambda: {"peer": {"half": half}, "scratch_bytes": 256}
            ),
        },
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    rt = ph._runtime("cpu", 0, 1, None, 2.5)
    # rank 0's random even epoch: what a fault build counts the family's launches from
    ((epoch, e0),) = armed
    assert epoch is rt.epoch and e0 == int(rt.epoch[0])
    assert e0 >= 1 << 21 and e0 % 2 == 0
    # the deadline armed, both of the peer buffer's regions SENT and its flags clear
    assert rt.epoch[1:3].tolist() == [25, 0]
    assert (
        bool(peer.bytes[: 2 * half].eq(255).all()) and not peer.bytes[2 * half :].any()
    )
    assert rt.scratch.numel() == 256 and (rt.sym, rt.rank, rt.peer) == (11, 0, peer)


# ---------------------------------------------------------------------------------
# the draft's FFN launch: its host side
# ---------------------------------------------------------------------------------
@pytest.fixture
def dffn(monkeypatch):
    """``span/draft_ffn.py`` by its file (FlyDSL is the real one). The modules its launch
    is built from are stood in for, with what its host side reads of them: the two
    scratch layouts, the peer buffer and its size, the guard's deadline."""
    pytest.importorskip("flydsl")
    peer = NS(half=None, made=[])
    fault = NS(armed=[], sites={})

    def sentinel_peers(dev, rank, tp, group, smax):
        peer.made.append((str(dev), rank, tp, group, smax))
        return NS(
            half=peer.half, sent_off=0, flags_offset=2 * peer.half, sym=21, peers=22
        )

    stages = f"{BASE}.gfx950.stages"
    module = CT._load(
        monkeypatch,
        "gfx950/span/draft_ffn.py",
        f"{SPAN}.draft_ffn",
        {
            "aiter.ops.flydsl.kernels.buffer_ops": {},
            "sgl_amd_mono.common.guard": dict(
                deadline_ticks=lambda seconds: int(seconds * 10), GUARD_DEADLINE=6
            ),
            "sgl_amd_mono.common.ops": dict.fromkeys(
                "CM_DEV bf16_pair bf16_round bf_hi bf_lo rsrc".split()
            ),
            "sgl_amd_mono.common.plan": dict(kernel_sources=lambda name: ()),
            "sgl_amd_mono.common.sync": dict(Mailbox=None, sreg=None),
            f"{stages}.allreduce": dict(
                sent_bytes=lambda rows, tp: 100 * rows + tp,
                SentinelPeers=sentinel_peers,
            ),
            f"{stages}.rank_epoch": {},
            f"{stages}.route": dict(
                LOGIT_TASKS=168,
                ROUTE_COPIES=4,
                route_scratch=lambda rows, copies, start: {
                    "logit": (start, 1000),
                    "route": (start + 1024, 100),
                },
            ),
            f"{stages}.compat": dict(traced=lambda f: f),
            f"{SPAN}.fault": dict(
                key=lambda: (),
                tag=lambda: "",
                sites=lambda name: fault.sites.setdefault(name, {}),
                arm=lambda epoch, e0: fault.armed.append((epoch, e0)),
            ),
            f"{SPAN}.experts_wide": dict(
                BLOCKS=256,
                THREADS=256,
                HIDDEN=7168,
                PICKS=7,
                scratch_layout=lambda rows: ({"midp": 0}, 300),
            ),
        },
    )
    return NS(m=module, peer=peer, fault=fault)


# ``layer_state.moe_state``'s names of a draft stage's MoE -> the launch's
NAMES = {
    "gate.weight": "gate_w",
    "gate.e_score_correction_bias": "bias",
    "experts.w13_weight": "w13",
    "experts.w13_weight_scale_inv": "w13s",
    "experts.w2_weight": "w2",
    "experts.w2_weight_scale_inv": "w2s",
}


def _moe() -> dict:
    """A draft stage's MoE tensors as the launch reads them."""
    return {
        "gate.weight": torch.zeros(384, 7168, dtype=BF16),
        "gate.e_score_correction_bias": torch.zeros(384, dtype=BF16),
        "experts.w13_weight": torch.zeros(4, 6, dtype=torch.uint8),
        "experts.w13_weight_scale_inv": torch.zeros(4, 2, dtype=F32),
        "experts.w2_weight": torch.zeros(4, 6, dtype=torch.uint8),
        "experts.w2_weight_scale_inv": torch.zeros(4, 2, dtype=F32),
    }


def test_a_draft_stages_moe_tensors_are_read_in_place(dffn):
    state = _moe()
    tensors = dffn.m.stage_tensors(state)
    assert set(tensors) == set(NAMES.values())
    assert all(tensors[arg] is state[name] for name, arg in NAMES.items())


REFUSED = {
    "a layer routed by the token id": (
        lambda s: s.update({"topk.tid2eid": torch.zeros(8, dtype=torch.int32)}),
        "a hash layer",
    ),
    "no score bias": (
        lambda s: s.pop("gate.e_score_correction_bias"),
        "gate.e_score_correction_bias None: the launch reads bf16",
    ),
    "a score bias in float32": (
        lambda s: s.update({"gate.e_score_correction_bias": torch.zeros(384)}),
        "gate.e_score_correction_bias torch.float32: the launch reads bf16",
    ),
    "a gate of another shape": (
        lambda s: s.update({"gate.weight": torch.zeros(384, 7167, dtype=BF16)}),
        r"gate.weight \(384, 7167\) torch.bfloat16, want \(384, 7168\) bf16",
    ),
    "a gate in float32": (
        lambda s: s.update({"gate.weight": torch.zeros(384, 7168)}),
        r"gate.weight \(384, 7168\) torch.float32, want \(384, 7168\) bf16",
    ),
    "a gate that is not contiguous": (
        lambda s: s.update({"gate.weight": torch.zeros(7168, 384, dtype=BF16).t()}),
        "gate.weight not contiguous",
    ),
    "no gate": (lambda s: s.pop("gate.weight"), "no gate.weight"),
    "no expert weight": (lambda s: s.pop("experts.w2_weight"), "no experts.w2_weight"),
    "an expert scale that is no tensor": (
        lambda s: s.update({"experts.w13_weight_scale_inv": [1.0]}),
        "no experts.w13_weight_scale_inv",
    ),
    "an expert weight that is not contiguous": (
        lambda s: s.update({"experts.w13_weight": torch.zeros(4, 12)[:, ::2]}),
        "experts.w13_weight not contiguous",
    ),
}


@pytest.mark.parametrize("case", REFUSED, ids=lambda case: case.replace(" ", "_"))
def test_a_draft_stages_moe_the_launch_does_not_read_is_refused(dffn, case):
    change, why = REFUSED[case]
    state = _moe()
    change(state)
    with pytest.raises(ValueError, match=f"draft MoE: {why}"):
        dffn.m.stage_tensors(state)


def test_the_draft_ffn_takes_only_a_peer_buffer_of_its_launchs_geometry(dffn):
    m, peer = dffn.m, dffn.peer
    rows = DRAFT_ROWS
    tensors = [m.stage_tensors(_moe())]
    half, sent, flags = m.peer_geometry(rows, 1)
    assert (half, sent, flags) == (1280, 0, 2560)  # the stand-in's bytes, by 256
    # a peer buffer of another size: refused before a launch could read past it
    peer.half = half // 2
    with pytest.raises(RuntimeError) as refused:
        m.DraftFfn(tensors, "cpu", 0, 1, None, 2.5, rows, launch="the launch")
    assert str(refused.value) == (
        "draft FFN: the peer buffer's geometry (640, 0, 1280), "
        "the launch's (1280, 0, 2560)"
    )
    # the launch's own: the runtime is made, at the layouts' sizes
    peer.half = half
    ffn = m.DraftFfn(tensors, "cpu", 0, 1, None, 2.5, rows, launch="the launch")
    assert peer.made == [("cpu", 0, 1, None, rows)] * 2
    assert ffn.k == "the launch" and ffn.errors() == [0, 0, 0]
    assert ffn.scratch.numel() == m.scratch_layout(rows)[2] == 1792
    assert [tuple(out.shape) for out in ffn.out] == [(rows, 7168)]
    assert ffn.epoch[6:8].tolist() == [25, 0]  # the guard's deadline, armed
    # the family's first epoch goes to the test fault injection (each time a runtime
    # is made: the refused one too), and the kernel's guard sites are its record
    assert len(dffn.fault.armed) == 2
    epoch, e0 = dffn.fault.armed[-1]
    assert epoch is ffn.epoch and e0 == int(ffn.epoch[0]) and e0 >= 1 << 21
    assert ffn.sites is dffn.fault.sites["dsv4_span_dffn_s12_h0_b1"]
    x = torch.zeros(rows, 7168, dtype=BF16)
    args = ffn.args(0, x, None)
    assert len(args) == m.NARGS and args[0] == x.data_ptr()
    # no token ids (a gate-routed layer), the peer buffer's two addresses, the rank
    assert args[4] == 0 and args[13:16] == (21, 22, 0)


def test_the_draft_ffn_launches_only_rows_as_its_kernel_reads_them(dffn, monkeypatch):
    m = dffn.m
    rows = DRAFT_ROWS
    launched = []
    dffn.peer.half = m.peer_geometry(rows, 1)[0]
    ffn = m.DraftFfn(
        [m.stage_tensors(_moe())],
        "cpu",
        0,
        1,
        None,
        2.5,
        rows,
        launch=lambda *args, stream=None: launched.append((args, stream)),
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: CT.STREAM)
    x = torch.zeros(rows, 7168, dtype=BF16)
    for name, wrong in {
        "another row count": x[:-1],
        "float32": x.float(),
        "not contiguous": torch.zeros(rows, 2 * 7168, dtype=BF16)[:, ::2],
    }.items():
        with pytest.raises(AssertionError):
            ffn.run(0, wrong)
        assert not launched, name
    # the stage's rows as boundary B hands them: launched, on the step's stream
    assert ffn.run(0, x) is ffn.out[0]
    ((args, stream),) = launched
    assert args == ffn.args(0, x, None) and stream == CT.STREAM
