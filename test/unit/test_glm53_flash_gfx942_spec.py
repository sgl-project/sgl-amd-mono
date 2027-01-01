# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash on gfx942 (MI300X) on CPU. First what its launches serve and the
sentence each other setup is refused with (``gfx942/admission.py``), on the server
arguments MI300X is served with: ``--tp-size 4 --ep-size 4``, the block-FP8
checkpoint, ``--kv-cache-dtype fp8_e4m3``, EAGLE with 6 draft tokens. Then the spec
as a process on MI300X imports it (the ``flash`` fixture): its registry entry, the
steps SGLang routes to it, its refusals before and after the weights load, the keys
it builds, the steps it runs on the launches and the MLA cache it binds."""

import importlib
import sys
from types import SimpleNamespace

import pytest
import torch
from sglang.kernels.plugin_kernels.amd import spec as registry
from sglang.srt.kernel_plugins.amd.binding import covered_capture_sizes
from test_glm53_flash_gfx942_weights import _moe_layer
from test_glm53_flash_spec import (
    TEXT,
    _cfg,
    _dtypes,
    _Lm,
    _lp,
    _plan,
    _Processor,
    _Rt,
)

import sgl_amd_mono
from sgl_amd_mono.glm53_flash.gfx942 import admission as A

FNUZ, OCP = torch.float8_e4m3fnuz, torch.float8_e4m3fn
PACKAGE = "sgl_amd_mono.glm53_flash"
# zai-org/GLM-5.3-Flash's quantization_config (less its modules_to_not_convert)
FP8_CHECKPOINT = {
    "quant_method": "fp8",
    "weight_block_size": [128, 128],
    "fmt": "e4m3",
    "activation_scheme": "dynamic",
}
FLASH = SimpleNamespace(
    text_config=TEXT,
    architectures=["Glm5NextForConditionalGeneration"],
    quantization_config=FP8_CHECKPOINT,
)
QUARK = SimpleNamespace(
    **{**vars(FLASH), "quantization_config": {"quant_method": "quark"}}
)
UNQUANTIZED = SimpleNamespace(**{**vars(FLASH), "quantization_config": None})
FP8_BLOCK_64 = SimpleNamespace(
    **{
        **vars(FLASH),
        "quantization_config": {**FP8_CHECKPOINT, "weight_block_size": [64, 64]},
    }
)


def _cfg942(**kw):
    """The server arguments MI300X is served with, as far as the spec reads them."""
    return _cfg(
        **{
            "tp_size": 4,
            "ep_size": 4,
            "speculative_algorithm": "EAGLE",
            "speculative_eagle_topk": 1,
            "speculative_num_steps": 5,
            "speculative_num_draft_tokens": 6,
            "linear_attn_verify_backend": "triton",
            # SGLang's defaults: each expert in the slot of its own number
            "init_expert_location": "trivial",
            "ep_num_redundant_experts": 0,
            # and the EP ranks of the start for as long as the server runs
            "elastic_ep_backend": None,
            **kw,
        }
    )


EP = (
    "the gfx942 launches are built only for --ep-size equal to --tp-size (expert "
    "parallel across the TP group: a card holds 288 / 4 whole routed experts)"
)
# the speculative decoding that is served, named in each refusal of another
MTP = (
    "the gfx942 launches serve only MTP verify steps of 6 rows a request "
    "(--speculative-algorithm EAGLE --speculative-num-steps 5 "
    "--speculative-eagle-topk 1 --speculative-num-draft-tokens 6)"
)
# (the server arguments that differ, the checkpoint, the one reason)
REFUSED = [
    (
        {"ep_size": 1},
        FLASH,
        f"--ep-size 1 at --tp-size 4: {EP}, not for experts sliced by TP",
    ),
    # --ep-size unset
    (
        {"ep_size": None},
        FLASH,
        f"--ep-size 1 at --tp-size 4: {EP}, not for experts sliced by TP",
    ),
    ({"ep_size": 2}, FLASH, f"--ep-size 2 at --tp-size 4: {EP}, not for another split"),
    (
        {},
        QUARK,
        "gfx942 runs the block-FP8 checkpoint only: it has no FP4 MFMA for the Quark "
        "checkpoint's MXFP4 experts",
    ),
    (
        {},
        UNQUANTIZED,
        "needs a block-FP8 checkpoint (128 x 128), got None",
    ),
    (
        {},
        FP8_BLOCK_64,
        "needs a block-FP8 checkpoint with 128 x 128 E4M3 blocks and dynamic "
        "activations, got weight_block_size [64, 64], fmt 'e4m3', activation_scheme "
        "'dynamic'",
    ),
    (
        {"speculative_algorithm": None},
        FLASH,
        f"{MTP}; decode steps without speculative decoding are not built",
    ),
    (
        {"speculative_num_steps": 3, "speculative_num_draft_tokens": 4},
        FLASH,
        f"--speculative-num-draft-tokens 4: {MTP}",
    ),
    (
        {"speculative_num_steps": 7, "speculative_num_draft_tokens": 8},
        FLASH,
        f"--speculative-num-draft-tokens 8: {MTP}",
    ),
]
REFUSED_IDS = [
    "EP 1",
    "EP unset",
    "EP 2",
    "Quark",
    "no quantization",
    "FP8 in 64 x 64 blocks",
    "no MTP",
    "4 draft tokens",
    "8 draft tokens",
]


def test_what_the_gfx942_launches_serve():
    # a launch width for a verify step of one request (6 rows) and one for two
    assert A.WIDTHS == (6, 12) and A.ROWS == (6, 12) and A.VERIFY_ROWS == 6
    assert A.TP_SIZES == (4,)
    assert A.FP8 == FNUZ
    # the layers with KDA attention launch; SGLang's own layer runs the sparse-
    # attention ones, so the launches read no MLA cache and require no type of it
    assert A.LAUNCHED == ("dense", "kda")
    # the MoE is expert-major at both widths, under expert parallel, and no TP size
    # is held below the widest launch
    assert A.GROUPED_FROM == 6 and A.EXPERT_PARALLEL and A.TP_MAX_ROWS == {}
    # no wide launch; the launch checks run on verify steps
    assert not A.WIDE and A.NO_WIDE == REPLAYSSM_SPEC
    assert A.CHECK_VERIFY
    # no MLA cache type among the server args the launches are held to; the experts
    # are held to the slots of their own numbers, with no redundant ones, and the EP
    # ranks to those the server starts with (no elastic EP)
    assert A.NARROW_ARGS == {
        "enable_linear_replayssm": (False,),
        "enable_hisparse": (False,),
        "init_expert_location": ("trivial",),
        "ep_num_redundant_experts": (0,),
        "elastic_ep_backend": (None,),
    }


def test_the_moe_side_of_a_build_is_expert_parallel():
    from sgl_amd_mono.glm53_flash.gfx942 import config

    # a card's 72 whole routed experts at their full width and its quarter of the
    # shared one; a head's state update over 4 CTAs
    moe, moe_weights, split = A.moe_build(config, 4, 3)
    assert moe == dict(inter=2048, shared_inter=512, experts=72)
    assert moe_weights == (4, 3) and split == dict(kda_parts=4)
    # the experts are checked as this card holds them: at the parallel context's TP
    # size and rank
    seen = SimpleNamespace(experts_reason=lambda layer, tp, rank: (layer, tp, rank))
    rank3 = SimpleNamespace(tp_size=4, tp_rank=3)
    assert A.experts_reason(seen, "layer", rank3) == ("layer", 4, 3)
    # and the forward a server runs is this directory's mixed step
    assert A.FORWARD == "forward"


def test_the_served_arguments_are_accepted():
    assert A.config_reasons(_cfg942(), FLASH) == []


@pytest.mark.parametrize("change, hf_config, want", REFUSED, ids=REFUSED_IDS)
def test_each_other_setup_is_refused_with_one_sentence(change, hf_config, want):
    assert A.config_reasons(_cfg942(**change), hf_config) == [want]


@pytest.fixture(scope="module")
def flash():
    """``sgl_amd_mono.glm53_flash.spec`` as a process on MI300X imports it. The model
    picks its ISA directory once, at import, so on another ISA (the CI's CPU runners
    and MI355X nodes) the model's modules are imported again with ``common.arch``
    reporting gfx942, and stand in ``sys.modules`` while this file's tests run."""
    from sgl_amd_mono.common import arch

    if importlib.import_module(f"{PACKAGE}.target").ISA == "gfx942":
        yield importlib.import_module(f"{PACKAGE}.spec")
        return

    def ours():
        return [n for n in sys.modules if n == PACKAGE or n.startswith(PACKAGE + ".")]

    saved = {name: sys.modules.pop(name) for name in ours()}
    patch = pytest.MonkeyPatch()
    patch.setattr(arch, "ARCH", "gfx942")
    patch.setattr(arch, "GFX942", True)
    patch.setattr(arch, "LDS_BYTES", 64 << 10)
    try:
        yield importlib.import_module(f"{PACKAGE}.spec")
    finally:
        patch.undo()
        for name in ours():
            del sys.modules[name]
        sys.modules.update(saved)
        sgl_amd_mono.glm53_flash = saved[PACKAGE]


def test_the_registry_finds_the_spec_on_gfx942_and_only_there(flash):
    sgl_amd_mono.register_specs()
    arch = ["Glm5NextForConditionalGeneration"]
    found, why = registry.find_spec(
        backend=sgl_amd_mono.BACKEND, architectures=arch, isa="gfx942"
    )
    assert found is flash.SPEC, why
    # this process's launches are gfx942's: none for another ISA
    found, why = registry.find_spec(
        backend=sgl_amd_mono.BACKEND, architectures=arch, isa="gfx950"
    )
    assert found is None and "gfx950" in why


def test_the_spec_states_what_the_gfx942_launches_are_built_for(flash):
    assert flash.ISA == "gfx942" and set(flash.SPEC.devices) == {"gfx942"}
    limits = flash.SPEC.devices["gfx942"]
    assert limits.widths == (6, 12) and limits.tp_sizes == (4,)
    # 256 workgroups on 256 of an MI300X's 304 compute units
    assert limits.resident_blocks == 256
    assert flash.SPEC.features == {
        registry.Feature.SPECULATIVE_DECODING,
        registry.Feature.EXPERT_PARALLEL,
    }
    # no --kv-cache-dtype is required: SGLang's own layers read and write its caches.
    # The other two arguments the narrow launches refuse stay refused, and so is
    # another placement of the experts than SGLang's default, and so is elastic EP
    assert "kv_cache_dtype" not in flash.SPEC.requires.server_args
    assert set(flash._NARROW_ARGS) == {
        "enable_linear_replayssm",
        "enable_hisparse",
        "init_expert_location",
        "ep_num_redundant_experts",
        "elastic_ep_backend",
    }
    # a step runs at its own rows: no pad rows
    assert [flash._width(r) for r in flash.ROWS] == [6, 12]
    assert flash.LAUNCHED == ("dense", "kda")
    # the limits the spec declares are its ISA's (``gfx942/admission.py``)
    names = ("WIDTHS", "GROUPED_FROM", "ROWS", "TP_SIZES", "TP_MAX_ROWS", "LAUNCHED")
    for name in names:
        assert getattr(flash, name) == getattr(A, name)


def test_sglang_routes_verify_steps_of_one_and_two_requests(flash):
    widths = flash.SPEC.widths("gfx942")
    # --cuda-graph-max-bs-decode 2 and 4: SGLang keeps its decode graphs' batch sizes
    for sizes in ([1, 2], [1, 2, 3, 4]):
        got = covered_capture_sizes(widths=widths, tokens_per_request=6, sizes=sizes)
        assert got == sizes
    # and routes the widths that hold whole requests: batch sizes 1 and 2. Steps of
    # 3 and 4 requests (18 and 24 rows) run SGLang's forward
    assert [w // 6 for w in widths if w % 6 == 0] == [1, 2]


def _admit(monkeypatch):
    import sglang.srt.configs.mamba_utils as mamba_utils
    import sglang.srt.layers.attention.dsa.utils as dsa_utils

    monkeypatch.setattr(mamba_utils, "mamba2_state_dtype", _dtypes())
    monkeypatch.setattr(dsa_utils, "aiter_can_use_preshuffle_paged_mqa", lambda: True)


def test_the_spec_accepts_the_served_arguments(flash, monkeypatch):
    _admit(monkeypatch)
    assert flash.SPEC.config_disable_reasons(_cfg942(), FLASH) == []


@pytest.mark.parametrize("change, hf_config, want", REFUSED, ids=REFUSED_IDS)
def test_the_spec_refuses_each_other_setup_before_the_weights_load(
    flash, monkeypatch, change, hf_config, want
):
    _admit(monkeypatch)
    reasons = flash.SPEC.config_disable_reasons(_cfg942(**change), hf_config)
    assert reasons == [want]


@pytest.mark.parametrize("arg", ["enable_linear_replayssm", "enable_hisparse"])
def test_the_spec_refuses_the_other_args_the_narrow_launches_do_not_serve(
    flash, monkeypatch, arg
):
    _admit(monkeypatch)
    reasons = flash.SPEC.config_disable_reasons(_cfg942(**{arg: True}), FLASH)
    assert reasons == [f"{arg} True is not one of [False]"]


@pytest.mark.parametrize(
    "arg, value, want",
    [
        # a placement file: SGLang loads the experts into other slots than their
        # numbers, where a launch reads the expert its router picks
        (
            "init_expert_location",
            "placement.json",
            "init_expert_location 'placement.json' is not one of ['trivial']",
        ),
        # slots beyond the model's 288 experts
        (
            "ep_num_redundant_experts",
            8,
            "ep_num_redundant_experts 8 is not one of [0]",
        ),
        # a backend of elastic EP: SGLang can retire and join EP ranks while it serves
        (
            "elastic_ep_backend",
            "mooncake",
            "elastic_ep_backend 'mooncake' is not one of [None]",
        ),
    ],
    ids=["an expert location", "redundant experts", "elastic EP"],
)
def test_the_spec_refuses_another_placement_of_the_experts_before_the_weights_load(
    flash, monkeypatch, arg, value, want
):
    _admit(monkeypatch)
    # SGLang's default of each is served
    assert flash.SPEC.config_disable_reasons(_cfg942(), FLASH) == []
    reasons = flash.SPEC.config_disable_reasons(_cfg942(**{arg: value}), FLASH)
    assert reasons == [want]


REPLAYSSM_SPEC = (
    "--enable-linear-replayssm-spec: the wide launch (MTP verify on SGLang's "
    "ReplaySSM ring) is built for gfx950 only; the gfx942 launches verify on the "
    "verify scratch"
)


def _no_wide_launch(flash, monkeypatch):
    """The wide launch's entry points fail when called: it is gfx950's."""

    def wide(*args, **kwargs):
        raise AssertionError("the wide launch is not built on gfx942")

    for name in ("config_disable_reasons", "model_disable_reasons", "build"):
        monkeypatch.setattr(flash.wide_spec, name, wide)


def test_replayssm_s_spec_mode_is_refused_before_the_weights_load(flash, monkeypatch):
    _admit(monkeypatch)
    _no_wide_launch(flash, monkeypatch)
    gfx950 = {n for n in sys.modules if n.startswith(f"{PACKAGE}.gfx950")}
    cfg = _cfg942(enable_linear_replayssm_spec=True)
    assert flash.SPEC.config_disable_reasons(cfg, FLASH) == [REPLAYSSM_SPEC]
    # nothing of gfx950 was imported for it
    assert {n for n in sys.modules if n.startswith(f"{PACKAGE}.gfx950")} == gfx950


def test_no_later_stage_takes_the_wide_launch_s_path(flash, monkeypatch):
    # were the argument to reach a later stage, that stage would still be gfx942's
    import sglang.srt.runtime_context as runtime_context

    _no_wide_launch(flash, monkeypatch)
    mamba = SimpleNamespace(enable_linear_replayssm_spec=True)
    monkeypatch.setattr(
        runtime_context, "get_exec", lambda: SimpleNamespace(mamba=mamba), raising=False
    )
    assert flash._replayssm_spec() is False
    assert _build(flash, monkeypatch).keys


def _spec_layer(kda, **experts):
    attn = SimpleNamespace(do_fuse_qkvbfg=True, indexer=SimpleNamespace())
    return SimpleNamespace(
        is_linear_attn=kda, self_attn=attn, mlp=_moe_layer(**experts).mlp
    )


def test_the_spec_refuses_what_the_launches_cannot_read_after_the_weights_load(
    flash, monkeypatch
):
    import sglang.srt.runtime_context as runtime_context

    weights = flash.isa_module("weights")
    monkeypatch.setattr(
        runtime_context, "get_parallel", lambda: SimpleNamespace(tp_size=4, tp_rank=1)
    )
    for name in ("head_weights", "embed_weights", "dense_weights"):
        monkeypatch.setattr(weights, name, lambda *args: None)
    kda = TEXT.linear_attn_config["kda_layers"]
    layers = [_spec_layer(i in kda) for i in range(45)]
    model = SimpleNamespace(
        model=SimpleNamespace(layers=layers),
        is_mrope_enabled=False,
        logits_processor=_lp(),
    )
    assert flash.SPEC.model_disable_reasons(model, FLASH, {}) == []
    # layer 1, a dense layer, has sparse attention (with its indexer): a dense layer
    # runs as a launch, and no launch here runs sparse attention
    layers[1] = _spec_layer(False)
    # layer 4's experts were not converted to FNUZ, layer 5 holds every expert at a
    # TP slice's width (--ep-size 1), layer 6 holds another card's
    layers[4] = _spec_layer(True, dtype=OCP)
    layers[5] = _spec_layer(True, n=288, inter=512)
    layers[6] = _spec_layer(True, rank=2)
    # the sparse-attention layers run SGLang's own layer: whatever they hold (no
    # indexer of its own, experts in another layout) is SGLang's to read
    layers[7] = SimpleNamespace(
        is_linear_attn=False, self_attn=SimpleNamespace(indexer=None), mlp=None
    )
    layers[11] = _spec_layer(False, dtype=torch.uint8, shuffled=False)
    reasons = flash.SPEC.model_disable_reasons(model, FLASH, {})
    assert [r.split(":")[0] for r in reasons] == [
        "layer 1",
        "layer 4",
        "layer 5",
        "layer 6",
    ]
    assert reasons[0] == (
        "layer 1: a dense layer with sparse attention; the launches run a dense "
        "layer with KDA attention only"
    )
    assert "E4M3FNUZ" in reasons[1] and "72 whole routed experts" in reasons[2]
    assert "global ids 72 to 143" in reasons[3]


def _kind(key):
    if key.head:
        return "head"
    assert not key.dsa, "no sparse-attention launch is built on gfx942"
    return "embed" if key.tokens else ("dense" if key.dense else "kda")


def _build(flash, monkeypatch, widths=(6, 12)):
    """The keys ``_build`` makes for the rows SGLang routes on MI300X, and the
    arguments it binds each MoE layer's experts with, on fake weights and runtimes."""
    import sglang.srt.configs.mamba_utils as mamba_utils
    import sglang.srt.runtime_context as runtime_context

    runner, weights = flash.isa_module("runner"), flash.isa_module("weights")
    monkeypatch.setattr(mamba_utils, "mamba2_state_dtype", _dtypes())
    group = SimpleNamespace(cpu_group=None)
    monkeypatch.setattr(
        runtime_context,
        "get_parallel",
        lambda: SimpleNamespace(tp_size=4, tp_rank=1, tp_group=group),
    )
    monkeypatch.setattr(
        runtime_context,
        "get_spec",
        lambda: SimpleNamespace(
            speculative_algorithm="EAGLE", speculative_num_draft_tokens=6
        ),
    )
    # --context-length 1048576
    monkeypatch.setattr(
        runtime_context,
        "process_model_config",
        lambda: SimpleNamespace(context_len=1048576),
    )
    monkeypatch.setattr(
        runtime_context, "get_device", lambda: SimpleNamespace(watchdog_timeout=300)
    )

    def no_cache_type():
        raise AssertionError("the gfx942 build reads no --kv-cache-dtype")

    # SGLang's own layers read and write the MLA cache: the build must not ask
    monkeypatch.setattr(runtime_context, "get_model", no_cache_type, raising=False)
    bound = []

    def layer_weights(module, i, *args):
        bound.append((i, *args))
        return SimpleNamespace(fp8=True)

    # as SGLang loads the checkpoint on gfx942: every FP8 linear preshuffled
    monkeypatch.setattr(
        weights, "dense_weights", lambda *a: SimpleNamespace(shuffled=True)
    )
    monkeypatch.setattr(weights, "layer_weights", layer_weights)
    monkeypatch.setattr(weights, "kda_weights", lambda *a: None)
    monkeypatch.setattr(weights, "embed_weights", lambda *a: None)
    monkeypatch.setattr(weights, "head_weights", lambda *a: None)
    keys = []

    class Runtime:
        def __init__(self, key, *args):
            keys.append(key)

        def set_deadline(self, s):
            pass

        def precompile(self):
            pass

    monkeypatch.setattr(runner, "FlashRuntime", Runtime)
    monkeypatch.setattr(runner, "FlashLayerOp", lambda *a, **kw: "a launch")
    monkeypatch.setattr(runner, "FlashHeadOp", lambda *a: None)
    norm = SimpleNamespace(weight=torch.zeros(1))
    lm = _Lm()
    lm.model = SimpleNamespace(
        layers=[
            SimpleNamespace(is_linear_attn=i % 4 != 3, input_layernorm=norm)
            for i in range(45)
        ]
    )
    copies = {}
    ctx = SimpleNamespace(widths=widths, copies=copies, deadline_s=10.0)
    built = flash._build(lm, FLASH, ctx)
    return SimpleNamespace(keys=keys, bound=bound, copies=copies, built=built)


def test_the_build_makes_launches_for_the_kda_layers_and_the_tail_only(
    flash, monkeypatch
):
    b = _build(flash, monkeypatch)
    # a runtime of each launched kind at each width the routed steps run at; none
    # for the sparse-attention layers
    kinds = ("embed", "dense", "kda", "head")
    widths = {flash._width(rows) for rows in (6, 12)}
    assert {(k.rows, _kind(k)) for k in b.keys} == {
        (w, n) for w in widths for n in kinds
    }
    launches = {"embed": 1, "dense": 2, "kda": 31, "head": 1}
    parts = flash.isa_module("config").KDA_PARTS
    for k in b.keys:
        kind = _kind(k)
        assert (k.tp, k.launches_per_step) == (4, launches[kind]), k
        # a verify step's state update of a head is shared out over KDA_PARTS CTAs in
        # every launch with KDA attention; the tail has none and leaves the field
        assert k.kda_parts == (parts if kind != "head" else 1), k
        # a card's 72 whole routed experts and its 512-wide slice of the shared one
        assert (k.inter, k.shared_inter, k.experts) == (2048, 512, 72), k
        # the MoE runs expert-major at both widths; only a kda launch has a MoE
        assert k.grouped == (kind == "kda"), k
        assert k.expert_fp8 == (kind == "kda"), k
        # no launch reads the MLA cache or scores the index
        assert not k.kv_fp8 and k.max_pools == 0, k
        if kind != "head":
            assert k.verify == 6, k
        assert k.dense_shuffled == (kind in ("embed", "dense")), k
    # each KDA MoE layer's experts are bound for TP 4 and this card's rank; nothing
    # of a sparse-attention layer is bound
    own = [i for i in range(45) if i % 4 == 3]
    assert b.bound == [(i, 4, 1, b.copies) for i in range(3, 45) if i not in own]
    # gfx942's forward: launches at both widths for 34 layers, SGLang's own layer
    # for layers 3, 7, ..., 43
    assert type(b.built) is _forward(flash)
    layers = b.built._layers
    assert [i for i in layers if not layers[i].ops] == own
    assert all(set(layers[i].ops) == widths for i in layers if i not in own)
    assert all(layers[i].kind == "dsa" and not layers[i].kda for i in own)
    # it routes steps of up to 12 rows of 6 a request
    assert (b.built.max_rows, b.built.verify) == (12, 6)
    assert b.built.max_position == 1048575


@pytest.mark.parametrize("kv", ["bfloat16", "auto", "fp8_e4m3", "fp8_e5m2"])
def test_no_mla_cache_type_is_refused(flash, monkeypatch, kv):
    # SGLang's own layers read and write it (and ``_build`` never asks for it:
    # ``_build`` above fails if it does)
    _admit(monkeypatch)
    assert flash.SPEC.config_disable_reasons(_cfg942(kv_cache_dtype=kv), FLASH) == []


def test_a_server_that_routes_one_request_builds_its_width_only(flash, monkeypatch):
    keys = _build(flash, monkeypatch, widths=(6,)).keys
    assert {k.rows for k in keys} == {flash._width(6)}


def test_the_kernel_s_build_key_has_the_expert_parallel_fields(flash):
    # what _build passes for a card's whole routed experts and its slice of the
    # shared one
    fields = set(flash.isa_module("kernel").FlashBuild.__struct_fields__)
    assert {"inter", "shared_inter", "experts", "grouped"} <= fields


def _forward(flash):
    """The forward the build makes on gfx942 (``gfx942/forward.py``)."""
    return flash.isa_module("forward").Built


def _built(flash, tp=4, widths=None, verify=6):
    """gfx942's forward with a runtime of every kind at each of ``widths`` (the
    spec's, without it) and no launches."""
    lm = _Lm()
    kinds = ("embed", "dense", "kda", "dsa", "head")
    runtimes = {(w, k): None for w in widths or flash.WIDTHS for k in kinds}
    layers = {i: SimpleNamespace(i=i) for i in range(45)}
    built = _forward(flash)(
        lm, layers, runtimes, {}, tp=tp, device="cpu", verify=verify
    )
    return lm, built


def test_other_steps_run_the_model_s_forward(flash):
    lm, built = _built(flash)
    assert built.max_rows == 12 and set(built.rows) == set(flash.WIDTHS)
    assert built.zero_x.shape[0] == max(flash.WIDTHS)
    steps = (
        _plan(18, tokens=6),  # three requests
        _plan(12, tokens=4),  # another draft chain
        _plan(6),  # a decode step
    )
    for n, plan in enumerate(steps, 1):
        out = built.forward(plan, "ids", "positions", "batch")
        assert out == "the model's forward" and len(lm.ran) == n
    # and a step from embeddings
    out = built.forward(_plan(6, tokens=6), "ids", "pos", "batch", input_embeds="emb")
    assert out == "the model's forward" and lm.ran[-1][3] == "emb"


# the layers SGLang's own layer runs on gfx942: the sparse-attention ones
OWN = [i for i in range(45) if i % 4 == 3]


class _Launch:
    """A layer's launch: records its inputs, returns its four outputs at its own
    addresses (x is the input's plus one; the streams, post and comb as they came)."""

    def __init__(self, i, calls):
        self.i, self.calls = i, calls
        # its key, of which the spec's forward reads the MLA cache's type: bf16
        self.rt = SimpleNamespace(key=SimpleNamespace(kv_fp8=False))

    def launch(self, x, residual, post, comb, **kw):
        ins = tuple(t.clone() for t in (x, residual, post, comb))
        self.calls.append((self.i, dict(kw, ins=ins)))
        return (x + 1, residual.clone(), post.clone(), comb.clone())


def _hc_post(x, residual, h_res, h_post):
    """SGLang's ``hc_post`` (``kernels/ops/layernorm/mhc.py``, its torch form): stream
    j = post[j] x + sum_i comb[i][j] R[i], in f32, rounded to x's dtype, flat."""
    s, h = x.shape
    post, comb = h_post.view(s, 4, 1), h_res.view(s, 4, 4)
    out = post * x.unsqueeze(1) + (
        comb.unsqueeze(-1) * residual.view(s, 4, h).unsqueeze(2)
    ).sum(dim=1)
    return out.type_as(x).view(s, -1)


class _OwnLayer:
    """SGLang's decoder layer as ``Glm5NextModel.forward`` calls it: it takes the
    batch's written residual stream, and at its exit writes its own four streams to
    it and returns them; what it was handed it leaves overwritten. Here stream j of
    every row gains j + 1, and in layer 3 a row also its number."""

    hc_post = staticmethod(_hc_post)

    def __init__(self, i, calls, topk=None):
        self.i, self.calls, self.topk = i, calls, topk

    def __call__(
        self,
        positions,
        hidden_states,
        forward_batch,
        zero_allocator=None,
        gemm_output_zero_allocator=None,
        prev_topk_indices=None,
        capture_output=None,
    ):
        stream = forward_batch.residual_stream
        assert stream.residual is hidden_states and stream.pending is None
        s = hidden_states.shape[0]
        out = hidden_states.view(s, 4, -1) + (torch.arange(4) + 1).view(1, 4, 1)
        if self.i == 3:
            out = out + torch.arange(s).view(s, 1, 1)
        out = out.to(hidden_states.dtype).reshape(s, -1)
        seen = dict(
            positions=positions,
            hidden=hidden_states,
            forward_batch=forward_batch,
            zero_allocator=zero_allocator,
            gemm_output_zero_allocator=gemm_output_zero_allocator,
            prev_topk_indices=prev_topk_indices,
            capture_output=capture_output,
            out=out,
        )
        self.calls.append((f"own {self.i}", seen))
        stream.write(out)
        # SGLang's layer may reuse the tensor it was handed as storage
        hidden_states.fill_(float("nan"))
        return out, self.topk


class _Tail:
    """The tail's launch: the first column of streams 0 and 3 with the owed post
    applied, as its logits."""

    def __init__(self, calls):
        self.calls = calls

    def launch(self, x, residual, post, comb):
        self.calls.append(("head", {}))
        streams = post[:, :, 0] * x[:, :1].float() + torch.einsum(
            "sij,si->sj", comb, residual[:, :, 0].float()
        )
        return streams[:, [0, 3]]


def _verify_step(
    flash,
    monkeypatch,
    requests,
    accept_count=None,
    page_table=None,
    bind_kda=None,
    own=OWN,
    topk=None,
    capture=None,
    scratch_by_unit=False,
    scratch_rows=None,
):
    """One routed verify step of ``requests`` requests of 6 rows as gfx942 runs it,
    on fake launches (``_Launch``) and, for the layers ``own``, SGLang's layer
    (``_OwnLayer``). ``bind_kda``: what binds a KDA layer's state (nothing, without
    it); ``topk``: the top-k an own layer hands on, by layer; ``capture``: the
    step's ``capture_hidden_mode.need_capture()`` (the final norm doubles its rows).
    ``scratch_by_unit``, ``scratch_rows``: how SGLang addresses the KDA verify
    scratch, as its state pool says and as the step carries it (without them: by
    batch position, as on the pool the launches are served with)."""
    import contextlib

    import sglang.srt.layers.layer_boundary as boundary
    import sglang.srt.model_executor.forward_context as forward_context

    S = 6 * requests
    W = flash._width(S)
    calls, tracked = [], []
    kinds = {
        i: "dense" if i < 3 else ("dsa" if i % 4 == 3 else "kda") for i in range(45)
    }
    layers = {}
    for i, kind in kinds.items():
        if i in own:
            module = _OwnLayer(i, calls, (topk or {}).get(i))
            layers[i] = flash._Layer(i, module, kind, None)
            continue
        layers[i] = flash._Layer(i, None, kind, None)
        layers[i].ops[W] = _Launch(i, calls)
        layers[i].state = SimpleNamespace(conv_state=f"conv{i}", rec_state=f"rec{i}")
    runtimes = {(w, k): _Rt() for w in flash.WIDTHS for k in ("embed", "kda", "head")}
    lm = _Lm()
    lm.logits_processor = _Processor()
    lm.lm_head = "lm_head"
    # the last layer's hc_post and the final norm: what a step that captures its
    # hidden states runs on the last launch's output
    last = SimpleNamespace(hc_post=_hc_post)
    lm.model = SimpleNamespace(layers=[last], norm=lambda h: h * 2)
    built = _forward(flash)(
        lm, layers, runtimes, {W: _Tail(calls)}, tp=4, device="cpu", verify=6
    )
    built.max_position = 1048575
    monkeypatch.setattr(
        flash._Built,
        "_bind_kda",
        staticmethod(bind_kda or (lambda L, kda, verify: None)),
    )

    def bind_dsa(L, verify, kv_fp8):
        # a layer SGLang runs has no launch to bind caches for; a launch binds the
        # cache type of its key
        assert L.i not in own, f"layer {L.i}: SGLang binds its own caches"
        assert kv_fp8 is False

    monkeypatch.setattr(flash._Built, "_bind_dsa", staticmethod(bind_dsa))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    # request r: KDA slot 5 + 4 r, request row 7 + r
    slots = (5 + 4 * torch.arange(requests)).int()
    linear = SimpleNamespace(
        forward_metadata=SimpleNamespace(
            mamba_cache_indices=slots, verify_scratch_rows=scratch_rows
        ),
        state_pool=SimpleNamespace(verify_scratch_by_request_unit=scratch_by_unit),
        accept_count=accept_count,
        track_mamba_state_decode=lambda *args: tracked.append(args),
    )
    if page_table is None:
        # the DSA backend repeats a request's page-table row for each of its rows
        page_table = torch.arange(requests * 4, dtype=torch.int32).reshape(requests, 4)
        page_table = page_table.repeat_interleave(6, dim=0)
    full = SimpleNamespace(forward_metadata=SimpleNamespace(real_page_table=page_table))
    backend = SimpleNamespace(linear_attn_backend=linear, full_attn_backend=full)
    monkeypatch.setattr(forward_context, "get_attn_backend", lambda: backend)
    ctx = SimpleNamespace(maybe_input_scattered=lambda fb: contextlib.nullcontext())
    monkeypatch.setattr(boundary, "get_attn_tp_context", lambda: ctx)
    mode = None if capture is None else SimpleNamespace(need_capture=lambda: capture)
    fb = SimpleNamespace(
        out_cache_loc=torch.arange(300, 300 + S),
        req_pool_indices=7 + torch.arange(requests),
        residual_stream=None,
        capture_hidden_mode=mode,
    )
    ids = torch.arange(11, 11 + S)
    # a request's rows are its draft chain: the next positions
    pos = torch.cat([torch.arange(40 + 100 * r, 46 + 100 * r) for r in range(requests)])
    run = SimpleNamespace(
        calls=calls, tracked=tracked, built=built, runtimes=runtimes, W=W, ids=ids
    )
    # a row's KDA slot and request row are its request's
    run.slots = slots.repeat_interleave(6).tolist()
    run.request_rows = (7 + torch.arange(requests)).repeat_interleave(6).tolist()
    run.fb, run.own, run.lm = fb, list(own), lm
    run.pos, run.forward = pos, lambda: built.forward(_plan(S, tokens=6), ids, pos, fb)
    return run


def check_verify_step(r, requests, width):
    """A routed verify step of ``requests`` requests ran every layer in order, the
    launches at ``width`` and SGLang's layers between them, then the tail
    (``_verify_step``)."""
    out = r.forward()
    S, built = 6 * requests, r.built
    assert r.W == width
    walk = [f"own {i}" if i in r.own else i for i in range(45)]
    assert [c[0] for c in r.calls] == walk + ["head"]
    # layer 0 from the step's tokens: a row's KDA slot and request row are its
    # request's, its position the chain's
    step = r.calls[0][1]["step"]
    assert step["ids"].tolist() == r.ids.tolist()
    assert step["positions"].tolist() == r.pos.tolist()
    assert step["req_pool_indices"].tolist() == r.request_rows
    assert r.calls[0][1]["state_idx"].tolist() == r.slots
    assert step["slots"] is built.kda_idx[width] and step["rows"] is built.rows[width]
    # a verify step's KDA states are committed by SGLang after it: no track copy
    assert r.tracked == []
    # the tail's logits of the step's rows. Three launches add 3 to x, which the
    # next crossing adds to every stream; each of the 11 own layers adds j + 1 to
    # stream j, layer 3 a row's number too; layer 44 leaves x = 1
    row = torch.arange(S, dtype=torch.float32)
    want = torch.stack([1 + 33 + 11 * 1 + row, 1 + 33 + 11 * 4 + row], dim=1)
    assert torch.equal(out, want)
    # this width's runtimes moved to the next step, once
    assert all(rt.steps == (w == width) for (w, _), rt in r.runtimes.items())
    # the batch's residual stream is released
    assert r.fb.residual_stream is None


@pytest.mark.parametrize("requests", [1, 2])
def test_a_verify_step_runs_the_launches_with_sglang_s_layers_between_them(
    flash, monkeypatch, requests
):
    r = _verify_step(flash, monkeypatch, requests)
    assert r.own == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43]
    assert r.slots == [5] * 6 + [9] * 6 * (requests - 1)
    assert r.request_rows == [7] * 6 + [8] * 6 * (requests - 1)
    # at the width that holds its rows
    check_verify_step(r, requests, flash._width(6 * requests))


def test_a_verify_step_is_not_held_to_the_dsa_backend_s_page_table(flash, monkeypatch):
    # no launch here reads the page table (SGLang's own layer runs the sparse
    # attention), so the step does not check how the DSA backend repeats a request's
    # row in it, as the other ISA's sparse-attention launch needs: with another row
    # for each row of the request the step runs as it does with a repeated one
    page_table = torch.arange(6 * 4, dtype=torch.int32).reshape(6, 4)
    r = _verify_step(flash, monkeypatch, 1, page_table=page_table)
    check_verify_step(r, 1, 6)


@pytest.mark.parametrize("requests", [1, 2])
def test_a_verify_step_hands_the_draft_its_final_norm_s_rows(
    flash, monkeypatch, requests
):
    # MTP's verify steps capture their hidden states (the draft's input): the final
    # norm's rows of the last launch's output, with SGLang's own hc_post and stream
    # mean. Stream j of a row is 34 + 11 (j + 1) + its number (check_verify_step):
    # their mean 61.5 + the row's number, which the norm here doubles
    r = _verify_step(flash, monkeypatch, requests, capture=True)
    check_verify_step(r, requests, flash._width(6 * requests))
    S = 6 * requests
    hidden = r.lm.logits_processor.hidden
    assert hidden.dtype == torch.bfloat16 and tuple(hidden.shape) == (S, 4096)
    want = 123 + 2 * torch.arange(S, dtype=torch.float32)
    assert torch.equal(hidden.float(), want.view(S, 1).expand(S, 4096))
    # without a capture the logits processor stores nothing: the last launch's x
    # (the step's rows of it) stands in
    off = _verify_step(flash, monkeypatch, requests, capture=False)
    off.forward()
    assert tuple(off.lm.logits_processor.hidden.shape) == (S, 4096)
    assert (off.lm.logits_processor.hidden == 1).all()


def test_sglang_s_layer_is_called_as_its_model_s_loop_calls_it(flash, monkeypatch):
    from sglang.srt.utils.common import BumpAllocator

    r = _verify_step(flash, monkeypatch, 2)
    r.forward()
    own = [c[1] for c in r.calls if str(c[0]).startswith("own")]
    assert len(own) == 11
    zero = own[0]["zero_allocator"]
    # the model's allocator of zeros: two a layer, one for the step
    assert isinstance(zero, BumpAllocator) and len(zero._buffer) == 2 * 45
    for seen in own:
        # the step's rows of the four streams, written to the batch's residual stream
        assert seen["hidden"].dtype == torch.bfloat16
        assert tuple(seen["hidden"].shape) == (12, 4 * 4096)
        assert seen["positions"] is r.pos and seen["forward_batch"] is r.fb
        assert seen["zero_allocator"] is zero
        # GLM-5.3-Flash's model sizes no GEMM output allocator; a KDA layer hands
        # on no top-k; nothing is captured
        assert seen["gemm_output_zero_allocator"] is None
        assert seen["prev_topk_indices"] is None and seen["capture_output"] is None


def test_a_top_k_passes_between_two_of_sglang_s_layers_only(flash, monkeypatch):
    # (not this model's layout) layers 3 and 4 both SGLang's: 4 takes 3's top-k, as
    # in the model's loop; layer 7 follows a launch, which hands on none
    topk = {3: "top-k of 3", 4: "top-k of 4"}
    r = _verify_step(flash, monkeypatch, 1, own=[3, 4, 7], topk=topk)
    r.forward()
    seen = {c[0]: c[1]["prev_topk_indices"] for c in r.calls if "own" in str(c[0])}
    assert seen == {"own 3": None, "own 4": "top-k of 3", "own 7": None}


def test_a_rank_logs_the_first_step_of_a_width_eager_and_captured(
    flash, monkeypatch, caplog
):
    r = _verify_step(flash, monkeypatch, 1)
    ran = f"monokernel glm53_flash on gfx942: a step of 6 rows ran at width {r.W} "
    ran += "(%s): 34 launches and the tail, SGLang's own layer for layers "
    ran += "[3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43]"
    with caplog.at_level("INFO", logger=f"{PACKAGE}.gfx942.forward"):
        r.forward()
        r.forward()
        assert [m for m in caplog.messages if "a step of" in m] == [ran % "eager"]
        # a CUDA graph that captures the step runs the same walk: once more
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        r.forward()
        r.forward()
    assert [m for m in caplog.messages if "a step of" in m] == [
        ran % "eager",
        ran % "captured in a CUDA graph",
    ]
    # and the build said which layers have a launch
    assert r.built._own == r.own


def _seam(x, residual, post, comb):
    """A launch's entry on its input (the kernel's ``seam_post``): stream j =
    sum_i comb[i][j] R[i] + post[j] x, summed in f32 in that order, rounded to bf16."""
    out = []
    for j in range(4):
        acc = torch.zeros(x.shape, dtype=torch.float32)
        for i in range(4):
            acc = acc + comb[:, i, j, None] * residual[:, i].float()
        out.append((acc + post[:, j] * x.float()).to(torch.bfloat16))
    return torch.stack(out, dim=1)


def _bits(t):
    return t.contiguous().view(torch.int16)


def _streams(S, seed=0):
    """SGLang's four streams of ``S`` rows, bf16 [S, 4 * HIDDEN]: values of every
    size, zeros and the largest bf16."""
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(S, 4 * 4096, generator=g) * torch.exp2(
        torch.randint(-20, 20, (S, 4 * 4096), generator=g).float()
    )
    v[0, :4] = torch.tensor([0.0, 3.3895e38, -3.3895e38, 1e-38])
    return v.to(torch.bfloat16)


@pytest.mark.parametrize("S", [6, 12])
def test_sglang_s_streams_enter_a_launch_unchanged(flash, S):
    lm, built = _built(flash)
    W = flash._width(S)
    streams = _streams(S)
    L = SimpleNamespace(i=3)
    owed = built._enter(L, streams, S)
    # at the launches' width: x 0, the streams, post 1, comb the identity
    assert owed.x.dtype == torch.bfloat16 and tuple(owed.x.shape) == (W, 4096)
    assert owed.residual.dtype == torch.bfloat16
    assert tuple(owed.residual.shape) == (W, 4, 4096)
    assert owed.post.dtype == torch.float32 and tuple(owed.post.shape) == (W, 4, 1)
    assert owed.comb.dtype == torch.float32 and tuple(owed.comb.shape) == (W, 4, 4)
    assert all(t.is_contiguous() for t in (owed.x, owed.residual, owed.post, owed.comb))
    assert not owed.x.any() and (owed.post == 1).all()
    assert torch.equal(owed.comb, torch.eye(4).expand(W, 4, 4))
    # the step's rows are SGLang's streams bit for bit, the rest pad rows
    assert torch.equal(_bits(owed.residual[:S]), _bits(streams.view(S, 4, 4096)))
    assert not owed.residual[S:].any()
    # and the launch's entry gives them back bit for bit
    entered = _seam(owed.x, owed.residual, owed.post, owed.comb)
    assert torch.equal(_bits(entered[:S]), _bits(streams.view(S, 4, 4096)))
    # except a negative zero, which comes back positive: the same value
    streams[1, 5] = -0.0
    owed = built._enter(L, streams, S)
    entered = _seam(owed.x, owed.residual, owed.post, owed.comb)
    assert torch.equal(entered[:S], streams.view(S, 4, 4096))
    differ = _bits(entered[:S]) != _bits(streams.view(S, 4, 4096))
    assert differ.nonzero().tolist() == [[1, 0, 5]]
    # the launches take four bf16 streams of the step's rows, and nothing else
    for bad in (streams.float(), streams[: S - 1], streams.view(S, 4, 4096)):
        with pytest.raises(RuntimeError, match="layer 3: SGLang's layer returned"):
            built._enter(L, bad, S)


@pytest.mark.parametrize("S", [6, 12])
def test_a_launch_s_owed_post_leaves_through_sglang_s_hc_post(flash, S):
    lm, built = _built(flash)
    W = flash._width(S)
    g = torch.Generator().manual_seed(1)
    # a launch's outputs at its width: x, the streams after its attention, and the
    # FFN's post and comb, still owed
    x = torch.randn(W, 4096, generator=g).to(torch.bfloat16)
    residual = torch.randn(W, 4, 4096, generator=g).to(torch.bfloat16)
    post = torch.rand(W, 4, 1, generator=g)
    comb = torch.rand(W, 4, 4, generator=g)
    owed = flash._Owed(x, residual, post, comb)
    L = SimpleNamespace(i=3, module=SimpleNamespace(hc_post=_hc_post))
    streams = built._leave(L, owed, S)
    # SGLang's four streams of the step's rows, with the owed post applied
    assert streams.dtype == torch.bfloat16 and tuple(streams.shape) == (S, 4 * 4096)
    want = _hc_post(x[:S], residual[:S].reshape(S, -1), comb[:S], post[:S])
    assert torch.equal(_bits(streams), _bits(want))
    # (the stand-in for the layer's hc_post here is SGLang's own torch form of it)
    from sglang.kernels.ops.layernorm import mhc

    ref = mhc._mhc_post_torch(x[:S], residual[:S], post[:S], comb[:S])
    assert torch.equal(_bits(want), _bits(ref.reshape(S, -1)))
    # (a launch's own entry sums the same five products in another order: the two
    # agree to an f32 rounding, not bit for bit, so it is SGLang's that crosses)
    entry = _seam(owed.x, owed.residual, owed.post, owed.comb)[:S]
    assert torch.allclose(streams.view(S, 4, 4096).float(), entry.float(), rtol=1e-2)
    # with nothing owed (streams that entered from SGLang's layer) it is the identity
    entered = built._enter(L, _streams(S, seed=2), S)
    again = built._leave(L, entered, S)
    assert torch.equal(_bits(again), _bits(_streams(S, seed=2)))
    # in a tensor of its own, which SGLang's layer may write into
    assert again.data_ptr() != entered.residual.data_ptr()


def test_a_verify_step_is_refused_before_its_first_launch(flash, monkeypatch):
    # SGLang's fused accept leaves the KDA state a verify launch reads uncommitted
    r = _verify_step(flash, monkeypatch, 1, accept_count=torch.zeros(4))
    with pytest.raises(RuntimeError, match="committed KDA state"):
        r.forward()
    assert r.calls == []
    # a KDA state the launches were not built for: on gfx942 every launched layer
    # binds before layer 0 launches, not in the middle of the step; the layers
    # SGLang runs bind nothing
    bound = []

    def bind_kda(L, kda, verify):
        bound.append(L.i)
        if L.i == 8:
            raise RuntimeError("GLM-5.3-Flash monokernel: layer 8: KDA state")

    r = _verify_step(flash, monkeypatch, 1, bind_kda=bind_kda)
    with pytest.raises(RuntimeError, match="layer 8: KDA state"):
        r.forward()
    assert bound == [0, 1, 2, 4, 5, 6, 8] and r.calls == []
    # a verify scratch that SGLang addresses by request unit (its state pool says
    # so, or the step carries the scratch rows of one): a launch writes a request's
    # at its position in the step, rows SGLang's commit would not read. The step
    # stops before a layer is bound
    for how in (
        {"scratch_by_unit": True},
        {"scratch_rows": torch.zeros(1, dtype=torch.int32)},
    ):
        bound.clear()
        r = _verify_step(flash, monkeypatch, 1, bind_kda=bind_kda, **how)
        with pytest.raises(RuntimeError, match="verify scratch by request unit"):
            r.forward()
        assert bound == [] and r.calls == []
