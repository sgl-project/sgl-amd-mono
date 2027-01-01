# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3.1-Flash on gfx942 (MI300X) on CPU. First what its launches serve and the
sentence each other setup is refused with (``gfx942/admission.py``), on the server
arguments MI300X is served with: ``--tp-size 4``, the Quark MXFP4 export, DSpark with
a block of 7 (verify steps of 8 rows a request). Then the spec as a process on MI300X
imports it (the ``m31`` fixture): its registry entry, what SGLang's own startup check
makes of its requirements, and the steps SGLang routes to it."""

import importlib
import sys
from types import SimpleNamespace

import pytest
import torch
from sglang.kernels.plugin_kernels.amd import spec as registry
from sglang.srt.kernel_plugins.amd import binding

import sgl_amd_mono
from sgl_amd_mono.minimax_m31.gfx942 import admission as A

PACKAGE = "sgl_amd_mono.minimax_m31"
ARCHITECTURE = "MiniMaxM3SparseForConditionalGeneration"
# the DSpark draft's key in SGLang's table of specs: (architecture, model type)
DRAFT = ("DSparkMiniMaxDraftModel", None)

# amd/MiniMax-M3.1-Flash-Quark-MXFP4's config.json, as far as the spec reads it: the
# MXFP4 routed experts are the global config, the MXFP8 linears are listed a layer
FP8_LAYER = {
    "weight": {
        "dtype": "fp8_e4m3",
        "qscheme": "per_block",
        "block_size": [1, 32],
        "scale_type": "float8_e8m0fnu",
    }
}
QUARK = {
    "quant_method": "quark",
    "global_quant_config": {
        "weight": {
            "dtype": "fp4",
            "qscheme": "per_group",
            "group_size": 32,
            "scale_format": "e8m0",
        }
    },
    "layer_quant_config": {
        "language_model.model.layers.0.self_attn.o_proj": FP8_LAYER,
        "language_model.model.layers.16.block_sparse_moe.shared_experts.gate_proj": (
            FP8_LAYER
        ),
    },
}
SPARSE = {
    "use_sparse_attention": True,
    "sparse_index_dim": 128,
    "sparse_num_index_heads": 4,
    "sparse_topk_blocks": 16,
    "sparse_block_size": 128,
    "sparse_score_type": "max",
    "sparse_init_block": 0,
    "sparse_local_block": 1,
    "sparse_attention_freq": [1] * 60,
    "sparse_disable_index_value": [1] * 60,
}
TEXT = {
    "hidden_size": 6144,
    "num_hidden_layers": 60,
    "num_attention_heads": 64,
    "num_key_value_heads": 4,
    "head_dim": 128,
    "intermediate_size": 3072,
    "shared_intermediate_size": 3072,
    "dense_intermediate_size": 12288,
    "num_local_experts": 128,
    "num_experts_per_tok": 4,
    "n_shared_experts": 1,
    "routed_scaling_factor": 2.0,
    "scoring_func": "sigmoid",
    "use_routing_bias": True,
    "hidden_act": "swigluoai",
    "swiglu_alpha": 1.702,
    "swiglu_limit": 7.0,
    "use_gemma_norm": True,
    "rms_norm_eps": 1e-06,
    "use_qk_norm": True,
    "qk_norm_type": "per_head",
    "rotary_dim": 64,
    "vocab_size": 200064,
    "moe_layer_freq": [0] * 3 + [1] * 57,
    "sparse_attention_config": SPARSE,
}


def _hf(text=None, quant=QUARK, sparse=None):
    """The checkpoint's config with some text fields, sparse-attention fields or the
    quantization config changed."""
    fields = {**TEXT, **(text or {})}
    if sparse is not None:
        fields["sparse_attention_config"] = {**SPARSE, **sparse}
    return SimpleNamespace(
        architectures=[ARCHITECTURE],
        model_type="minimax_m3_vl",
        quantization_config=quant,
        text_config=SimpleNamespace(**fields),
    )


def _cfg(**kw):
    """The server arguments MI300X is served with (the benchmark's, as a server
    there logs them resolved), as far as SGLang's startup check and the spec read
    them."""
    return SimpleNamespace(
        **{
            "tp_size": 4,
            "pp_size": 1,
            "nnodes": 1,
            "ep_size": 1,
            "attn_dp_size": 1,
            "attn_cp_size": 1,
            "dcp_size": 1,
            "enable_prefill_cp": False,
            "enable_eplb": False,
            "attention_backend": "triton",
            "prefill_attention_backend": None,
            "decode_attention_backend": None,
            "kv_cache_dtype": "auto",
            "speculative_algorithm": "DSPARK",
            "speculative_num_draft_tokens": 8,
            "enable_hisparse": False,
            "expert_distribution_recorder_mode": None,
            "enable_aiter_allreduce_fusion": False,
            "disable_custom_all_reduce": False,
            "enable_deterministic_inference": False,
            "enable_two_batch_overlap": False,
            "enable_single_batch_overlap": False,
            "enable_lora": None,
            "lora_paths": None,
            "disaggregation_mode": "null",
            "enable_return_routed_experts": False,
            "enable_return_indexer_topk": False,
            "enable_hierarchical_cache": False,
            "disaggregation_decode_enable_offload_kvcache": False,
            "enable_lmcache": False,
            "enable_flexkv": False,
            "enable_memory_saver": False,
            "enable_weights_cpu_backup": False,
            "cpu_offload_gb": 0,
            "offload_group_size": -1,
            "enable_torch_compile": False,
            "watchdog_timeout": 3600.0,
            "enable_deterministic_inference": False,
            "rl_on_policy_target": None,
            **kw,
        }
    )


SERVES = (
    "the gfx942 launches serve only DSpark verify steps of 8 rows a request "
    "(--speculative-algorithm DSPARK --speculative-dspark-block-size 7)"
)
ONLY = (
    "gfx942 runs the Quark MXFP4 export of MiniMax-M3.1-Flash only (MXFP4 routed "
    "experts next to MXFP8 linears): got "
)
# (the server arguments that differ, the checkpoint's config, the one reason)
REFUSED = {
    "the NVFP4 checkpoint": (
        {},
        _hf(quant={"quant_method": "mxfp8", "moe_quant_algo": "NVFP4"}),
        ONLY + "the NVFP4 checkpoint, which SGLang serves on gfx950 only",
    ),
    # MiniMax-M3's Quark export lists no MXFP8 layer
    "the M3 Quark export": (
        {},
        _hf(quant={**QUARK, "layer_quant_config": {}}),
        ONLY + "quant_method 'quark' without that layout",
    ),
    "FP8 layers of another block": (
        {},
        _hf(
            quant={
                **QUARK,
                "layer_quant_config": {
                    "x": {"weight": {**FP8_LAYER["weight"], "block_size": [1, 16]}}
                },
            }
        ),
        ONLY + "quant_method 'quark' without that layout",
    ),
    "experts that are not MXFP4": (
        {},
        _hf(
            quant={
                **QUARK,
                "global_quant_config": {"weight": {"dtype": "int4", "group_size": 32}},
            }
        ),
        ONLY + "quant_method 'quark' without that layout",
    ),
    "no quantization": (
        {},
        _hf(quant=None),
        ONLY + "quant_method None without that layout",
    ),
    "another hidden size": (
        {},
        _hf(text={"hidden_size": 4096}),
        "config hidden_size=4096, built for 6144",
    ),
    "another expert count": (
        {},
        _hf(text={"num_local_experts": 256}),
        "config num_local_experts=256, built for 128",
    ),
    "another routed scale": (
        {},
        _hf(text={"routed_scaling_factor": 1.0}),
        "config routed_scaling_factor=1.0, built for 2.0",
    ),
    "four dense layers": (
        {},
        _hf(text={"moe_layer_freq": [0] * 4 + [1] * 56}),
        "config moe_layer_freq: dense MLP layers [0, 1, 2, 3], built for layers 0 to "
        "2 of 60",
    ),
    "no sparse attention": (
        {},
        _hf(text={"sparse_attention_config": None}),
        "config sparse_attention_config: none, built for one",
    ),
    "32 blocks": (
        {},
        _hf(sparse={"sparse_topk_blocks": 32}),
        "config sparse_attention_config.sparse_topk_blocks=32, built for 16",
    ),
    "a layer with an index value": (
        {},
        _hf(sparse={"sparse_disable_index_value": [1] * 59 + [0]}),
        "config sparse_attention_config.sparse_disable_index_value: built for every "
        "one of the 60 layers set",
    ),
    "no speculative decoding": (
        {"speculative_algorithm": None, "speculative_num_draft_tokens": None},
        _hf(),
        f"speculative algorithm None: {SERVES}; decode steps without speculative "
        "decoding are not built",
    ),
    "another draft": (
        {"speculative_algorithm": "EAGLE"},
        _hf(),
        f"speculative algorithm EAGLE: {SERVES}; another draft's verify steps are "
        "not built",
    ),
    "a block of 5": (
        {"speculative_num_draft_tokens": 6},
        _hf(),
        f"--speculative-num-draft-tokens 6: {SERVES}",
    ),
}


def test_the_served_setup_is_accepted():
    assert A.is_quark_export(_hf())
    assert A.config_reasons(_cfg(), _hf()) == []


@pytest.mark.parametrize("case", sorted(REFUSED))
def test_each_other_setup_is_refused_with_one_sentence(case):
    change, hf_config, want = REFUSED[case]
    assert A.config_reasons(_cfg(**change), hf_config) == [want]


def test_every_difference_of_the_config_is_named():
    hf_config = _hf(text={"head_dim": 64, "vocab_size": 1000})
    assert A.config_reasons(_cfg(speculative_num_draft_tokens=4), hf_config) == [
        "config head_dim=64, built for 128",
        "config vocab_size=1000, built for 200064",
        f"--speculative-num-draft-tokens 4: {SERVES}",
    ]


def test_a_server_without_flydsl_is_refused(monkeypatch):
    monkeypatch.setattr(A.importlib.util, "find_spec", lambda name: None)
    assert A.config_reasons(_cfg(), _hf()) == ["needs FlyDSL"]


def test_the_widths_are_whole_requests():
    assert A.WIDTHS == (8, 16, 24, 32) and A.VERIFY_ROWS == 8
    assert all(w % A.VERIFY_ROWS == 0 for w in A.WIDTHS)
    from sgl_amd_mono.common.arch import BLOCKS
    from sgl_amd_mono.minimax_m31.gfx942 import layout

    # the largest grid a launch runs on
    assert A.TP_SIZES == (4,) and A.RESIDENT_BLOCKS == max(BLOCKS, layout.GRID) == 304


@pytest.fixture(scope="module")
def m31():
    """``sgl_amd_mono.minimax_m31.spec`` as a process on MI300X imports it. The model
    picks its ISA directory once, at import, so on another ISA (the CI's CPU runners
    and MI355X nodes) the model's modules are imported again with ``common.arch``
    reporting gfx942, and stand in ``sys.modules`` while this file's tests run. That
    import registers the DSpark draft's spec, which is gfx942's alone: the process's
    registry is left as it was."""
    from sgl_amd_mono.common import arch

    if arch.GFX942:
        yield importlib.import_module(f"{PACKAGE}.spec")
        return

    def ours():
        return [n for n in sys.modules if n == PACKAGE or n.startswith(PACKAGE + ".")]

    def registered():
        """SGLang's table of this backend's specs: (architecture, model type) -> path."""
        return getattr(registry, "_REGISTRY", {}).get(sgl_amd_mono.BACKEND, {})

    had = DRAFT in registered()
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
        if PACKAGE in saved:
            sgl_amd_mono.minimax_m31 = saved[PACKAGE]
        if not had:
            registered().pop(DRAFT, None)


def test_the_registry_finds_the_spec_on_gfx942_and_only_there(m31):
    sgl_amd_mono.register_specs()
    for architecture in (ARCHITECTURE, "MiniMaxM3SparseForCausalLM"):
        found, why = registry.find_spec(
            backend=sgl_amd_mono.BACKEND, architectures=[architecture], isa="gfx942"
        )
        assert found is m31.SPEC, why
        # this process's launches are gfx942's: none for another ISA
        found, why = registry.find_spec(
            backend=sgl_amd_mono.BACKEND, architectures=[architecture], isa="gfx950"
        )
        assert found is None and "gfx950" in why
    # the DSpark draft model has a spec of its own (draft.py): its blocks are 7 rows
    # a request, so no draft step is one of this spec's widths
    found, why = registry.find_spec(
        backend=sgl_amd_mono.BACKEND,
        architectures=["DSparkMiniMaxDraftModel"],
        isa="gfx942",
    )
    assert found is not None and found is not m31.SPEC, why
    assert not set(found.devices["gfx942"].widths) & set(
        m31.SPEC.devices["gfx942"].widths
    )


def test_the_spec_states_what_the_gfx942_launches_are_built_for(m31):
    spec = m31.SPEC
    assert spec.name == "minimax_m31_hip" and set(spec.devices) == {"gfx942"}
    limits = spec.devices["gfx942"]
    assert limits.widths == (8, 16, 24, 32) and limits.tp_sizes == (4,)
    # 256 workgroups on 256 of an MI300X's 304 compute units
    assert limits.resident_blocks == 304
    # the launches read SGLang's caches at the static verify layout
    assert spec.features == {registry.Feature.SPECULATIVE_DECODING}
    assert spec.requires.dtypes == {"bfloat16"}
    assert spec.requires.attention_backends == {"triton"}
    assert spec.requires.env["SGLANG_USE_AITER"] is True
    assert spec.api_version == registry.MONOKERNEL_API_VERSION
    # the load hook of the gfx950 launch (the checkpoint's MXFP8 shared expert) is
    # not gfx942's: its launches read SGLang's loaded weights only
    assert spec.load_tensor is None
    # a step handed back to the model's own forward (``forward.Built.stock``, after
    # a rank's reason against a launch at load) reads SGLang's metadata of the step
    # as any step of SGLang's does: the spec declares none of it unread
    assert spec.unread_metadata == frozenset()


def test_the_spec_declares_the_routed_experts_order_of_sums(m31):
    """The served launches declare nothing against check mode's reference (SGLang's
    own modules, its routed experts on triton_kernels): they are its bit for bit.
    Against SGLang's standard path the spec is a tolerance, in the one place where
    an SGLang may sum in another order: a MoE layer's FFN output."""
    from sgl_amd_mono.minimax_m31.gfx942 import forward

    assert forward.LAUNCHES == ("whole", "ends") and forward.bounds() == {}
    numerics = m31.SPEC.numerics
    assert numerics.kind is registry.NumericsKind.TOLERANCE
    assert dict(numerics.bounds) == forward.STANDARD_PATH_BOUNDS
    assert set(numerics.bounds) == {"ffn.out.rel", "ffn.out.cosine"}
    assert 0 < numerics.bound("ffn.out.rel") < 0.1
    assert 0.99 < numerics.bound("ffn.out.cosine") < 1


def test_the_launches_declare_nothing(m31, monkeypatch):
    """A segment run as a launch brings what it declares against SGLang's own to
    the spec. None declares a bound: each is SGLang's bit for bit, the FFN's too (a
    MoE layer's and a dense layer's), and the whole-layer launch declares nothing of
    its own."""
    from sgl_amd_mono.minimax_m31.gfx942 import forward

    tried = ("front", "front,ffn", "front,ffn,dense", "front,select,core,ffn")
    for launches in (*tried, "whole", "whole,ends"):
        monkeypatch.setattr(forward, "LAUNCHES", tuple(launches.split(",")))
        assert forward.bounds() == {}, launches


def _startup_reasons(monkeypatch, cfg, hf_config=None):
    """SGLang's own startup check of the spec on gfx942, for a server's arguments."""
    monkeypatch.setenv("SGLANG_USE_AITER", "1")
    sgl_amd_mono.register_specs()
    model_config = SimpleNamespace(hf_config=hf_config or _hf(), dtype=torch.bfloat16)
    spec, reasons = binding.monokernel_disable_reasons(
        cfg=cfg, backend=sgl_amd_mono.BACKEND, model_config=model_config, isa="gfx942"
    )
    return spec, reasons


def test_sglang_admits_the_served_setup(m31, monkeypatch):
    spec, reasons = _startup_reasons(monkeypatch, _cfg())
    assert spec is m31.SPEC and reasons == []


@pytest.mark.parametrize(
    "change, want",
    [
        ({"tp_size": 8}, "tp_size 8 is not one of ['4']"),
        (
            {"kv_cache_dtype": "fp8_e4m3"},
            "kv_cache_dtype 'fp8_e4m3' is not one of ['auto', 'bf16', 'bfloat16']",
        ),
        (
            {"attention_backend": "torch_native"},
            "decode attention backend 'torch_native' is not one of ['triton']",
        ),
        ({"enable_hisparse": True}, "enable_hisparse True is not one of ['False']"),
        (
            {"expert_distribution_recorder_mode": "stat"},
            "expert_distribution_recorder_mode 'stat' is not one of ['None']",
        ),
        # the layer boundary's sums and norms as the launches reproduce them
        (
            {"enable_aiter_allreduce_fusion": True},
            "enable_aiter_allreduce_fusion True is not one of ['False']",
        ),
        (
            {"disable_custom_all_reduce": True},
            "disable_custom_all_reduce True is not one of ['False']",
        ),
        # SGLang's own arithmetic as the launches reproduce it; SGLang itself asks a
        # BITWISE spec of a deterministic server, and this one declares a tolerance
        (
            {"enable_deterministic_inference": True},
            [
                "enable_deterministic_inference True is not one of ['False']",
                "--enable-deterministic-inference needs a BITWISE spec, and this one "
                "is not",
            ],
        ),
        (
            {"enable_two_batch_overlap": True},
            "two-batch / single-batch overlap is in use and the spec does not "
            "accept it",
        ),
        (
            {"enable_hierarchical_cache": True},
            "KV offload is in use and the spec does not accept it",
        ),
    ],
    ids=lambda v: next(iter(v)) if isinstance(v, dict) else None,
)
def test_sglang_refuses_what_the_requirements_exclude(m31, monkeypatch, change, want):
    _, reasons = _startup_reasons(monkeypatch, _cfg(**change))
    assert reasons == ([want] if isinstance(want, str) else want)


def test_sglang_refuses_a_server_without_aiter(m31, monkeypatch):
    _startup_reasons(monkeypatch, _cfg())  # registers
    monkeypatch.setenv("SGLANG_USE_AITER", "0")
    model_config = SimpleNamespace(hf_config=_hf(), dtype=torch.bfloat16)
    _, reasons = binding.monokernel_disable_reasons(
        cfg=_cfg(),
        backend=sgl_amd_mono.BACKEND,
        model_config=model_config,
        isa="gfx942",
    )
    assert reasons == ["SGLANG_USE_AITER False is not True"]


def test_sglang_refuses_ragged_verify(m31, monkeypatch):
    monkeypatch.setenv("SGLANG_RAGGED_VERIFY_MODE", "compact")
    _, reasons = _startup_reasons(monkeypatch, _cfg())
    assert reasons == [
        "uneven tokens per request in verify (SGLANG_RAGGED_VERIFY_MODE) is in use "
        "and the spec does not accept it"
    ]


def test_sglang_routes_verify_steps_of_one_to_four_requests(m31):
    widths = m31.SPEC.widths("gfx942")
    # --cuda-graph-max-bs-decode 2 keeps its decode graphs; 4 gains the graph of
    # three requests, which a server without the flag pads to four
    cover = binding.covered_capture_sizes
    assert cover(widths=widths, tokens_per_request=8, sizes=[1, 2]) == [1, 2]
    assert cover(widths=widths, tokens_per_request=8, sizes=[1, 2, 4]) == [1, 2, 3, 4]
    # a larger server keeps its larger graphs, whose steps run SGLang's forward
    assert cover(widths=widths, tokens_per_request=8, sizes=[1, 2, 4, 8]) == [
        1,
        2,
        3,
        4,
        8,
    ]
    served = binding._served_keys(mode="target_verify", widths=widths, tokens=8)
    assert sorted(k.batch_size for k in served) == [1, 2, 3, 4]
    assert {k.rows for k in served} == set(widths)
