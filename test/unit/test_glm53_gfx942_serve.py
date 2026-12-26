# SPDX-License-Identifier: Apache-2.0
"""The GLM-5.3 spec on gfx942 (MI300X) on CPU: its registry entry and device limits,
the widths a step runs at, the reasons it refuses a setup with and the gfx950 ones it
does not ask for, what its build launches (every layer and the tail, layer 0 from
the step's tokens or, where its launch cannot read the embedding, from SGLang's
embedding rows; or, where the layers that run their own indexer cannot launch, the
layers that reuse a top-k and the tail, on ``mixed.MixedBuilt``) and with which
deadline, the caches a launch binds (the FNUZ MLA cache, a layer's index cache), and
the NextN draft, which keeps SGLang's path there: its build builds nothing and leaves
the draft's forward as it is.

The package picks its ISA directory once, at import (``sgl_amd_mono.glm53.ISA``), so
each case runs in a process of its own whose target is gfx942; the test process keeps
the target it has."""

import contextlib
import sys
from types import SimpleNamespace
from unittest import mock

import msgspec
import pytest
import torch
import triton_interpreter

try:
    from sglang.kernels.plugin_kernels.amd import spec as registry
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels import spec as registry

import sgl_amd_mono
from sgl_amd_mono.glm53 import draft as mtp
from sgl_amd_mono.glm53 import spec as glm53

TARGET, DRAFT = "GlmMoeDsaForCausalLM", "GlmMoeDsaForCausalLMNextN"
# the layers that run their own indexer (SGLang runs them where a launch cannot): the
# dense layers, then every fourth layer from 6
SGLANG = [0, 1, 2] + list(range(6, 78, 4))
LAUNCHED = [i for i in range(78) if i not in SGLANG]
VOCAB_ROWS = 154880 // 8
# a dense layer's MLP at TP8, as expert-shaped slices
DENSE_SLICES = 6


def _on_gfx942(monkeypatch, name, *args):
    """``name(*args)`` of this file in a process whose target is gfx942."""
    for var in ("SGLANG_AMD_MONO_ARCH", "FLYDSL_GPU_ARCH"):
        monkeypatch.setenv(var, "gfx942")
    monkeypatch.delenv("SGLANG_AMD_MONO_BLOCKS", raising=False)
    return triton_interpreter.run(__file__, name, *args)


# ------------------------------------------------------------- the registry entry
def _registered():
    sgl_amd_mono.register_specs()
    out = {"isa": glm53.ISA, "widths": list(glm53.WIDTHS), "rows": list(glm53.ROWS)}
    out["next_width"] = [glm53._width(r) for r in glm53.ROWS]
    out["tp8_widths"] = list(glm53.tp_widths(8))
    for arch, spec in ((TARGET, glm53.SPEC), (DRAFT, mtp.SPEC)):
        here, _ = registry.find_spec(
            backend=sgl_amd_mono.BACKEND, architectures=[arch], isa="gfx942"
        )
        other, why = registry.find_spec(
            backend=sgl_amd_mono.BACKEND, architectures=[arch], isa="gfx950"
        )
        out[arch] = {
            "name": spec.name,
            "found": here is spec,
            "gfx950": [other is None, why],
            "devices": {
                isa: [list(d.widths), list(d.tp_sizes), d.resident_blocks]
                for isa, d in spec.devices.items()
            },
            "features": sorted(f.name for f in spec.features),
        }
    return out


def test_gfx942_serves_up_to_16_rows_at_tp8(monkeypatch):
    r = _on_gfx942(monkeypatch, "_registered")
    assert r["isa"] == "gfx942"
    # the launch widths, and the width a step of 1 to 16 rows runs at
    assert r["widths"] == [2, 4, 8, 12, 16] == r["tp8_widths"]
    assert r["rows"] == list(range(1, 17))
    assert r["next_width"] == [2, 2, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12, 16, 16, 16, 16]
    limits = {"gfx942": [list(range(1, 17)), [8], 256]}
    for arch, name in ((TARGET, "glm53_hip"), (DRAFT, "glm53_nextn_hip")):
        spec = r[arch]
        assert spec["name"] == name and spec["found"], arch
        # SGLang refuses the start for a registered spec that lacks the device, so
        # the draft lists gfx942 with the target's rows; neither lists another ISA
        assert spec["devices"] == limits, arch
        missing, why = spec["gfx950"]
        assert missing and "gfx950" in why, arch
        assert spec["features"] == ["KV_OFFLOAD", "SPECULATIVE_DECODING"], arch


def test_the_gfx950_spec_is_what_it_was():
    # this process: no gfx942 target (the default, and the CI's nodes)
    if glm53.ISA != "gfx950":
        pytest.skip(f"this process builds for {glm53.ISA}")
    limits = registry.DeviceLimits(
        widths=tuple(range(1, 17)), tp_sizes=(2, 4, 8), resident_blocks=256
    )
    assert glm53.SPEC.devices == {"gfx950": limits} == mtp.SPEC.devices
    assert glm53.WIDTHS == (2, 4, 8, 12, 16) and glm53.TP_SIZES == (2, 4, 8)
    assert glm53.SPEC.name == "glm53_hip" and mtp.SPEC.name == "glm53_nextn_hip"
    assert glm53.SPEC.requires.env == {
        "SGLANG_DSA_FUSE_TOPK": True,
        "SGLANG_SIMULATE_UNIFORM_EXPERTS": False,
        "SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS": False,
    }
    assert glm53.SPEC.requires.server_args == {
        "kv_cache_dtype": frozenset({"auto", "bfloat16", "fp8_e4m3"}),
        "moe_runner_backend": frozenset({"auto", "aiter"}),
        "speculative_algorithm": frozenset({None, "EAGLE"}),
        "enable_hisparse": frozenset({False}),
        "expert_distribution_recorder_mode": frozenset({None}),
    }


# --------------------------------------------------------------- config reasons
def _config_reasons():
    from test_glm53_spec import CFG, GLM53, MTP

    def reasons(cfg=CFG, **hf):
        return glm53._config_disable_reasons(cfg, SimpleNamespace(**vars(GLM53) | hf))

    def cfg(base=CFG, **kw):
        return SimpleNamespace(**vars(base) | kw)

    fp4 = {"dtype": "fp4", "qscheme": "per_group", "group_size": 32}
    mxfp4 = {
        "quant_method": "quark",
        "global_quant_config": {
            "weight": {**fp4, "is_dynamic": False},
            "input_tensors": {**fp4, "is_dynamic": True},
        },
    }
    return {
        "fp8": reasons(),
        "mtp": reasons(MTP),
        "mxfp4": reasons(quantization_config=mxfp4),
        "bf16": reasons(quantization_config={}),
        "blocks": reasons(
            quantization_config={"quant_method": "fp8", "weight_block_size": [64, 64]}
        ),
        "dcp": reasons(cfg(dcp_size=2)),
        "tp2_mtp5": reasons(
            cfg(
                MTP,
                tp_size=2,
                speculative_num_steps=4,
                speculative_num_draft_tokens=5,
            )
        ),
        "tree": reasons(cfg(MTP, speculative_eagle_topk=2)),
        "page": reasons(cfg(page_size=16)),
        "offload": reasons(cfg(enable_lmcache=True)),
        "shape": reasons(index_topk_freq=8, moe_layer_freq=2),
        "rope": reasons(rope_parameters={"rope_type": "yarn"}),
    }


def test_config_reasons_on_gfx942(monkeypatch):
    r = _on_gfx942(monkeypatch, "_config_reasons")
    assert r["fp8"] == [] == r["mtp"]
    # the FP8 checkpoint alone: gfx950 serves the MXFP4 one, gfx942 names it
    only = (
        "gfx942 runs the FP8 block-128 checkpoint only (it has no scaled FP4 MFMA "
        "for the MXFP4 one): got quant_method "
    )
    assert r["mxfp4"] == [only + "'quark', weight_block_size None"]
    assert r["bf16"] == [only + "None, weight_block_size None"]
    assert r["blocks"] == [only + "'fp8', weight_block_size [64, 64]"]
    assert r["dcp"] == [
        "--dcp-size 2: the gfx942 launches are built without decode context parallelism"
    ]
    # TP8 alone (the device limits refuse TP2): gfx950's TP2 chain lengths are not asked
    assert r["tp2_mtp5"] == []
    # what the ISAs share
    assert r["tree"] == [
        "MTP verifies one draft chain: topk 1, draft tokens = steps + 1"
    ]
    assert r["page"] == ["--page-size 16: the DSA caches need 64"]
    assert r["offload"] == ["KV offload other than HiCache"]
    assert len(r["shape"]) == 2 and "index_topk_freq" in r["shape"][0]
    assert "every layer after the dense ones to be MoE" in r["shape"][1]
    assert r["rope"] == ["RoPE 'yarn': the kernel's softmax scale is unscaled"]


# ---------------------------------------------------------------- model reasons
def _fnuz_layers():
    """GLM-5.3 as SGLang loads it on gfx942: FNUZ experts and absorbed W_UK / W_UV."""
    from test_glm53_gfx942_spec import _layers

    return _layers()


def _model_reasons():
    import sglang.srt.runtime_context as runtime_context
    from sglang.srt.layers.moe.utils import MoeRunnerBackend
    from test_glm53_gfx942_spec import FNUZ, OCP, _absorbed, _moe
    from test_glm53_spec import GLM53, _dense_layer, _layer, _lp, _model

    weights = glm53.isa("weights")
    asked = []

    def head(model, tp, rank):
        asked.append(("LM head", tp, rank))

    def embedding(*args):
        raise ValueError("an embedding no launch reads")

    def reasons(layers, lp=None):
        return glm53._model_disable_reasons(_model(layers, lp), GLM53, {})

    with (
        mock.patch.object(
            runtime_context,
            "get_parallel",
            lambda: SimpleNamespace(tp_size=8, tp_rank=3),
        ),
        mock.patch.object(weights, "head_weights", head),
        mock.patch.object(weights, "embedding", embedding),
    ):
        out = {"good": reasons(_fnuz_layers())}
        # what gfx950 refuses on the layers SGLang runs here: an indexer other than
        # the gfx950 fused one, a dense MLP the launches cannot slice, row-major
        # projections, an indexer-less dense layer 1
        theirs = _fnuz_layers()
        theirs[6] = _absorbed(
            _layer(experts_dtype=torch.float16, shuffled=False, fused_indexer=False),
            dtype=OCP,
        )
        theirs[1] = _absorbed(_dense_layer(indexer=True, inter=1600))
        theirs[2] = _absorbed(_dense_layer(dtype=torch.float16))
        out["their_layers"] = reasons(theirs)
        # the layers that launch: each tensor a launch cannot read is a reason
        ours = _fnuz_layers()
        ours[3] = _moe(experts_dtype=OCP)
        ours[4] = _moe(shuffled=False)
        ours[5] = _absorbed(_layer(experts_dtype=FNUZ, indexer=False), heads=16)
        ours[7] = _moe(runner=MoeRunnerBackend.TRITON)
        out["our_layers"] = reasons(ours)
        # the tail is a launch on both ISAs
        lp = _lp(use_attn_tp_group=True, use_fp32_lm_head=True, logit_scale=0.5)
        out["tail"] = reasons(_fnuz_layers(), lp)
        weights.head_weights = mock.Mock(side_effect=ValueError("an fp8 LM head"))
        out["head"] = reasons(_fnuz_layers())
    out["asked"] = asked[:1]
    return out


def test_model_reasons_on_gfx942(monkeypatch):
    r = _on_gfx942(monkeypatch, "_model_reasons")
    assert r["good"] == []
    # this rank's LM head shard is checked; an embedding no launch can read is not
    # a refusal (the build logs it and keeps layer 0 on SGLang's embedding rows)
    assert r["asked"] == [["LM head", 8, 3]]
    assert r["their_layers"] == []
    assert [x.split(":")[0] for x in r["our_layers"]] == [
        "layer 3",
        "layer 5",
        "layer 7",
        "fused_qkv_a_proj_with_mqa of layer 4",
    ], r["our_layers"]
    assert "got torch.float8_e4m3fn" in r["our_layers"][0]
    assert "needs w_kc [8, 192, 512]" in r["our_layers"][1]
    assert "AITER MoE runner" in r["our_layers"][2]
    assert len(r["tail"]) == 3 and "all-gathers the logits" in r["tail"][0]
    assert "LM head in bf16" in r["tail"][1] and "logit_scale" in r["tail"][2]
    assert r["head"] == ["LM head: an fp8 LM head"]


# ----------------------------------------------------------------------- build
class _BuildWeights(msgspec.Struct, frozen=True):
    """A layer's weights as the build reads them."""

    shuffled: bool = True
    dense: int = 0
    index: object = None
    mxfp4: bool = False
    w_r: object = None


class _BuildRuntime:
    def __init__(self, key, rank, group, device, epochs):
        self.key, self.deadline, self.compiled = key, None, 0

    def set_deadline(self, seconds):
        self.deadline = seconds

    def precompile(self):
        self.compiled += 1


def _guard() -> dict:
    """Nothing where ``common.guard`` imports; without AITER, which it imports, a
    stand-in of what the build reads of it (no fault injection, its longest
    deadline, the words of a guard block)."""
    try:
        from sgl_amd_mono.common import guard  # noqa: F401
    except ModuleNotFoundError:
        guard = SimpleNamespace(
            fault_injection=lambda rank: None,
            MAX_DEADLINE_TICKS=5497,
            CLOCK_HZ=1,
            GUARD_WORDS=8,
        )
        return {"sgl_amd_mono.common.guard": guard}
    return {}


def _built_on_gfx942(
    routed, kv_cache_dtype="fp8_e4m3", watchdog=300.0, why=(), embed_why=()
):
    """``glm53._build`` on the GLM-5.3 layer structure with stand-in weights and
    runtimes, for the rows SGLang routes. ``why``: the reasons the layers that run
    their own indexer cannot launch (none: every layer launches); ``embed_why``: the
    reasons layer 0's launch cannot start from the step's tokens (none: it does)."""
    import sglang.srt.runtime_context as runtime_context
    from test_glm53_spec import _Lm

    from sgl_amd_mono.glm53 import mixed

    runner, weights = glm53.isa("runner"), glm53.isa("weights")
    admission = glm53.isa("admission")
    model = _Lm()
    norm = SimpleNamespace(weight=torch.zeros(1))
    model.model.layers = [
        SimpleNamespace(
            input_layernorm=norm,
            self_attn=SimpleNamespace(indexer="indexer" if i in SGLANG else None),
            mlp=SimpleNamespace(**({"gate_up_proj": None} if i < 3 else {})),
        )
        for i in range(78)
    ]
    read, tables, ops, heads, asked = [], [], [], [], []

    def layer_weights(layer, i, tp, copies):
        read.append(i)
        copies["router packed", i] = torch.zeros(1)
        return _BuildWeights(
            index="table" if i in SGLANG else None,
            dense=DENSE_SLICES if i < 3 else 0,
        )

    def rope_tables(layers, copies):
        tables.append(len(layers))
        return (torch.zeros(202752, 1),) * 2

    emb = torch.zeros(VOCAB_ROWS, 1)

    def embed_reasons(model, tp, rank):
        # asked only where every layer is a launch
        asked.append((tp, rank))
        return list(embed_why)

    def embedding(model, tp, rank):
        if why or embed_why:
            raise AssertionError("no launch reads the embedding in this build")
        return emb

    head = SimpleNamespace(w_head=torch.zeros(VOCAB_ROWS, 1))
    # SGLang's deadline: half the watchdog, at most 60 s
    deadline = min(60.0, 0.5 * watchdog)
    ctx = SimpleNamespace(widths=tuple(routed), deadline_s=deadline, copies={})
    parallel = SimpleNamespace(
        tp_size=8, tp_rank=0, tp_group=SimpleNamespace(cpu_group=None)
    )
    context = SimpleNamespace(context_len=202752)
    warning, info = mock.Mock(), mock.Mock()
    with contextlib.ExitStack() as stack:
        for p in (
            mock.patch.dict(sys.modules, _guard()),
            mock.patch.object(runtime_context, "get_parallel", lambda: parallel),
            mock.patch.object(
                runtime_context,
                "get_model",
                lambda: SimpleNamespace(kv_cache_dtype=kv_cache_dtype),
            ),
            mock.patch.object(runtime_context, "process_model_config", lambda: context),
            mock.patch.object(
                runtime_context,
                "get_device",
                lambda: SimpleNamespace(watchdog_timeout=watchdog),
            ),
            mock.patch.object(weights, "layer_weights", layer_weights),
            mock.patch.object(admission, "indexer_reasons", lambda m, tp: list(why)),
            mock.patch.object(admission, "embed_reasons", embed_reasons),
            mock.patch.object(mixed.logger, "warning", warning),
            mock.patch.object(mixed.logger, "info", info),
            mock.patch.object(weights, "rope_tables", rope_tables),
            mock.patch.object(weights, "embedding", embedding),
            mock.patch.object(weights, "head_weights", lambda *a: head),
            mock.patch.object(runner, "Glm53Runtime", _BuildRuntime),
            mock.patch.object(
                runner, "Glm53LayerOp", lambda rt, w, n: ops.append((rt, n)) or rt
            ),
            mock.patch.object(
                runner, "Glm53HeadOp", lambda rt, w: heads.append(rt) or rt
            ),
        ):
            stack.enter_context(p)
        built = glm53._build(model, SimpleNamespace(num_hidden_layers=78), ctx)
    past = registry.ShapeKey(forward_mode="decode", batch_size=17, tokens_per_request=1)
    kind_of = {
        i: kind
        for kind, ids in admission.launch_kinds(
            model.model.layers, sorted(built._layers), from_tokens=built.from_tokens
        ).items()
        for i in ids
    }
    return {
        "from_tokens": built.from_tokens,
        "embed_asked": asked,
        # layer 0 reads this rank's embedding rows where a layer reads its router
        "layer_0_reads_embedding": built._layers[min(built._layers)].w.w_r is emb,
        "routers": sorted({str(L.w.w_r) for i, L in built._layers.items() if i != 0}),
        "said": [c.args[0] % c.args[1:] for c in info.call_args_list],
        "warned": [c.args[0] % c.args[1:] for c in warning.call_args_list],
        "kinds": sorted(set(kind_of.values())),
        "mixed": type(built) is mixed.MixedBuilt,
        "widths": list(built.widths),
        "max_rows": built.max_rows,
        "launched": sorted(built._layers),
        "read": read,
        "tables": tables,
        "copies": len(ctx.copies),
        "runtimes": sorted(f"{w} {kind}" for w, kind in built.runtimes),
        "keys": {
            f"{w} {kind}": msgspec.structs.asdict(rt.key)
            for (w, kind), rt in built.runtimes.items()
        },
        "deadlines": {
            f"{w} {kind}": rt.deadline for (w, kind), rt in built.runtimes.items()
        },
        "compiled": sorted({rt.compiled for rt in built.runtimes.values()}),
        # each layer's op per width, on the width's runtime of its kind, numbered in
        # order
        "ordinals": {
            f"{w} {kind}": [n for rt, n in ops if rt is built.runtimes[w, kind]]
            for w, kind in built.runtimes
            if kind != "head"
        },
        "ops": {
            str(w): all(
                built._layers[i].ops[w] is built.runtimes[w, kind_of[i]]
                for i in built._layers
            )
            for w in built.widths
        },
        "tails": all(built.heads[w] is built.runtimes[w, "head"] for w in built.widths),
        "xin": {str(w): list(t.shape) for w, t in built.xin.items()},
        "past_16_rows": built.forward(registry.Plan(key=past), "ids", "pos", "batch"),
    }


# what keeps the layers that run their own indexer on SGLang's forward
WHY = ("layer 6: its indexer caches MXFP4 keys",)


def _decode_build():
    return _built_on_gfx942(range(1, 17))


def _decode_build_without_the_indexer_layers():
    return _built_on_gfx942(range(1, 17), why=WHY)


# what keeps layer 0 a dense launch on SGLang's embedding rows
EMBED_WHY = ("the input embedding: needs an unquantized input embedding, got X",)


def _decode_build_on_the_embedding_rows():
    return _built_on_gfx942(range(1, 17), embed_why=EMBED_WHY)


def _mtp_build():
    # MTP verify steps of 1 to 4 requests x 4 draft tokens, the bf16 MLA cache, the
    # fault test's watchdog
    return _built_on_gfx942((4, 8, 12, 16), kv_cache_dtype="auto", watchdog=20.0)


def _mtp_build_without_the_indexer_layers():
    return _built_on_gfx942(
        (4, 8, 12, 16), kv_cache_dtype="auto", watchdog=20.0, why=WHY
    )


def _two_row_build():
    return _built_on_gfx942((1, 2))


SHARED_KEY = {
    "tp": 8,
    "launches_per_step": 57,
    "with_indexer": False,
    "index_max_seq": 0,
    "fp8_shuffled": True,
    "kv_fp8": True,
    "fault_site": 0,
    "fault_after": 0,
    "stop": True,
    "dense": 0,
    "tokens": False,
    "head": False,
    "vocab_rows": 0,
    "mxfp4": False,
    "native_fp4": False,
}


def test_the_gfx942_build_launches_every_layer_and_the_tail(monkeypatch):
    r = _on_gfx942(monkeypatch, "_decode_build")
    assert r["mixed"] and r["widths"] == [2, 4, 8, 12, 16] and r["max_rows"] == 16
    assert r["launched"] == list(range(78))
    # every layer's weights are read and copied; one rotary table for them
    assert r["read"] == list(range(78)) and r["tables"] == [78] and r["copies"] == 78
    assert r["warned"] == [] and r["said"] == [
        "monokernel glm53_hip: on gfx942 the 78 layers and the tail run as launches "
        "(1 embed, 2 dense, 18 index, 57 shared)",
        "monokernel glm53_hip: on gfx942 layer 0's launch starts from the step's "
        "tokens: it reads SGLang's embedding rows in place, and a step runs neither "
        "SGLang's embedding nor its all-reduce",
    ]
    # layer 0 starts from the step's tokens: this rank's embedding rows in its
    # router's place, asked for once, at this rank
    assert r["from_tokens"] and r["embed_asked"] == [[8, 0]]
    assert r["layer_0_reads_embedding"] and r["routers"] == ["None"]
    # per width: a runtime a kind and the tail's; layer 0 has its own
    assert r["kinds"] == ["dense", "embed", "index", "shared"]
    assert r["runtimes"] == sorted(
        f"{w} {k}"
        for w in (2, 4, 8, 12, 16)
        for k in ("dense", "embed", "head", "index", "shared")
    )
    for w in (2, 4, 8, 12, 16):
        shared = {"rows": w, **SHARED_KEY}
        assert r["keys"][f"{w} shared"] == shared
        # the layers that run their indexer score the served context's keys
        assert r["keys"][f"{w} index"] == {
            **shared,
            "launches_per_step": 18,
            "with_indexer": True,
            "index_max_seq": 202752,
        }
        dense = {
            **shared,
            "launches_per_step": 2,
            "with_indexer": True,
            "index_max_seq": 202752,
            "dense": DENSE_SLICES,
        }
        assert r["keys"][f"{w} dense"] == dense
        # layer 0: a dense layer from the step's tokens, on this rank's vocabulary
        assert r["keys"][f"{w} embed"] == {
            **dense,
            "launches_per_step": 1,
            "tokens": True,
            "vocab_rows": VOCAB_ROWS,
        }
        assert r["keys"][f"{w} head"] == {
            **shared,
            "launches_per_step": 1,
            "kv_fp8": False,
            "head": True,
            "vocab_rows": VOCAB_ROWS,
        }
        assert r["ordinals"][f"{w} embed"] == [0]
        assert r["ordinals"][f"{w} dense"] == [0, 1]
        assert r["ordinals"][f"{w} index"] == list(range(18))
        assert r["ordinals"][f"{w} shared"] == list(range(57))
        assert r["ops"][str(w)] and r["xin"][str(w)] == [w, 6144]
        # a step's first launch is layer 0's, from the step's tokens: its runtime
        # waits up to half the watchdog for the ranks' hosts; the others keep the
        # framework's deadline
        assert r["deadlines"][f"{w} embed"] == 150.0
        for kind in ("dense", "index", "shared", "head"):
            assert r["deadlines"][f"{w} {kind}"] == 60.0
    assert r["tails"] and r["compiled"] == [1]
    assert r["past_16_rows"] == "the model's forward"


def test_the_gfx942_build_keeps_layer_0_on_the_embedding_rows_when_it_cannot_read_them(
    monkeypatch,
):
    r = _on_gfx942(monkeypatch, "_decode_build_on_the_embedding_rows")
    assert r["mixed"] and r["widths"] == [2, 4, 8, 12, 16] and r["max_rows"] == 16
    assert r["launched"] == list(range(78))
    assert r["read"] == list(range(78)) and r["tables"] == [78] and r["copies"] == 78
    # the reason is logged, not a refusal: layer 0 is a dense launch on SGLang's
    # embedding rows, in the runtime of the dense layers 1 and 2
    assert r["warned"] == [
        "monokernel glm53_hip: on gfx942 layer 0 is a dense launch on the rows of "
        "SGLang's embedding and its all-reduce, not a launch from the step's tokens: "
        "the input embedding: needs an unquantized input embedding, got X"
    ]
    assert r["said"] == [
        "monokernel glm53_hip: on gfx942 the 78 layers and the tail run as launches "
        "(3 dense, 18 index, 57 shared), from SGLang's embedding rows"
    ]
    assert not r["from_tokens"] and r["embed_asked"] == [[8, 0]]
    assert not r["layer_0_reads_embedding"]
    # per width: a runtime a kind and the tail's; no layer starts from the tokens
    assert r["kinds"] == ["dense", "index", "shared"]
    assert r["runtimes"] == sorted(
        f"{w} {k}"
        for w in (2, 4, 8, 12, 16)
        for k in ("dense", "head", "index", "shared")
    )
    for w in (2, 4, 8, 12, 16):
        shared = {"rows": w, **SHARED_KEY}
        assert r["keys"][f"{w} shared"] == shared
        assert r["keys"][f"{w} dense"] == {
            **shared,
            "launches_per_step": 3,
            "with_indexer": True,
            "index_max_seq": 202752,
            "dense": DENSE_SLICES,
        }
        assert r["ordinals"][f"{w} dense"] == [0, 1, 2]
        assert r["ordinals"][f"{w} index"] == list(range(18))
        assert r["ordinals"][f"{w} shared"] == list(range(57))
        assert r["ops"][str(w)] and r["xin"][str(w)] == [w, 6144]
        # a step's first launch is layer 0's, a dense launch on SGLang's embedding
        # rows: the dense runtime waits up to half the watchdog for the ranks' hosts;
        # the others keep the framework's deadline
        assert r["deadlines"][f"{w} dense"] == 150.0
        for kind in ("index", "shared", "head"):
            assert r["deadlines"][f"{w} {kind}"] == 60.0
    assert r["tails"] and r["compiled"] == [1]
    assert r["past_16_rows"] == "the model's forward"


def test_the_gfx942_build_keeps_the_indexer_layers_on_sglang_when_they_cannot_launch(
    monkeypatch,
):
    r = _on_gfx942(monkeypatch, "_decode_build_without_the_indexer_layers")
    assert r["mixed"] and r["widths"] == [2, 4, 8, 12, 16] and r["max_rows"] == 16
    assert r["launched"] == LAUNCHED and len(LAUNCHED) == 57
    # the reasons are logged, not a refusal
    assert r["warned"] == [
        "monokernel glm53_hip: on gfx942 the 21 layers that run their own indexer run "
        "SGLang's layer forward: layer 6: its indexer caches MXFP4 keys"
    ]
    assert r["said"][0] == (
        "monokernel glm53_hip: on gfx942 the 57 layers that reuse the previous "
        "layer's top-k and the tail run as launches; the other 21 layers run "
        "SGLang's layer forward"
    )
    # only their weights are read and copied; one rotary table for them
    assert r["read"] == LAUNCHED and r["tables"] == [57] and r["copies"] == 57
    # no layer starts from the step's tokens: the embedding is not asked about
    assert not r["from_tokens"] and r["embed_asked"] == []
    assert not r["layer_0_reads_embedding"]
    # per width: one runtime for the 57 layers and the tail's; no kind with an indexer
    assert r["kinds"] == ["shared"]
    assert r["runtimes"] == sorted(
        f"{w} {k}" for w in (2, 4, 8, 12, 16) for k in ("head", "shared")
    )
    for w in (2, 4, 8, 12, 16):
        assert r["keys"][f"{w} shared"] == {"rows": w, **SHARED_KEY}
        assert r["keys"][f"{w} head"] == {
            **r["keys"][f"{w} shared"],
            "launches_per_step": 1,
            "kv_fp8": False,
            "head": True,
            "vocab_rows": VOCAB_ROWS,
        }
        assert r["ordinals"][f"{w} shared"] == list(range(57)) and r["ops"][str(w)]
        assert r["xin"][str(w)] == [w, 6144]
        # a step's first launch is layer 3's: its runtime waits up to half the
        # watchdog for the ranks' hosts; the tail keeps the framework's deadline
        assert r["deadlines"][f"{w} shared"] == 150.0
        assert r["deadlines"][f"{w} head"] == 60.0
    assert r["tails"] and r["compiled"] == [1]
    assert r["past_16_rows"] == "the model's forward"


def test_the_gfx942_build_takes_the_widths_the_server_routes(monkeypatch):
    r = _on_gfx942(monkeypatch, "_mtp_build")
    assert r["widths"] == [4, 8, 12, 16] and r["launched"] == list(range(78))
    for width in (4, 8, 12, 16):
        for kind in ("dense", "index", "shared"):
            assert r["keys"][f"{width} {kind}"]["kv_fp8"] is False
    # the fault test's 20 s watchdog: half of it is the framework's deadline already
    assert set(r["deadlines"].values()) == {10.0}
    r = _on_gfx942(monkeypatch, "_mtp_build_without_the_indexer_layers")
    assert r["widths"] == [4, 8, 12, 16] and r["launched"] == LAUNCHED
    for width in (4, 8, 12, 16):
        assert r["keys"][f"{width} shared"]["kv_fp8"] is False
    assert set(r["deadlines"].values()) == {10.0}
    r = _on_gfx942(monkeypatch, "_two_row_build")
    assert r["widths"] == [2] and r["max_rows"] == 2
    assert r["runtimes"] == ["2 dense", "2 embed", "2 head", "2 index", "2 shared"]


# ------------------------------------------------------ the caches a launch binds
def _bound_caches():
    """What ``_Built._bind`` takes as a layer's caches on gfx942, by the MLA cache
    dtype the launch's runtime holds (``Glm53Runtime.kv_dtype``: ``config.FP8_DTYPE``
    for an FP8 cache, bf16 otherwise) and, for a layer that runs its indexer, by its
    index cache."""
    config, runner = glm53.isa("config"), glm53.isa("runner")
    fp8, fnuz = getattr(torch, config.FP8_DTYPE), torch.float8_e4m3fnuz
    row, page = runner.KV_ROW, runner.INDEX_PAGE_BYTES
    mla = {
        "FNUZ": torch.zeros(130, 1, row, dtype=fnuz),
        "OCP": torch.zeros(130, 1, row, dtype=torch.float8_e4m3fn),
        "scaled FNUZ": torch.zeros(130, 1, 656, dtype=fnuz),
        "bf16": torch.zeros(130, 1, row, dtype=torch.bfloat16),
        "strided FNUZ": torch.zeros(130, 2, row, dtype=fnuz)[:, ::2],
    }
    index = {
        "uint8 pages": torch.zeros(3, page, dtype=torch.uint8),
        "int8 pages": torch.zeros(3, page, dtype=torch.int8),
        "strided pages": torch.zeros(3, 2 * page, dtype=torch.uint8)[:, ::2],
    }

    def bind(kv, kv_dtype, idx=None):
        pool = SimpleNamespace(
            get_key_buffer=lambda i: kv, get_index_k_with_scale_buffer=lambda i: idx
        )
        weights = SimpleNamespace(index=None if idx is None else "the indexer's")
        layer = glm53._Layer(5, None, weights)
        with mock.patch(
            "sglang.srt.model_executor.forward_context.get_token_to_kv_pool",
            return_value=pool,
        ):
            try:
                glm53._Built._bind(layer, kv_dtype=kv_dtype)
            except RuntimeError as e:
                return str(e)
        c = layer.caches
        return [
            str(c.kv.dtype),
            list(c.kv.shape),
            None if c.idx is None else [str(c.idx.dtype), list(c.idx.shape)],
        ]

    return {
        "fp8_dtype": config.FP8_DTYPE,
        "row": row,
        "page": page,
        "fp8": {name: bind(kv, fp8) for name, kv in mla.items()},
        "bf16": {name: bind(kv, torch.bfloat16) for name, kv in mla.items()},
        "index": {name: bind(mla["FNUZ"], fp8, idx) for name, idx in index.items()},
    }


def test_a_gfx942_launch_binds_the_fnuz_mla_cache_alone(monkeypatch):
    r = _on_gfx942(monkeypatch, "_bound_caches")
    assert r["fp8_dtype"] == "float8_e4m3fnuz" and r["row"] == 576

    def refused(dtype, shape, needs):
        return (
            f"GLM-5.3 monokernel: layer 5: MLA cache torch.{dtype} {shape}; needs "
            f"contiguous torch.{needs} [slots, 1, 576]"
        )

    # an FP8 launch addresses 576-byte FNUZ rows: OCP E4M3 (gfx950's cache, whose
    # 0x80 is -0 and FNUZ's NaN), the scaled row of the other DSA backends (512
    # values, 4 f32 scales, then the bf16 rope) or bf16 would be read as wrong keys
    # without an error
    fnuz = "float8_e4m3fnuz"
    assert r["fp8"] == {
        "FNUZ": ["torch.float8_e4m3fnuz", [130, 576], None],
        "OCP": refused("float8_e4m3fn", (130, 1, 576), fnuz),
        "scaled FNUZ": refused(fnuz, (130, 1, 656), fnuz),
        "bf16": refused("bfloat16", (130, 1, 576), fnuz),
        "strided FNUZ": refused(fnuz, (130, 1, 576), fnuz),
    }
    # and a launch built for the bf16 cache none of the FP8 ones
    assert r["bf16"] == {
        "FNUZ": refused(fnuz, (130, 1, 576), "bfloat16"),
        "OCP": refused("float8_e4m3fn", (130, 1, 576), "bfloat16"),
        "scaled FNUZ": refused(fnuz, (130, 1, 656), "bfloat16"),
        "bf16": ["torch.bfloat16", [130, 576], None],
        "strided FNUZ": refused(fnuz, (130, 1, 576), "bfloat16"),
    }
    # a layer that runs its indexer: SGLang's index cache as pages of 64 keys, 132
    # bytes a key (128 FP8 values and an f32 scale)
    assert r["page"] == 64 * 132
    bound = ["torch.float8_e4m3fnuz", [130, 576], ["torch.uint8", [3, 64, 132]]]
    index = (
        "GLM-5.3 monokernel: layer 5: index cache torch.{} (3, 8448); needs "
        "contiguous uint8"
    )
    assert r["index"] == {
        "uint8 pages": bound,
        "int8 pages": index.format("int8"),
        "strided pages": index.format("uint8"),
    }


# ------------------------------------------------------------------ the draft
def _draft_on_sglangs_path():
    from test_glm53_draft import _Lm

    lm = _Lm()
    original = lm.forward
    ctx = SimpleNamespace(widths=(4, 8), deadline_s=60.0, copies={})
    # an import of one of these fails in here
    gfx950 = {
        f"sgl_amd_mono.glm53.gfx950.{name}": None
        for name in ("kernel", "layout", "runner", "weights")
    }
    said = mock.patch.object(mtp.logger, "warning")
    with said as warning, mock.patch.dict(sys.modules, gfx950):
        reasons = mtp._standard_reasons(lm, None)
        built = mtp._build(lm, None, ctx)
        model_reasons = mtp._model_disable_reasons(lm, None, {})
    return {
        "reasons": reasons,
        "type": type(built) is mtp._Standard,
        "unwrapped": lm.forward == original,
        "own_logits": lm.logits_processor._get_logits == lm._own_logits,
        "copies": len(ctx.copies),
        "said": warning.call_args.args[0] % warning.call_args.args[1:],
        "model_reasons": model_reasons,
    }


def test_the_gfx942_draft_runs_sglangs_forward(monkeypatch):
    # the launches take the target's steps. The draft's spec is found on gfx942 (SGLang
    # refuses a start whose draft has a spec without the server's device:
    # test_gfx942_serves_up_to_8_rows_at_tp8) and refuses nothing; its build leaves
    # the draft as it is, nothing built, no wrapper, the logits processor its own,
    # and imports none of gfx950's kernel, layout, runner or weights
    r = _on_gfx942(monkeypatch, "_draft_on_sglangs_path")
    assert r["reasons"] == [
        "on gfx942 the launches take the target's decode and verify steps, and the "
        "NextN draft's steps run SGLang's forward"
    ]
    assert r["type"] and r["unwrapped"] and r["own_logits"] and r["copies"] == 0
    assert r["model_reasons"] == []
    assert r["said"] == (
        "monokernel glm53_nextn_hip: the MTP draft runs SGLang's path: on gfx942 the "
        "launches take the target's decode and verify steps, and the NextN draft's "
        "steps run SGLang's forward"
    )
