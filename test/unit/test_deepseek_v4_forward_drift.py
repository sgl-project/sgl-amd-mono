"""The SGLang methods DeepSeek-V4-Pro's span launches stand in for, pinned by
source digest on SGLang 2b9bb09cff.

``layer_launch.py`` switches each served layer's ``forward`` to two launches for the
length of a routed DSpark verify step, with SGLang's indexer scoring and sparse
attention between them. The launches compute what these methods compute, and the
glue keeps the calls around them as SGLang makes them. ``SGLANG_READS`` catches a
rename. It cannot catch a changed branch, and a changed branch here gives wrong
tokens on routed steps and right tokens everywhere else.

The digests are of the source text (no SGLang module is imported), so the test
fails on any change of one of these methods, a comment included. When it does:
read the SGLang change next to what is named below, update the launch or the glue
if a routed verify step is affected, then put the new digest here in the same
commit.

Listed are definitions in the files of this model family: ``srt/models/deepseek_*``,
``srt/models/deepseek_common/``, ``srt/layers/attention/dsv4/`` and the HIP backend's
file, and two files that this family alone imports (``srt/layers/moe/hash_topk.py``,
``srt/layers/mori_gemm_ar.py``). A definition on a launch's path in a file that other
models use as well is not listed: its source changes with those models. The package's
README names those (Files, Tests).
"""

import ast
import hashlib
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

import pytest

ROOT = Path(find_spec("sglang").origin).resolve().parent

# (file under the sglang package, definition) -> (sha256 prefix of its source, "new|old"
# where the launch stands in for the definition as each of those SGLang versions has
# it; what in sgl_amd_mono/deepseek_v4 stands in for it or follows it)
PINNED = {
    # SGLang #60069: the attention's call also enters attn_block_scope, a null context
    # while SGLANG_HIP_DSV4_ATTN_BLOCK is off (its default); the layer runs the
    # statements it ran
    ("srt/models/deepseek_v4_platform_stage.py", "NonCudaDecoderMixin.forward"): (
        "2b60ca945a596637|41cbbdddd8cb7288",
        "layer_launch.LayerForward (the whole layer at a routed step: the opening "
        "boundary and the attention's front in the pre launch, SGLang's sparse "
        "attention, the rest of the layer in the post launch)",
    ),
    # SGLang #60271: the switch in front of the fused verify store is gone; it was on by
    # default, and that branch is the one that stays. SGLang #48093: the BF16 verify
    # branch keeps kv as the strided slice of qkv_a on gfx1250 alone; on gfx950 the
    # method runs the statements it ran
    ("srt/models/deepseek_v4.py", "MQALayer._forward_prepare"): (
        "564bb2885f17f9ef|10f331281471fa25|241684749d7c188c",
        "the pre launch (the front and the compressors) and "
        "layer_launch.LayerForward._attention_after_pre, which runs the indexer's "
        "scoring as this method calls it",
    ),
    # SGLang #45729: a branch for decode DP under prefill CP, where
    # cp_decode_attn_mode is "dp". SGLang grants that mode to DeepSeek-V4.1 on SM90
    # alone (arg_groups/model_hook.py), so a routed step does not take the branch;
    # without it the same statements run. SGLang #60271: the error raised with the fused
    # verify store switched off is gone, with the switch. SGLang #59149: the NPU's half
    # of enable_multi_stream is a method call, made on the NPU alone; elsewhere the
    # condition has the value it had
    ("srt/models/deepseek_v4.py", "MQALayer.forward"): (
        "d3d029efaefe8b9a|04cdfeed9bc0a3f3|f0bef75e07064fb1",
        "layer_launch.LayerForward._attention and _arm (the order: the prepare, the "
        "sparse attention on the pre launch's packed Q, wo_a, wo_b)",
    ),
    # SGLang #60069: the two FP8 branches hand on preshuffled=self.wo_a_preshuffled,
    # which is True where SGLANG_HIP_DSV4_O_PROJ_GEMM (off by default) shuffled
    # wo_a.weight in place at load. Unset, the same GEMM runs on the row-major weight
    # the post launch reads
    ("srt/models/deepseek_v4.py", "MQALayer._project_wo_a"): (
        "aee0549c13f8040e|8474c5e6c46b8d4d",
        "the post launch's wo_a (on the decode's MXFP8 output, which "
        "layer_launch.LayerForward._attention hands on)",
    ),
    ("srt/models/deepseek_v4.py", "MQALayer._project_wo_b"): (
        "be7f75805d301bce",
        "the post launch's wo_b and the all-reduce after it",
    ),
    ("srt/models/deepseek_v4_platform_stage.py", "_prepare_ffn_input"): (
        "fc05009bb3b766ec",
        "the post launch's closing boundary of the attention half; "
        "layer_launch.LayerForward._run calls it where the attention gave no fused "
        "decode output",
    ),
    # SGLang #58234, here and in HashTopK.forward and forward_gate: a router that also
    # sorts for the experts, armed by SGLANG_HIP_DSV4_TP_MOE_ROUTER_SORT (off by
    # default). Unarmed, the three run the statements they ran
    (
        "srt/models/deepseek_v4_platform_stage.py",
        "NonCudaDecoderMixin._run_moe_ffn_dp_sync",
    ): (
        "d00b9b71637e6c90|94eb58d81bb97d2e",
        "the post launch's FFN half, which moves no rows as MoeRowTransport does "
        "(layer_launch.server_blockers: no attention DP, no MoE all-to-all)",
    ),
    # SGLang #60069, here and in compute_kv_score, forward_unified and
    # _forward_compress_all_in_one: a kv_score kept in bf16 for a compress kernel that
    # widens it on load, for a compressor an armed attn_block_scope names
    # (SGLANG_HIP_DSV4_ATTN_BLOCK, off by default). Unarmed, keep_bf16 and
    # bf16_kv_score are False and the four run the statements they ran
    ("srt/layers/attention/dsv4/compressor.py", "Compressor._compute_wkv_gate"): (
        "482093f478d03c1c|35bb85329b0f2434",
        "the pre launch's compressor projections (the attention's and the indexer's)",
    ),
    (
        "srt/layers/attention/dsv4/compressor_v2.py",
        "CompressorBackendMixin._forward_compress_all_in_one",
    ): (
        "f825bba00bae17e2|328d87636d54d89a",
        "the pre launch's state rows and block tails (the compress this method runs "
        "on a step's rows)",
    ),
    ("srt/layers/attention/dsv4/indexer.py", "C4Indexer.forward"): (
        "4d66b216c41ea596",
        "layer_launch.LayerForward._attention_after_pre's call of the indexer",
    ),
    (
        "srt/layers/attention/dsv4/indexer.py",
        "C4IndexerBackendMixin._forward_prepare_normal",
    ): (
        "7e724861944d1fac",
        "layer_launch.LayerForward._attention_after_pre (the indexer scores a pre "
        "launch's q and weights with skip_compressor: no compressor call)",
    ),
    ("srt/layers/attention/dsv4/indexer.py", "C4Indexer.compute_weights"): (
        "b76a36c4efb23ee1",
        "the pre launch's idx.weights, given to the indexer "
        "(layer_launch.LayerForward._attention_after_pre)",
    ),
    ("srt/layers/attention/dsv4/indexer.py", "C4Indexer.compute_q"): (
        "ca623ae3696705b9",
        "the pre launch's idx.q_fp4 and idx.q_scale, given to the indexer "
        "(layer_launch.LayerForward._attention_after_pre)",
    ),
    # SGLang #59985: the two second-stream branches are passed over when the method
    # is called with skip_shared_experts. Both want the shared experts not fused; a
    # served layer has them fused (layer_state.moe_blockers), so it takes neither,
    # with the argument or without, and reaches forward_normal as before.
    # SGLang #60361: the branch of an all-to-all MoE backend first tries the NPU's
    # MegaMoE with fused shared experts; a served server has no such backend
    # (layer_launch.server_blockers) and never enters that branch
    ("srt/models/deepseek_v2.py", "DeepseekV2MoE.forward"): (
        "1f27db2976d68e6e|b62b1c5bb623c085",
        "the post launch's FFN half (the router, the experts, the ranks' sum)",
    ),
    # SGLang #56874: the shared experts on a second stream next to the routed ones,
    # for Mistral Large 4 on SM100 with the shared experts not fused; a served layer
    # has them fused (layer_state.moe_blockers) and never takes that branch.
    # SGLang #61552: the condition of the scale on the experts' output gains
    # "not _is_mlu"; on HIP it has the value it had. SGLang #54309: the condition
    # loses "or the experts' method is KTEPWrapperMethod" (KT's CPU experts, which
    # scale their own sum now); without --kt-weight-path it has the value it had.
    # SGLang #61415: GLM-5's one-launch MoE front and striped shared slots, behind
    # SGLANG_HIP_GLM5_MOE_FRONT and SGLANG_HIP_GLM5_SHARED_EP_FUSION, both off by
    # default; with them off the method runs the statements it ran
    ("srt/models/deepseek_v2.py", "DeepseekV2MoE.forward_normal"): (
        "3de55a9ba791649e|dcc015421930338e|8b0229e30fda227f|81cb28c921cfeba5",
        "the post launch's FFN half (the router, the experts, a hash-routed layer's "
        "scale, then the ranks' sum)",
    ),
    ("srt/models/deepseek_v2.py", "DeepseekV2MoE.gate_and_topk"): (
        "b55e30234e41f588",
        "the post launch's router",
    ),
    ("srt/layers/moe/hash_topk.py", "HashTopK.forward"): (
        "e551d3f23e24954d|1e614ea78363163d",
        "the post launch's router on a layer routed by the token id: what the hash "
        "top-k is handed (tid2eid, the shared expert's slots, the routed scale, the "
        "scoring function), the weights in float32 on HIP, the scale on the output, "
        "the shared expert's slot after the picks",
    ),
    (
        "srt/layers/attention/dsv4/compressor_v2.py",
        "CompressorBackendMixin.forward_unified",
    ): (
        "ca64148e112ecaff|20cd4841f06e81c7",
        "the pre launch's compressors: a compressor's step around the pinned "
        "compress (the kv / score projection, the state pool, the cache, the output "
        "locations), which SGLang reaches as forward_core_compressor and "
        "forward_indexer_compressor",
    ),
    ("srt/layers/attention/dsv4/compressor.py", "Compressor.compute_kv_score"): (
        "9830a0410a990f0d|fc8ca1dc3d1a8a75",
        "the pre launch's compressor projections (it calls the pinned "
        "_compute_wkv_gate)",
    ),
    (
        "srt/models/deepseek_common/amd/deepseek_v4_fused_mhc.py",
        "apply_mhc_post_pre_boundary",
    ): (
        "cc31e4fe51199a81",
        "the pre launch's boundary A and the post launch's closing boundary: the "
        "fused mHC post + pre of layers 1 and up, and what it returns",
    ),
    # SGLang #48094: the Triton boundary is handed the next RMSNorm's weight and eps and
    # folds that norm in on gfx1250 with a bf16 weight, nowhere else. On gfx950 it calls
    # its kernel and returns what it did; AITER's boundary is not touched
    (
        "srt/models/deepseek_common/amd/deepseek_v4_fused_mhc.py",
        "try_mhc_fused_post_pre_boundary",
    ): (
        "69220c2577490e3b|c9312d8f5bfd3ccd",
        "the same two boundaries (AITER's kernel first, else the Triton one)",
    ),
    (
        "srt/models/deepseek_common/amd/deepseek_v4_fused_mhc.py",
        "try_aiter_fused_mhc_post_pre",
    ): (
        "262862a4173d0ca9",
        "the same two boundaries: the call of AITER's mhc_fused_post_pre (the eps "
        "values, the post multiplier, the Sinkhorn repeats, the norm's weight and "
        "eps, the order of the results)",
    ),
    ("srt/models/deepseek_v4.py", "DeepseekV4DecoderLayerBase.hc_pre"): (
        "e161e4ab934935db",
        "the pre launch's boundary A of the model's first layer (hc_pre alone); also "
        "every boundary of the draft's stages (draft_stage)",
    ),
    ("srt/models/deepseek_common/amd/deepseek_v4_hip.py", "input_norm"): (
        "235cea667bc249aa",
        "the pre launch's input norm where the boundary did not fuse it (the model's "
        "first layer)",
    ),
    ("srt/models/deepseek_common/amd/deepseek_v4_hip.py", "_x_quant_e8m0"): (
        "bfa9ba1956aa18c8",
        "the pre launch's input norm: whether its quant goes out with e8m0 scales",
    ),
    # SGLang #60069: without e8m0 it first asks take_q_norm_quant for what an armed
    # attn_block_scope's q front already made, None outside one
    # (SGLANG_HIP_DSV4_ATTN_BLOCK, off by default); then the statements it ran
    ("srt/models/deepseek_v4.py", "_fused_rmsnorm_fp8_quant"): (
        "13491a155c8f9357|d13800a7b23ee453",
        "the pre launch's fused RMS norm + FP8 quant (the first layer's input norm, "
        "every layer's q LoRA norm)",
    ),
    # SGLang #60069: with preshuffled (see _project_wo_a) another BMM, on the shuffled
    # weight; without it the GEMM it called
    (
        "srt/models/deepseek_common/amd/deepseek_v4_wo_a_fp8.py",
        "apply_wo_a_fp8_mxscale_prequant",
    ): (
        "fb22b3db81d65bb6|eb78565fbf89d254",
        "the post launch's wo_a on the decode's MXFP8 codes and scales (the GEMM "
        "that _project_wo_a's first branch calls)",
    ),
    ("srt/layers/mori_gemm_ar.py", "fused_wo_b_available"): (
        "2d867ade0f65d295",
        "the post launch's wo_b and the all-reduce after it: where this is true "
        "SGLang runs both in one kernel of its own (off by default)",
    ),
    (
        "srt/models/deepseek_common/amd/deepseek_v2_hip_moe.py",
        "smallm_router_topk_output",
    ): (
        "ada31ca28b9bdec4",
        "the post launch's router: a one-launch gate + top-k that gives None for "
        "this model's shape; where it applied, the pinned gate_and_topk would not "
        "run (the draft's FFN as well)",
    ),
    ("srt/models/deepseek_common/amd/deepseek_v2_hip_moe.py", "forward_gate"): (
        "1732a25b27f81000|c4888a2be76740ee",
        "the post launch's router: the split-K router, which this model does not "
        "take (the draft's FFN as well)",
    ),
    ("srt/models/deepseek_common/amd/deepseek_v2_hip_moe.py", "router_max_tokens"): (
        "78753b1643cd44ec",
        "the post launch's router: the rows up to which forward_gate's split-K "
        "router applies (the draft's FFN as well)",
    ),
    # SGLang #63118: the CPU AMX branches move to the top, behind _is_cpu, and the CUDA
    # branch's import moves to the module; on HIP the method runs the statements it ran
    ("srt/models/deepseek_v2.py", "MoEGate.forward"): (
        "10552163574a1320|01b759ef48dfcf2a",
        "the post launch's router logits (the draft's FFN as well)",
    ),
    ("srt/models/deepseek_v2.py", "DeepseekV2MoE._finalize_normal_output"): (
        "7ae90642edbc60f0",
        "the post launch's sum of the ranks and the shared add (the draft's FFN as "
        "well)",
    ),
}


@lru_cache(maxsize=None)
def _definitions(file: str) -> dict:
    """The source of every function of ``file``, by its name (``Class.method``)."""
    text = (ROOT / file).read_text()
    found = {}
    for node in ast.parse(text).body:
        owned = node.body if isinstance(node, ast.ClassDef) else [node]
        prefix = f"{node.name}." if isinstance(node, ast.ClassDef) else ""
        for f in owned:
            if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef)):
                found[prefix + f.name] = ast.get_source_segment(text, f)
    return found


def _digest(file: str, name: str) -> str:
    return hashlib.sha256(_definitions(file)[name].encode()).hexdigest()[:16]


@pytest.mark.parametrize(
    ("file", "name"), sorted(PINNED), ids=lambda p: p.rsplit("/", 1)[-1]
)
def test_what_a_launch_stands_in_for_has_not_drifted(file, name):
    assert name in _definitions(file), f"{file} has no {name} any more"
    want, mirror = PINNED[file, name]
    got = _digest(file, name)
    assert got in want.split("|"), (
        f"{name} ({file}) changed ({want} -> {got}). In sgl_amd_mono/deepseek_v4, "
        f"{mirror} stands in for it: read the diff, update the launch or the glue if "
        f"a routed verify step is affected, then put {got} here."
    )


# Names that SGLang binds by assignment on the launches' paths: the digest of a definition
# does not see such a name pointed at another function. (file, class, name) -> (the
# expression it is bound to, where a routed step reaches it). Held: the assignment in the
# class body. Not seen: the name assigned again outside the class body, a subclass that
# overrides it, the text of the method it names (a digest's part, where one is pinned)
BOUND = {
    (
        "srt/layers/attention/dsv4/compressor_v2.py",
        "CompressorBackendMixin",
        "forward_core_compressor",
    ): ("forward_unified", "the pre launch's compressor of the attention"),
    (
        "srt/layers/attention/dsv4/compressor_v2.py",
        "CompressorBackendMixin",
        "forward_indexer_compressor",
    ): ("forward_unified", "the pre launch's compressor of the indexer"),
    (
        "srt/layers/attention/deepseek_v4_backend_hip_radix.py",
        "DeepseekV4HipRadixBackend",
        "forward",
    ): (
        "DeepseekV4AttnBackend.forward",
        "SGLang's sparse attention between a layer's two launches, and the draft's",
    ),
    (
        "srt/layers/attention/deepseek_v4_backend_hip_radix.py",
        "DeepseekV4HipRadixBackend",
        "get_dspark_swa_page_indices",
    ): (
        "DeepseekV4AttnBackend.get_dspark_swa_page_indices",
        "the draft's sparse attention (its pages)",
    ),
    (
        "srt/layers/attention/deepseek_v4_backend_hip_radix.py",
        "DeepseekV4HipRadixBackend",
        "_dspark_swa_ring_out_cache_loc",
    ): (
        "DeepseekV4AttnBackend._dspark_swa_ring_out_cache_loc",
        "the draft's sparse attention (the ring's cache locations)",
    ),
}


@pytest.mark.parametrize(
    ("file", "owner", "name"), sorted(BOUND), ids=lambda p: p.rsplit("/", 1)[-1]
)
def test_a_name_bound_by_assignment_is_bound_as_it_was(file, owner, name):
    want, where = BOUND[file, owner, name]
    classes = [
        node
        for node in ast.parse((ROOT / file).read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == owner
    ]
    assert len(classes) == 1, f"{file} has {len(classes)} classes named {owner}"
    bound = [
        ast.unparse(node.value)
        for node in classes[0].body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)
    ]
    assert bound == [want], (
        f"{owner}.{name} ({file}) is bound to {bound}, not to {want}. It is on the path of "
        f"{where}: read what it names now, then put the new expression here."
    )
