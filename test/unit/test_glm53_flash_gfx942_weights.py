# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash's gfx942 weight binding on CPU (``gfx942/weights.py``), on layers
shaped as SGLang loads the block-FP8 checkpoint on MI300X with ``--tp-size 4
--ep-size 4``: every FP8 tensor E4M3FNUZ, a card's 72 whole routed experts (meta
tensors of the real shapes), the shared expert its own TP slice, the router whole on
every card, and no expert mask yet (SGLang builds it at its first forward). The
launch reads them in place; each layout it cannot read is a sentence."""

from types import SimpleNamespace

import pytest
import torch

from sgl_amd_mono.glm53_flash.gfx942 import weights as W
from sgl_amd_mono.glm53_flash.gfx942.config import (
    DENSE_INTER,
    GLOBAL_INTER,
    HIDDEN,
    N_EXPERTS,
)

FNUZ, OCP, BF16 = torch.float8_e4m3fnuz, torch.float8_e4m3fn, torch.bfloat16
TP = 4
# the routed experts a card holds, and the shared expert's width there
LOCAL, SHARED_INTER = N_EXPERTS // TP, GLOBAL_INTER // TP


def _meta(*shape, dtype=FNUZ, shuffled=None):
    """A tensor of a real shape without its storage."""
    t = torch.empty(*shape, dtype=dtype, device="meta")
    if shuffled is not None:
        t.is_shuffled = shuffled
    return t


class _NoMaskYet:
    """SGLang's dispatcher before its first forward: the expert mask and the local
    expert mapping do not exist when the launches are built."""

    def __getattr__(self, name):
        raise AssertionError(
            f"the binding read dispatcher.{name}, which SGLang builds at its "
            "first forward"
        )


class _Experts:
    """SGLang's ``FusedMoE`` after loading on gfx942: card ``rank``'s ``n`` routed
    experts of ``inter`` intermediate values, block FP8."""

    def __init__(
        self,
        rank=1,
        n=LOCAL,
        inter=GLOBAL_INTER,
        dtype=FNUZ,
        shuffled=True,
        interleaved=False,
        scale=torch.float32,
        first=None,
    ):
        self.w13_weight = _meta(n, 2 * inter, HIDDEN, dtype=dtype, shuffled=shuffled)
        self.w2_weight = _meta(n, HIDDEN, inter, dtype=dtype, shuffled=shuffled)
        self.w13_weight_scale_inv = _meta(n, 2 * inter // 128, 32, dtype=scale)
        self.w2_weight_scale_inv = _meta(n, 32, inter // 128, dtype=scale)
        self._aiter_gate_up_interleaved = interleaved
        self.dispatcher = _NoMaskYet()
        self._first, self._n = rank * n if first is None else first, n

    def _map_global_expert_id_to_local_expert_id(self, expert_id: int) -> int:
        local = expert_id - self._first
        return local if 0 <= local < self._n else -1


def _linear(rows, cols, dtype=FNUZ, shuffled=True):
    """A block-FP8 linear as SGLang's FP8 method leaves it (bf16: no scales)."""
    linear = SimpleNamespace(weight=_meta(rows, cols, dtype=dtype))
    if dtype != BF16:
        linear.aiter_bpreshuffled = shuffled
        linear.weight_scale_inv = torch.ones(rows // 128, cols // 128)
    return linear


def _ffn_mhc():
    return dict(
        hc_ffn_fn=torch.zeros(24, 4 * HIDDEN),
        hc_ffn_scale=torch.zeros(3),
        hc_ffn_base=torch.zeros(24),
        post_attention_layernorm=SimpleNamespace(
            weight=torch.zeros(HIDDEN, dtype=BF16)
        ),
    )


def _moe_layer(fused=0, shared=None, **experts):
    """A MoE layer's FFN side under expert parallel across the TP group."""
    mlp = SimpleNamespace(
        experts=_Experts(**experts),
        # never fused on MI300X: a DeepseekV2MLP sliced by TP
        shared_experts=shared
        or SimpleNamespace(
            gate_up_proj=_linear(2 * SHARED_INTER, HIDDEN),
            down_proj=_linear(HIDDEN, SHARED_INTER),
        ),
        gate=SimpleNamespace(
            weight=torch.zeros(N_EXPERTS, HIDDEN, dtype=BF16),
            e_score_correction_bias=torch.zeros(N_EXPERTS),
        ),
        num_fused_shared_experts=fused,
    )
    return SimpleNamespace(mlp=mlp, **_ffn_mhc())


def test_a_card_binds_its_whole_experts_and_its_slice_of_the_shared_one():
    layer, copies = _moe_layer(rank=1), {}
    mlp = layer.mlp
    w = W.layer_weights(layer, 5, TP, 1, copies)
    # the routed experts in place: 72 whole experts, FNUZ, their scales f32
    assert w.w_ug is mlp.experts.w13_weight and w.w_dn is mlp.experts.w2_weight
    assert w.w_ug.dtype == FNUZ and w.w_dn.dtype == FNUZ
    assert tuple(w.w_ug.shape) == (72, 4096, 4096)
    assert tuple(w.w_dn.shape) == (72, 4096, 2048)
    assert tuple(w.s_ug.shape) == (72, 32, 32) and w.s_ug.dtype == torch.float32
    assert tuple(w.s_dn.shape) == (72, 32, 16) and w.s_dn.dtype == torch.float32
    # the shared expert's TP slice in place, apart from them
    shared = mlp.shared_experts
    assert w.w_sh_ug is shared.gate_up_proj.weight
    assert w.w_sh_dn is shared.down_proj.weight
    assert tuple(w.w_sh_ug.shape) == (1024, 4096) and w.w_sh_ug.dtype == FNUZ
    assert tuple(w.w_sh_dn.shape) == (4096, 512)
    assert tuple(w.s_sh_ug.shape) == (8, 32) and tuple(w.s_sh_dn.shape) == (32, 4)
    # the shape the launch is built for, and the card's first global id
    assert (w.experts, w.first_expert, w.inter, w.shared_inter) == (72, 72, 2048, 512)
    assert w.fp8
    # every card holds the whole router: packed once, the only copy
    assert set(copies) == {("router packed", 5)}
    assert w.w_r.numel() == N_EXPERTS * HIDDEN and tuple(w.bias.shape) == (288,)


@pytest.mark.parametrize("rank", range(TP))
def test_each_card_holds_the_global_ids_from_its_rank(rank):
    w = W.layer_weights(_moe_layer(rank=rank), 3, TP, rank, {})
    assert (w.first_expert, w.experts) == (rank * 72, 72)
    # SGLang's id map of another card's experts: not the ids the launch would take
    for other in set(range(TP)) - {rank}:
        why = W.experts_reason(_moe_layer(rank=other), TP, rank)
        assert f"global ids {rank * 72} to {rank * 72 + 71}" in why, why


@pytest.mark.parametrize(
    "layer, want",
    [
        (dict(), None),
        # not converted: not what SGLang holds on gfx942
        (dict(dtype=OCP), "as E4M3FNUZ, as SGLang converts them on gfx942"),
        # the Quark checkpoint's MXFP4 experts
        (dict(dtype=torch.uint8), "gfx942 has no FP4 MFMA"),
        (dict(shuffled=False), "shuffled layout"),
        (dict(interleaved=True), "GU-interleaved"),
        (dict(scale=BF16), "f32 128 x 128"),
        (dict(fused=1), "apart from the routed ones"),
        # --ep-size 1: every expert on every card, sliced by TP
        (dict(n=N_EXPERTS, inter=SHARED_INTER), "72 whole routed experts"),
        # --ep-size 2 at TP4: 144 experts a card, each half its width
        (dict(n=144, inter=1024), "72 whole routed experts"),
        # a card that holds 72 experts, but not the ones from its rank
        (dict(first=0), "global ids 72 to 143"),
        (dict(first=73), "global ids 72 to 143"),
    ],
    ids=[
        "as loaded",
        "E4M3FN",
        "MXFP4",
        "row-major",
        "interleaved",
        "bf16 scales",
        "fused shared",
        "EP 1",
        "EP 2",
        "rank 0's",
        "shifted",
    ],
)
def test_each_expert_layout_the_launch_cannot_read_is_a_sentence(layer, want):
    layer = _moe_layer(**layer)
    reason = W.experts_reason(layer, TP, 1)
    if want is None:
        assert reason is None
        return
    assert want in reason, reason
    # the build refuses with the same sentence
    with pytest.raises(ValueError, match="needs|no FP4"):
        W.layer_weights(layer, 4, TP, 1, {})


def test_a_moe_layer_without_sglang_s_id_map_is_refused():
    layer = _moe_layer()
    layer.mlp.experts._map_global_expert_id_to_local_expert_id = None
    why = W.experts_reason(layer, TP, 1)
    assert "cannot tell which routed experts this card holds" in why, why


def test_the_shared_expert_must_be_this_card_s_block_fp8_slice():
    # the whole expert (SGLANG_SHARED_EXPERT_TP1), and a bf16 one
    whole = SimpleNamespace(
        gate_up_proj=_linear(2 * GLOBAL_INTER, HIDDEN),
        down_proj=_linear(HIDDEN, GLOBAL_INTER),
    )
    with pytest.raises(ValueError, match="shared_experts.gate_up_proj"):
        W.layer_weights(_moe_layer(shared=whole), 4, TP, 1, {})
    bf16 = SimpleNamespace(
        gate_up_proj=_linear(2 * SHARED_INTER, HIDDEN, dtype=BF16),
        down_proj=_linear(HIDDEN, SHARED_INTER, dtype=BF16),
    )
    with pytest.raises(ValueError, match="as block FP8, got bf16"):
        W.layer_weights(_moe_layer(shared=bf16), 4, TP, 1, {})


def _dense_layer(dtype=FNUZ, shuffled=True, limit=10.0):
    inter = DENSE_INTER // TP
    mlp = SimpleNamespace(
        swiglu_limit=limit,
        gate_up_proj=_linear(2 * inter, HIDDEN, dtype=dtype, shuffled=shuffled),
        down_proj=_linear(HIDDEN, inter, dtype=dtype, shuffled=shuffled),
    )
    return SimpleNamespace(mlp=mlp, **_ffn_mhc())


def test_the_dense_mlp_is_read_in_place_as_fnuz():
    layer, copies = _dense_layer(), {}
    w = W.dense_weights(layer, 0, TP, copies)
    assert w.w_ug is layer.mlp.gate_up_proj.weight and w.shuffled and not copies
    assert tuple(w.w_ug.shape) == (6144, 4096) and tuple(w.w_dn.shape) == (4096, 3072)
    assert tuple(w.s_ug.shape) == (48, 32) and tuple(w.s_dn.shape) == (32, 24)
    # an E4M3FN dense MLP is not what SGLang holds on gfx942
    with pytest.raises(ValueError, match="FP8 E4M3FNUZ"):
        W.dense_weights(_dense_layer(dtype=OCP), 0, TP, copies)
    with pytest.raises(ValueError, match="block FP8, got bf16"):
        W.dense_weights(_dense_layer(dtype=BF16), 0, TP, copies)
