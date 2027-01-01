# SPDX-License-Identifier: Apache-2.0
"""SGLang's own ops for MiniMax-M3.1-Flash on gfx942 (MI300X) at TP4, one rank's
shapes: the references of ``check_gfx942.py``. Every function here calls the op the
model calls for a target-verify step (or the draft block), with the arguments the
model passes; nothing is re-derived in torch. Line numbers are of SGLang 7ee124b527
(the image ``rocm/sgl-dev:v1.0.1-rocm10-mi30x-20261219``), ``python/sglang/``.

The FP8 linears are built by SGLang's own loader path from raw MXFP8 parameters
(``Fp8LinearMethod.create_weights`` then ``process_weights_after_loading``), so a
layer holds what a server holds on gfx942: FNUZ bytes, (16, 16) preshuffled, 128 x 128
block scales. Raw parameters are random bytes or a rank's slice of the checkpoint.
"""

import inspect
import os

os.environ.setdefault("SGLANG_USE_AITER", "1")

from types import SimpleNamespace  # noqa: E402

import torch  # noqa: E402

TP = 4
HIDDEN = 6144
HEAD_DIM = 128
Q_HEADS = 64 // TP
KV_HEADS = 1
IDX_HEADS = 1
Q_SIZE = Q_HEADS * HEAD_DIM
# one rank's fused projection row: q | k | v | index_q | index_k
FUSED_MAIN = Q_SIZE + 2 * KV_HEADS * HEAD_DIM
FUSED_ALL = FUSED_MAIN + (IDX_HEADS + 1) * HEAD_DIM
ROTARY_DIM = 64
ROPE_BASE = 10_000_000
EPS = 1e-6
BLOCK = 128  # sparse_block_size
TOPK_BLOCKS = 16
INIT_BLOCKS = 0
LOCAL_BLOCKS = 1
VERIFY_ROWS = 8  # rows a request in a target-verify step
DRAFT_ROWS = 7  # rows a request in the draft block
WIDTHS = (8, 16, 24, 32)
DRAFT_WIDTHS = (7, 14, 21, 28)
ACT_GROUP = 128  # the activation quant's 1 x 128 groups

# name -> (output partitions, K, fused q/k/v + index projection)
FP8_LINEARS = {
    "qkv_idx": (([Q_SIZE, HEAD_DIM, HEAD_DIM], [HEAD_DIM, HEAD_DIM]), HIDDEN, True),
    "o_proj": ([HIDDEN], Q_SIZE, False),
    "shared_gate_up": ([3072 // TP] * 2, HIDDEN, False),
    "shared_down": ([HIDDEN], 3072 // TP, False),
    "dense_gate_up": ([12288 // TP] * 2, HIDDEN, False),
    "dense_down": ([HIDDEN], 12288 // TP, False),
    "draft_qkv": ([Q_SIZE, HEAD_DIM, HEAD_DIM], HIDDEN, False),
}


def env_facts() -> dict:
    """What a recorded digest depends on besides the code under test."""
    import importlib.metadata as md

    def version(name):
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            return "absent"

    dev = torch.cuda.get_device_properties(0)
    return {
        "arch": dev.gcnArchName.split(":")[0],
        "torch": torch.__version__,
        "sglang": version("sglang"),
        "aiter": version("amd-aiter"),
        "flydsl": version("flydsl"),
        "triton": version("triton"),
    }


# --------------------------------------------------------------------------- FP8


def _fp8_method():
    """The method a Quark MXFP8 linear gets on ROCm (quark.py ``_get_block_fp8_config``)."""
    from sglang.srt.layers.quantization import fp8 as F8

    cfg = F8.Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[1, 32],
        use_mxfp8=True,
    )
    return F8.Fp8LinearMethod(cfg)


def random_mxfp8(n: int, k: int, gen: torch.Generator):
    """Raw MXFP8 parameters as a checkpoint holds them: e4m3 bytes [n, k] (no NaN
    code) and e8m0 scales [n, k / 32] between 2^-12 and 2^-2."""
    dev = gen.device
    w = torch.randint(0, 256, (n, k), dtype=torch.uint8, device=dev, generator=gen)
    w[(w & 0x7F) == 0x7F] = 0
    s = torch.randint(
        115, 126, (n, k // 32), dtype=torch.uint8, device=dev, generator=gen
    )
    return w, s


def _raw_layer(method, parts, k, w_u8, s_u8):
    """A layer holding raw MXFP8 parameters, as after the checkpoint loader and before
    any post-processing."""
    layer = torch.nn.Module()
    layer.tp_group = None
    method.create_weights(
        layer,
        input_size_per_partition=k,
        output_partition_sizes=parts,
        input_size=k,
        output_size=sum(parts),
        params_dtype=torch.bfloat16,
        weight_loader=None,
    )
    layer.to(w_u8.device)
    with torch.no_grad():
        layer.weight.data.view(torch.uint8).copy_(w_u8)
        layer.weight_scale_inv.data.copy_(s_u8)
    return layer


def swap_k_blocks(w_u8, s_u8, a: int, b: int):
    """Raw MXFP8 parameters with the K blocks ``a`` and ``b`` (128 columns each, with
    their scale groups) exchanged: the same products of a row, summed in another order
    of the blocks, once the activation's blocks are exchanged the same way."""
    w, s = w_u8.clone(), s_u8.clone()
    ca, cb = slice(a * 128, a * 128 + 128), slice(b * 128, b * 128 + 128)
    w[:, ca], w[:, cb] = w_u8[:, cb], w_u8[:, ca]
    ga, gb = slice(a * 4, a * 4 + 4), slice(b * 4, b * 4 + 4)
    s[:, ga], s[:, gb] = s_u8[:, gb], s_u8[:, ga]
    return w, s


def build_fp8_linear(name: str, raw) -> SimpleNamespace:
    """One of ``FP8_LINEARS`` as the model holds it on gfx942, from its raw MXFP8
    parameters ``raw``: (bytes, scales), or for the fused projection the pair of
    (bytes, scales) of qkv_proj and index_qkv_proj."""
    parts, k, fused = FP8_LINEARS[name]
    if fused:
        # minimax_m3.py:1424-1456 maybe_build_fused_qkv_index
        from sglang.srt.models import minimax_m3 as MM

        qm, im = _fp8_method(), _fp8_method()
        qp = _raw_layer(qm, parts[0], k, *raw[0])
        ip = _raw_layer(im, parts[1], k, *raw[1])
        weight = torch.cat([qp.weight.data, ip.weight.data], dim=0).contiguous()
        scale = torch.cat(
            [qp.weight_scale_inv.data, ip.weight_scale_inv.data], dim=0
        ).contiguous()
        layer = MM._FusedQKVIndexProj(
            qm, weight, scale, k, [sum(parts[0]), sum(parts[1])], torch.bfloat16
        )
        method, n = qm, sum(parts[0]) + sum(parts[1])
        apply = layer.forward
    else:
        method = _fp8_method()
        layer = _raw_layer(method, parts, k, *raw)
        method.process_weights_after_loading(layer)
        n = sum(parts)

        def apply(x, layer=layer, method=method):
            return method.apply(layer, x)

    return SimpleNamespace(
        name=name,
        n=n,
        k=k,
        layer=layer,
        method=method,
        apply=apply,
        weight=layer.weight.data,
        scale=layer.weight_scale_inv.data,
    )


def _copy_k_block(raw, src: int, dst: int):
    """Raw MXFP8 parameters with K block ``dst`` made a copy of block ``src``."""
    w, s = raw[0].clone(), raw[1].clone()
    w[:, dst * 128 : dst * 128 + 128] = raw[0][:, src * 128 : src * 128 + 128]
    s[:, dst * 4 : dst * 4 + 4] = raw[1][:, src * 4 : src * 4 + 4]
    return w, s


def random_fp8_linear(name: str, seed: int, device, twins=None) -> SimpleNamespace:
    """A linear on random raw parameters. ``twins`` (a, b): K block b holds block a's
    bytes and scales, so that opposite activations on the two cancel exactly."""
    parts, k, fused = FP8_LINEARS[name]
    gen = torch.Generator(device=device).manual_seed(seed)
    if fused:
        raw = (random_mxfp8(sum(parts[0]), k, gen), random_mxfp8(sum(parts[1]), k, gen))
        if twins is not None:
            raw = tuple(_copy_k_block(r, *twins) for r in raw)
    else:
        raw = random_mxfp8(sum(parts), k, gen)
        if twins is not None:
            raw = _copy_k_block(raw, *twins)
    lin = build_fp8_linear(name, raw)
    lin.raw, lin.twins = raw, twins
    return lin


def swapped_fp8_linear(lin, a: int, b: int) -> SimpleNamespace:
    """``lin`` rebuilt with its K blocks ``a`` and ``b`` exchanged (see ``swap_k_blocks``)."""
    fused = FP8_LINEARS[lin.name][2]
    raw = (
        tuple(swap_k_blocks(*r, a, b) for r in lin.raw)
        if fused
        else swap_k_blocks(*lin.raw, a, b)
    )
    return build_fp8_linear(lin.name, raw)


def swap_columns(x: torch.Tensor, a: int, b: int) -> torch.Tensor:
    """Activations with the 128-column blocks ``a`` and ``b`` exchanged."""
    out = x.clone()
    ca, cb = slice(a * 128, a * 128 + 128), slice(b * 128, b * 128 + 128)
    out[:, ca], out[:, cb] = x[:, cb], x[:, ca]
    return out.contiguous()


# ------------------------------------------------------------- the checkpoint

# the checkpoint's directory, under the name the MI300X serving recipe reads (under
# test/e2e/): the weights are read from its files
MODEL = os.environ.get(
    "MINIMAX_M31_FLASH_QUARK_MODEL_PATH", "amd/MiniMax-M3.1-Flash-Quark-MXFP4"
)
_INDEX, _HANDLES = {}, {}


def _checkpoint(name: str, draft: bool):
    """A tensor of the checkpoint (the draft model's lives under ``dspark/``) as a
    lazily read slice: index it to read only a rank's part."""
    import json

    from safetensors import safe_open

    root = os.path.join(MODEL, "dspark") if draft else MODEL
    if root not in _INDEX:
        index = os.path.join(root, "model.safetensors.index.json")
        if not os.path.isfile(index):
            raise FileNotFoundError(
                f"{index}: the checkpoint's weights are read from its directory "
                "(MINIMAX_M31_FLASH_QUARK_MODEL_PATH)"
            )
        with open(index) as f:
            _INDEX[root] = json.load(f)["weight_map"]
    path = os.path.join(root, _INDEX[root][name])
    if path not in _HANDLES:
        _HANDLES[path] = safe_open(path, framework="pt")
    return _HANDLES[path].get_slice(name)


def parse_layer(layer):
    """``7`` or ``"7"``: target layer 7; ``"d2"``: draft layer 2. Returns (prefix of
    the layer's tensor names, is a draft layer, the layer's index)."""
    text = str(layer)
    if text.startswith("d"):
        return (
            f"language_model.model.dspark.layers.{int(text[1:])}.decoder_layer.",
            True,
            int(text[1:]),
        )
    return f"language_model.model.layers.{int(text)}.", False, int(text)


def _raw_rows(prefix, draft, names, rank, rows_of, device):
    """Raw MXFP8 parameters of column-parallel projections stacked along N: rank
    ``rank``'s rows of each of ``names`` (``rows_of(name, total rows)`` gives them)."""
    scale = "weight_scale_inv" if draft else "weight_scale"
    ws, ss = [], []
    for name in names:
        w, s = (
            _checkpoint(f"{prefix}{name}.weight", draft),
            _checkpoint(f"{prefix}{name}.{scale}", draft),
        )
        rows = rows_of(name, w.get_shape()[0], rank)
        ws.append(w[rows].view(torch.uint8))
        ss.append(s[rows])
    return torch.cat(ws).to(device), torch.cat(ss).to(device)


def _raw_cols(prefix, draft, name, rank, device):
    """Raw MXFP8 parameters of a row-parallel projection: rank ``rank``'s K columns."""
    scale = "weight_scale_inv" if draft else "weight_scale"
    w, s = (
        _checkpoint(f"{prefix}{name}.weight", draft),
        _checkpoint(f"{prefix}{name}.{scale}", draft),
    )
    k = w.get_shape()[1] // TP
    return w[:, rank * k : (rank + 1) * k].view(torch.uint8).to(device), s[
        :, rank * k // 32 : (rank + 1) * k // 32
    ].to(device)


def _tp_rows(name, total, rank):
    """A rank's rows of a projection sharded over TP (heads, or an MLP's width); the
    one index K head is replicated on every rank (QKVParallelLinear with fewer KV
    heads than ranks)."""
    if name.endswith("index_k_proj"):
        return slice(0, total)
    return slice(rank * total // TP, (rank + 1) * total // TP)


def real_fp8_linear(name: str, layer, rank: int, device) -> SimpleNamespace:
    """One of ``FP8_LINEARS`` on rank ``rank``'s slice of the checkpoint's layer
    ``layer`` (``parse_layer``), sharded as SGLang's loaders shard it at TP4."""
    prefix, draft, index = parse_layer(layer)
    moe = (not draft) and index >= 3
    if name == "qkv_idx":
        assert not draft, "the draft model has no index projection"
        raw = (
            _raw_rows(
                prefix,
                draft,
                ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
                rank,
                _tp_rows,
                device,
            ),
            _raw_rows(
                prefix,
                draft,
                ["self_attn.index_q_proj", "self_attn.index_k_proj"],
                rank,
                _tp_rows,
                device,
            ),
        )
    elif name == "draft_qkv":
        assert draft, "draft_qkv is a draft layer's projection: --layer d<i>"
        raw = _raw_rows(
            prefix,
            draft,
            ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
            rank,
            _tp_rows,
            device,
        )
    elif name == "o_proj":
        raw = _raw_cols(prefix, draft, "self_attn.o_proj", rank, device)
    elif name in ("shared_gate_up", "shared_down"):
        assert moe, "the shared expert is a MoE layer's (target layers 3-59)"
        mlp = "block_sparse_moe.shared_experts."
        raw = (
            _raw_rows(
                prefix,
                draft,
                [mlp + "gate_proj", mlp + "up_proj"],
                rank,
                _tp_rows,
                device,
            )
            if name == "shared_gate_up"
            else _raw_cols(prefix, draft, mlp + "down_proj", rank, device)
        )
    elif name in ("dense_gate_up", "dense_down"):
        assert not moe, (
            "the dense MLP is a dense layer's (target layers 0-2, the draft's)"
        )
        raw = (
            _raw_rows(
                prefix, draft, ["mlp.gate_proj", "mlp.up_proj"], rank, _tp_rows, device
            )
            if name == "dense_gate_up"
            else _raw_cols(prefix, draft, "mlp.down_proj", rank, device)
        )
    else:
        raise KeyError(name)
    lin = build_fp8_linear(name, raw)
    lin.raw, lin.twins = raw, None
    return lin


def real_norm_weight(which: str, layer, device) -> torch.Tensor:
    """``input_layernorm`` or ``post_attention_layernorm`` of a layer, bf16 [HIDDEN]."""
    prefix, draft, _ = parse_layer(layer)
    return _checkpoint(f"{prefix}{which}.weight", draft)[:].to(device)


def real_model_weight(name: str, device, rows=None) -> torch.Tensor:
    """A tensor of the target model that belongs to no layer (``norm.weight``; with
    ``rows`` = (first, end) those rows of ``embed_tokens.weight``), as the checkpoint
    holds it."""
    t = _checkpoint(f"language_model.model.{name}", False)
    return (t[:] if rows is None else t[rows[0] : rows[1]]).to(device)


def real_draft_weight(name: str, device) -> torch.Tensor:
    """A tensor of the draft model that belongs to no layer (``hidden_norm.weight``)."""
    return _checkpoint(f"language_model.model.dspark.{name}", True)[:].to(device)


def real_qk_norms(layer, device) -> SimpleNamespace:
    """The four [128] norm weights of a target layer's attention."""
    prefix, draft, _ = parse_layer(layer)
    assert not draft

    def get(name):
        return _checkpoint(f"{prefix}self_attn.{name}.weight", draft)[:].to(device)

    return SimpleNamespace(
        q=get("q_norm"),
        k=get("k_norm"),
        idx_q=get("index_q_norm"),
        idx_k=get("index_k_norm"),
    )


def fp8_linear(lin, x: torch.Tensor) -> torch.Tensor:
    """bf16 [rows, K] -> bf16 [rows, N]: the linear as the model calls it
    (``Fp8LinearMethod.apply``; on gfx942 AITER's 1 x 128 activation quant, then the
    CK preshuffled block-scale GEMM, fp8_utils.py:2233-2374)."""
    return lin.apply(x)


def act_quant(x: torch.Tensor):
    """The activation quant alone, as ``aiter_w8a8_block_fp8_linear`` runs it:
    (FP8 bytes [rows, K], f32 scales [rows, K / 128])."""
    import aiter
    from sglang.srt.layers.quantization import fp8_utils

    return fp8_utils.aiter_per1x128_quant(x, quant_dtype=aiter.dtypes.fp8)


def fp8_gemm(lin, q: torch.Tensor, x_scale: torch.Tensor) -> torch.Tensor:
    """The GEMM alone on quantized rows (``act_quant``'s pair), through the model's
    own entry for an input a producer quantized."""
    from sglang.srt.layers.quantization import fp8_utils

    return fp8_utils.aiter_w8a8_block_fp8_linear(
        input=q,
        weight=lin.weight,
        block_size=[128, 128],
        weight_scale=lin.scale,
        input_scale=x_scale,
        bpreshuffled=True,
    )


def fp8_dequant(lin) -> torch.Tensor:
    """The linear's weight values, f64 [N, K], row-major."""
    from sglang.srt.layers.quantization import fp8_utils

    w = fp8_utils.unshuffle_aiter_fp8_weight(lin.weight).double()
    s = lin.scale.double()
    s = s.repeat_interleave(128, 0)[: lin.n].repeat_interleave(128, 1)
    return w * s


def fp8_exact(lin, q: torch.Tensor, x_scale: torch.Tensor):
    """(exact, magnitude), f64 [rows, N]: the product of the quantized rows with the
    weight values, and the sum of the products' magnitudes (what an f32 rounding of a
    partial sum is at most 2^-24 of)."""
    w = fp8_dequant(lin)
    a = q.double() * x_scale.double().repeat_interleave(ACT_GROUP, 1)
    return a @ w.T, a.abs() @ w.abs().T


# --------------------------------------------------------------------------- norm


def gemma_norm(weight: torch.Tensor):
    """SGLang's GemmaRMSNorm holding ``weight`` (bf16 [HIDDEN], as the model holds it)."""
    from sglang.srt.layers.layernorm import GemmaRMSNorm

    m = GemmaRMSNorm(weight.shape[0], eps=EPS).to(
        device=weight.device, dtype=weight.dtype
    )
    with torch.no_grad():
        m.weight.data.copy_(weight)
    return m


def add_norm(norm, x: torch.Tensor, residual: torch.Tensor):
    """(normed, new residual): the residual add and norm before a half layer
    (layer_boundary ``update_and_read``; minimax_m3_rmsnorm.py:55-98 on ROCm)."""
    return norm(x, residual)


def norm_only(norm, x: torch.Tensor) -> torch.Tensor:
    """The norm without the add (layer 0's input norm; minimax_m3_rmsnorm.py:27-52)."""
    return norm(x)


# --------------------------------------------------------------------------- front


MAX_POSITIONS = 1_048_576  # the checkpoint's max_position_embeddings: the length of the server's table


def rope_table(max_position: int, device):
    """(SGLang's RotaryEmbedding, its bf16 cos/sin table as AITER's producer reads it:
    minimax_m3.py:1129-1135, :1546-1562).

    Built as the server builds it: with the card as the default device, at the model's
    length. The server constructs its model under the cuda default device, so the
    table's cos and sin are computed on the card, and those are other f32 than the
    CPU's in places: a table built on the CPU differs from the server's in 15,570 bf16
    entries of the first 32768 positions, which shows in q, k and the index q, k from
    positions of a few ten thousands on (seen in a server's captured steps)."""
    from sglang.srt.layers.rotary_embedding import get_rope

    with torch.device(device):
        rope = get_rope(
            HEAD_DIM,
            rotary_dim=ROTARY_DIM,
            max_position=max(int(max_position), MAX_POSITIONS),
            base=ROPE_BASE,
            rope_scaling=None,
        )
    assert rope.cos_sin_cache.device.type == "cuda", (
        f"the RoPE table was built on {rope.cos_sin_cache.device}: an instance made on the CPU earlier in this process"
    )
    table = rope.cos_sin_cache.to(device=device, dtype=torch.bfloat16).contiguous()
    return rope, table


def front(
    fused_out,
    positions,
    out_cache_loc,
    norms,
    rope_bf16,
    k_cache,
    v_cache,
    idx_k_cache,
    page_size: int,
):
    """The q / k and index q / k norms, RoPE and the cache write of a sparse layer
    (minimax_m3.py:1564-1696, ``aiter.fused_qknorm_idxrqknorm``): returns (q
    [rows, Q_SIZE], index q [rows, 128]) and writes the rows' K, V and index K into
    the caches at ``out_cache_loc``. ``norms``: the four [128] norm weights."""
    import aiter

    rows = fused_out.shape[0]
    num_blocks = k_cache.shape[0] // page_size
    k_pages = k_cache.view(num_blocks, page_size, KV_HEADS, HEAD_DIM)
    v_pages = v_cache.view(num_blocks, page_size, KV_HEADS, HEAD_DIM)
    q_out = torch.empty((rows, Q_SIZE), dtype=fused_out.dtype, device=fused_out.device)
    idx_q_out = torch.empty(
        (rows, IDX_HEADS * HEAD_DIM), dtype=fused_out.dtype, device=fused_out.device
    )
    aiter.fused_qknorm_idxrqknorm(
        fused_out.contiguous(),
        norms.q,
        norms.k,
        rope_bf16,
        positions,
        Q_HEADS,
        KV_HEADS,
        ROTARY_DIM,
        EPS,
        norms.idx_q,
        norms.idx_k,
        IDX_HEADS,
        out_cache_loc,
        k_pages,
        v_pages,
        idx_k_cache,
        page_size,
        q_out,
        idx_q_out,
        out_cache_loc,
        kv_cache_dtype="auto",
        index_cache_dtype="auto",
        asm_layout=False,
    )
    return q_out, idx_q_out


# ------------------------------------------------------------- select and attention


def grouped_verify_indexer() -> bool:
    """Whether the installed SGLang scores a verify step's rows with the grouped
    indexer (``verify_topk_idx``) on this device, by its own gate
    (minimax_sparse/rocm_backend.py ``init_sparse_backend``); otherwise each row is
    scored as a decode row (``flash_decode_with_topk_idx``)."""
    from sglang.srt.layers.attention.minimax_sparse.rocm_backend import (
        init_sparse_backend,
    )

    backend = SimpleNamespace(kv_pool=None, score_type="max")
    init_sparse_backend(backend, SimpleNamespace(speculative_algorithm="DSPARK"))
    return bool(backend._use_grouped_verify_indexer)


def select(
    idx_q,
    idx_k_cache,
    req_to_token,
    row_seq_lens,
    row_req,
    max_seqlen: int,
    page_size: int,
    grouped=None,
):
    """The 16 blocks each row attends to, int32 [1, rows, 16] (block ids ascending,
    -1 past a row's blocks): the indexer ``minimax_sparse_decode`` runs for a verify
    step (minimax_sparse.py:412-466 with bf16_backend.py:580-622's arguments).
    ``grouped``: None takes the installed SGLang's path, True / False forces one."""
    rows = idx_q.shape[0]
    q = idx_q.reshape(rows, IDX_HEADS, HEAD_DIM)
    if grouped is None:
        grouped = grouped_verify_indexer()
    if grouped:
        from sglang.kernels.ops.attention.minimax_sparse.decode.verify_topk_idx import (
            verify_topk_idx,
        )

        return verify_topk_idx(
            q=q,
            k_cache=idx_k_cache,
            req_to_token=req_to_token,
            seq_lens=row_seq_lens,
            max_seqlen=max_seqlen,
            slot_ids=row_req,
            num_draft=VERIFY_ROWS,
            block_size=BLOCK,
            topk=TOPK_BLOCKS,
            init_blocks=INIT_BLOCKS,
            local_blocks=LOCAL_BLOCKS,
            sm_scale=None,
            q_scale=None,
            k_scale=None,
            topk_idx_out=None,
            page_size=page_size,
        )
    from sglang.kernels.ops.attention.minimax_sparse.decode.flash_with_topk_idx import (
        flash_decode_with_topk_idx,
    )

    _, topk_idx, _ = flash_decode_with_topk_idx(
        q=q,
        sink=None,
        k_cache=idx_k_cache,
        v_cache=None,
        req_to_token=req_to_token,
        seq_lens=row_seq_lens,
        max_seqlen=max_seqlen,
        slot_ids=row_req,
        block_size=BLOCK,
        topk=TOPK_BLOCKS,
        init_blocks=INIT_BLOCKS,
        local_blocks=LOCAL_BLOCKS,
        sm_scale=None,
        score_type="max",
        disable_index_value=True,
        use_dense_main_attn=False,
        page_size=page_size,
        q_scale=None,
        k_scale=None,
        v_scale=None,
    )
    return topk_idx


def sparse_attn(
    q, k_cache, v_cache, req_to_token, row_seq_lens, row_req, topk_idx, page_size: int
):
    """The attention over the selected blocks and the merge of its parts, bf16
    [rows, Q_SIZE] (minimax_sparse.py:539-556, topk_sparse.py:399-579)."""
    from sglang.kernels.ops.attention.minimax_sparse.decode.topk_sparse import (
        flash_decode_with_gqa_share_sparse,
    )

    rows = q.shape[0]
    o = flash_decode_with_gqa_share_sparse(
        q=q.reshape(rows, Q_HEADS, HEAD_DIM),
        sink=None,
        k_cache=k_cache,
        v_cache=v_cache,
        req_to_token=req_to_token,
        seq_lens=row_seq_lens,
        slot_ids=row_req,
        block_size=BLOCK,
        topk_idx=topk_idx,
        sm_scale=None,
        page_size=page_size,
        q_scale=None,
        k_scale=None,
        v_scale=None,
        hisparse_slots=None,
        out_quant="",
    )
    return o.reshape(rows, -1).contiguous()


def sparse_decode(
    q,
    idx_q,
    k_cache,
    v_cache,
    idx_k_cache,
    req_to_token,
    row_seq_lens,
    row_req,
    max_seqlen: int,
    page_size: int,
):
    """Select and attention through SGLang's own dispatch, exactly as the backend
    calls it for a verify step (bf16_backend.py:580-622): bf16 [rows, Q_SIZE]."""
    from sglang.srt.layers.attention.minimax_sparse_ops.minimax_sparse import (
        minimax_sparse_decode,
    )

    rows = q.shape[0]
    idx_o, o = minimax_sparse_decode(
        q.reshape(rows, Q_HEADS, HEAD_DIM),
        None,
        k_cache,
        v_cache,
        idx_q.reshape(rows, IDX_HEADS, HEAD_DIM),
        None,
        idx_k_cache,
        None,
        req_to_token,
        row_req,
        row_seq_lens,
        max_seqlen,
        1,
        BLOCK,
        TOPK_BLOCKS,
        INIT_BLOCKS,
        LOCAL_BLOCKS,
        score_type="max",
        disable_index_value=True,
        dense_main_attn_fn=None,
        page_size=page_size,
        use_msa=False,
        msa_kv_indices=None,
        msa_plan=None,
        q_scale=None,
        k_scale=None,
        v_scale=None,
        idx_q_scale=None,
        idx_k_scale=None,
        idx_v_scale=None,
        cached_topk_idx=None,
        topk_out=None,
        hisparse_swap_in_fn=None,
        indexer_cp=None,
        packed_queries=VERIFY_ROWS,
        verify_num_draft=VERIFY_ROWS if grouped_verify_indexer() else None,
        out_quant="",
    )
    assert idx_o is None
    return o.reshape(rows, -1).contiguous()


# ------------------------------------------------------------- the draft's window


WINDOW = 4095  # committed keys a draft row sees at most: the draft's sliding_window - 1


def store_block_kv(k_new, v_new, k_cache, v_cache, out_cache_loc) -> None:
    """The draft block's K / V rows (bf16 [rows, 128]) into the pool rows
    ``out_cache_loc``, as the attention backend stores them before it attends
    (``set_kv_buffer``; memory_pool.py ``_set_kv_buffer_impl``). A padding row's go
    to the padding slot."""
    from sglang.srt.mem_cache.memory_pool import _set_kv_buffer_impl

    _set_kv_buffer_impl(
        k_new.reshape(-1, KV_HEADS, HEAD_DIM),
        v_new.reshape(-1, KV_HEADS, HEAD_DIM),
        k_cache,
        v_cache,
        out_cache_loc,
        row_dim=KV_HEADS * HEAD_DIM,
        store_dtype=torch.bfloat16,
        device_module=torch.cuda,
        size_limit=k_cache.shape[0],
        alt_stream=None,
        v_row_dim=KV_HEADS * HEAD_DIM,
    )


def window_attn(
    q, k_new, v_new, k_cache, v_cache, req_to_token, seq_lens, req_pool_indices
):
    """The DSpark draft block's attention on one rank, bf16 [rows, Q_SIZE]: 7 rows a
    request, non-causal inside the block, over the last min(prefix, 4095) committed
    keys of the draft's KV pool and the block's own K / V rows (``k_new``, ``v_new``:
    bf16 [rows, 128]). What gfx942 runs for it: ``extend_attention_fwd`` as
    ``TritonAttnBackend.forward_extend`` calls it (triton_backend.py:2106-2275), on
    the window rail the backend's own gather kernel builds."""
    from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
    from sglang.kernels.ops.attention.kv_indices import (
        create_flashinfer_kv_indices_triton,
    )

    rows, dev = q.shape[0], q.device
    bs = seq_lens.shape[0]
    assert rows == bs * DRAFT_ROWS
    qo_indptr = torch.arange(
        0, (bs + 1) * DRAFT_ROWS, DRAFT_ROWS, dtype=torch.int32, device=dev
    )
    mask_indptr = torch.zeros(bs + 1, dtype=torch.int64, device=dev)
    mask_indptr[1:] = torch.cumsum(DRAFT_ROWS * (seq_lens + DRAFT_ROWS), dim=0)
    win_lens = seq_lens.clamp(max=WINDOW)
    win_start = seq_lens - win_lens
    win_indptr = torch.zeros(bs + 1, dtype=torch.int32, device=dev)
    win_indptr[1:] = torch.cumsum(win_lens, dim=0)
    win_idx = torch.empty(bs * WINDOW, dtype=torch.int64, device=dev)
    create_flashinfer_kv_indices_triton[(bs, 1)](
        req_to_token,
        req_pool_indices,
        win_lens,
        win_indptr,
        win_start,
        win_idx,
        req_to_token.shape[1],
        ENTRY_PAGE_SIZE=1,
        TOKEN_BLOCK_PARALLEL=False,
        token_mapping=None,
    )
    o = torch.empty(rows, Q_HEADS, HEAD_DIM, dtype=q.dtype, device=dev)
    extend_attention_fwd(
        q.reshape(rows, Q_HEADS, HEAD_DIM),
        k_new.reshape(rows, KV_HEADS, HEAD_DIM).contiguous(),
        v_new.reshape(rows, KV_HEADS, HEAD_DIM).contiguous(),
        o,
        k_cache,
        v_cache,
        qo_indptr,
        win_indptr,
        win_idx,
        None,
        False,
        mask_indptr,
        DRAFT_ROWS,
        1.0,
        1.0,
        HEAD_DIM**-0.5,
        logit_cap=0.0,
        sliding_window_size=WINDOW,
        sinks=None,
        window_kv_offsets=win_start,
        xai_temperature_len=-1,
        page_size=1,
        score_mod=None,
        aux_tensors=None,
        extend_seq_lens_cpu=None,
        bf16_dot=False,
    )
    return o.reshape(rows, -1)


# --------------------------------------------------------------------------- MoE

EXPERTS = 128
TOPK_EXPERTS = 4
ROUTED_SCALE = 2.0
INTER = 3072 // TP  # a rank's width of a routed expert, and of the shared expert
DENSE_INTER = 12288 // TP
ALPHA = 1.702
LIMIT = 7.0


def router_logits(x: torch.Tensor, gate_weight: torch.Tensor) -> torch.Tensor:
    """f32 [rows, 128]: the router's scores before the gate, as the model computes
    them on gfx942 from its bf16 gate weight (minimax_m3.py:1024-1026)."""
    return torch.mm(x, gate_weight.t(), out_dtype=torch.float32)


def gate(logits: torch.Tensor, bias: torch.Tensor):
    """(expert ids int32 [rows, 4], weights f32 [rows, 4]): sigmoid, the correction
    bias, the top 4, the weights renormalized and scaled by 2.0, as ``select_experts``
    runs it for this model (topk.py:1732-1762 ``moe_fused_gate``)."""
    from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate

    weights, ids = moe_fused_gate(
        logits,
        bias,
        topk=TOPK_EXPERTS,
        scoring_func="sigmoid",
        num_fused_shared_experts=0,
        renormalize=True,
        routed_scaling_factor=ROUTED_SCALE,
        apply_routed_scaling_factor_on_output=True,
        num_token_non_padded=None,
        packed_out=None,
        sqrtsoftplus_log1p=False,
        dp_real_rows=None,
    )
    return ids.to(torch.int32), weights.to(torch.float32)


def random_experts_raw(seed: int, device) -> dict:
    """Raw routed-expert parameters of one rank as the checkpoint holds them: packed
    E2M1 codes w13 [128, 2 * 768, 6144 / 2] (gate rows, then up rows) and w2
    [128, 6144, 768 / 2], with their e8m0 scales a group of 32 around 2^-7."""
    gen = torch.Generator(device=device).manual_seed(seed)

    def codes(*shape):
        return torch.randint(
            0, 256, shape, dtype=torch.uint8, device=device, generator=gen
        )

    def scales(*shape):
        return torch.randint(
            119, 123, shape, dtype=torch.uint8, device=device, generator=gen
        )

    return {
        "w13": codes(EXPERTS, 2 * INTER, HIDDEN // 2),
        "s13": scales(EXPERTS, 2 * INTER, HIDDEN // 32),
        "w2": codes(EXPERTS, HIDDEN, INTER // 2),
        "s2": scales(EXPERTS, HIDDEN, INTER // 32),
    }


def real_experts_raw(layer, rank: int, device) -> dict:
    """Rank ``rank``'s slice of a target MoE layer's routed experts, as SGLang's
    loader shards them at TP4: rows of w1 (gate) and w3 (up), K columns of w2."""
    prefix, draft, index = parse_layer(layer)
    assert not draft and index >= 3, "routed experts are a target MoE layer's (3-59)"
    r0 = rank * INTER
    out = {
        "w13": torch.empty(EXPERTS, 2 * INTER, HIDDEN // 2, dtype=torch.uint8),
        "s13": torch.empty(EXPERTS, 2 * INTER, HIDDEN // 32, dtype=torch.uint8),
        "w2": torch.empty(EXPERTS, HIDDEN, INTER // 2, dtype=torch.uint8),
        "s2": torch.empty(EXPERTS, HIDDEN, INTER // 32, dtype=torch.uint8),
    }
    for e in range(EXPERTS):
        name = f"{prefix}block_sparse_moe.experts.{e}."
        for half, w in enumerate(("w1", "w3")):
            rows = slice(half * INTER, (half + 1) * INTER)
            out["w13"][e, rows] = _checkpoint(f"{name}{w}.weight", draft)[
                r0 : r0 + INTER
            ]
            out["s13"][e, rows] = _checkpoint(f"{name}{w}.weight_scale", draft)[
                r0 : r0 + INTER
            ]
        out["w2"][e] = _checkpoint(f"{name}w2.weight", draft)[
            :, r0 // 2 : (r0 + INTER) // 2
        ]
        out["s2"][e] = _checkpoint(f"{name}w2.weight_scale", draft)[
            :, r0 // 32 : (r0 + INTER) // 32
        ]
    return {k: v.to(device) for k, v in out.items()}


def real_router(layer, device):
    """(gate bf16 [128, 6144], correction bias f32 [128]) of a target MoE layer, as
    the model holds them (the checkpoint's f32 gate loaded into the bf16 parameter
    of SGLANG_OPT_USE_BF16_ROUTER_GEMM, minimax_m3.py:508-515)."""
    prefix, draft, index = parse_layer(layer)
    assert not draft and index >= 3, "the router is a target MoE layer's (3-59)"
    gate = (
        _checkpoint(f"{prefix}block_sparse_moe.gate.weight", draft)[:]
        .to(device)
        .to(torch.bfloat16)
    )
    bias = (
        _checkpoint(f"{prefix}block_sparse_moe.e_score_correction_bias", draft)[:]
        .to(device)
        .to(torch.float32)
    )
    return gate, bias


class _ExpertsConfig:
    """What MiniMaxM3MoE gives its experts (minimax_m3.py:447-464)."""

    activation = "silu"
    gemm1_alpha = ALPHA
    gemm1_beta = 1.0
    gemm1_clamp_limit = LIMIT
    swiglu_limit = LIMIT
    top_k = TOPK_EXPERTS
    num_fused_shared_experts = None


class _Holder:
    pass


def build_experts(raw: dict):
    """SGLang's quantization method of a layer's routed experts on gfx942, prepared by
    its own post-load step (quark_w4a4_mxfp4_moe.py ``_process_weights_triton_w4a16``):
    the W4A16 path through triton_kernels, at every row count. ``raw`` is kept for a
    stage that reads the loaded tensors."""
    from sglang.srt.layers.quantization.quark.schemes import quark_w4a4_mxfp4_moe as Q

    m = object.__new__(Q.QuarkW4A4MXFp4MoE)
    m.is_checkpoint_mxfp4_serialized = True
    m.dequantization_config = None
    m.moe_runner_config = _ExpertsConfig()
    layer = _Holder()
    layer.w13_weight = torch.nn.Parameter(raw["w13"].clone(), requires_grad=False)
    layer.w2_weight = torch.nn.Parameter(raw["w2"].clone(), requires_grad=False)
    layer.w13_weight_scale = torch.nn.Parameter(raw["s13"].clone(), requires_grad=False)
    layer.w2_weight_scale = torch.nn.Parameter(raw["s2"].clone(), requires_grad=False)
    m._process_weights_triton_w4a16(layer)
    # An SGLang that has moe.w4a16_experts_gfx942 prepares it in the step above for
    # batches of up to 64 rows (its sums of K are in another order), unless inference
    # is deterministic; a process without an exec config, as this one, is not. Left
    # unprepared, the method keeps triton_kernels, as it does under deterministic
    # inference; experts raises if it does not.
    m._w4a16_experts = None
    return m


def experts(
    method, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """bf16 [rows, 6144]: the routed experts' weighted sum for one rank
    (quark_w4a4_mxfp4_moe.py ``_apply_triton_w4a16``). That method took the layer
    ahead of the dispatch output, and did not read it; since sglang#60271 it takes
    the dispatch output alone. The installed one is called as its own parameters
    name them; one that names neither list is not called on a guess.

    The reference is that method's path through ``triton_kernels``: its two grouped
    GEMMs, w13 and then w2. The method's ``matmul`` is wrapped while it runs (it
    looks the function up at every call) and must be called exactly twice: an SGLang
    that hands a batch's GEMMs to a kernel of its own, one this file does not turn
    off, gives no reference here."""
    import importlib

    dispatch = SimpleNamespace(hidden_states=x, topk_output=(weights, ids, None))
    names = tuple(inspect.signature(method._apply_triton_w4a16).parameters)
    module = importlib.import_module("triton_kernels.matmul")
    own, calls = module.matmul, []

    def matmul(*args, **kwargs):
        calls.append(1)
        return own(*args, **kwargs)

    module.matmul = matmul
    try:
        if names == ("layer", "dispatch_output"):
            out = method._apply_triton_w4a16(None, dispatch)
        elif names == ("dispatch_output",):
            out = method._apply_triton_w4a16(dispatch)
        else:
            raise RuntimeError(
                f"SGLang's _apply_triton_w4a16 takes {names}, neither (layer, "
                "dispatch_output) nor (dispatch_output,): the routed experts' "
                "reference is not called"
            )
    finally:
        module.matmul = own
    if len(calls) != 2:
        raise RuntimeError(
            f"SGLang's routed experts called triton_kernels' matmul {len(calls)} "
            "times, not twice (w13, w2): they did not run in triton_kernels, and "
            "what they returned is not the reference"
        )
    return out.hidden_states


def experts_picks(
    method, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor
) -> tuple:
    """``experts`` and, beside its output, what SGLang's method handed its last
    kernel: f32 [rows, 4, 6144], each pick's product times its route weight, in the
    row's order of ``ids``. ``_apply_triton_w4a16`` views its second GEMM's rows so
    and has ``triton_kernels``' ``reduce`` add a row's four and round once. The tensor
    is taken from that call itself, the method's ``reduce`` wrapped while it runs (it
    looks the function up at every call): not from a copy of the method's statements,
    which an SGLang that changed them would leave behind."""
    import importlib

    module = importlib.import_module("triton_kernels.reduce")
    own, handed = module.reduce, []

    def reduce(y, *args, **kwargs):
        handed.append(y.clone())
        return own(y, *args, **kwargs)

    module.reduce = reduce
    try:
        out = experts(method, x, ids, weights)
    finally:
        module.reduce = own
    if len(handed) != 1:
        raise RuntimeError(
            f"SGLang's routed experts called triton_kernels' reduce {len(handed)} "
            "times, not once: what a row's output is the sum of is not known"
        )
    return out, handed[0]


# E2M1 code -> value; a byte holds two codes, the low nibble the even K
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def mxfp4_values(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """The f64 values [N, K] of packed MXFP4 rows: ``codes`` u8 [N, K / 2], ``scales``
    e8m0 u8 [N, K / 32]."""
    lut = torch.tensor(
        _E2M1 + tuple(-v for v in _E2M1), dtype=torch.float64, device=codes.device
    )
    c = codes.to(torch.int64)
    vals = torch.stack([lut[c & 15], lut[c >> 4]], dim=-1).reshape(codes.shape[0], -1)
    return vals * torch.exp2(scales.double() - 127).repeat_interleave(32, 1)


def experts_exact(raw: dict, x, ids, weights) -> torch.Tensor:
    """The routed experts' weighted sum in f64 on the checkpoint's values, with no
    rounding in between: f64 [rows, 6144]."""
    xd = x.double()
    out = torch.zeros(x.shape[0], HIDDEN, dtype=torch.float64, device=x.device)
    wd = weights.double()
    for e in torch.unique(ids).tolist():
        hit = ids == e
        rows = hit.any(1).nonzero().flatten()
        gu = xd[rows] @ mxfp4_values(raw["w13"][e], raw["s13"][e]).T
        gate = gu[:, :INTER].clamp(max=LIMIT)
        up = gu[:, INTER:].clamp(min=-LIMIT, max=LIMIT)
        act = gate * torch.sigmoid(ALPHA * gate) * (up + 1)
        y = act @ mxfp4_values(raw["w2"][e], raw["s2"][e]).T
        out[rows] += (wd * hit)[rows].sum(1, keepdim=True) * y
    return out


def swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    """bf16 [rows, 2 I] (gate | up) -> bf16 [rows, I]: the MLP's clamped SwiGLU-OAI
    as MiniMaxM3MLP calls it on gfx942 (minimax_m3.py:359-365; a torch.compile'd
    function, fused_moe.py:454-459)."""
    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
        swiglu_no_interleaved_with_alpha_and_limit,
    )

    return swiglu_no_interleaved_with_alpha_and_limit(gate_up, ALPHA, LIMIT)


def mlp(gate_up_lin, down_lin, x: torch.Tensor) -> torch.Tensor:
    """bf16 [rows, 6144] -> one rank's bf16 [rows, 6144]: gate_up, SwiGLU, down
    (``MiniMaxM3MLP.forward``, minimax_m3.py:395-405)."""
    return fp8_linear(down_lin, swiglu(fp8_linear(gate_up_lin, x)))


# ------------------------------------------------------------- the draft's KV write

DRAFT_LAYERS = 5
# the checkpoint's text_config: the target's layers 0 .. 59, its vocabulary
TARGET_LAYERS = 60
VOCAB = 200064


def draft_kv_layers(raws, k_norm_weights):
    """The draft's five layers as the KV write reads them: each layer's qkv_proj
    (``FP8_LINEARS["draft_qkv"]`` from its raw parameters) and SGLang's k_norm."""
    return [
        SimpleNamespace(
            qkv=build_fp8_linear("draft_qkv", raw),
            k_norm=gemma_norm(w),
            k_norm_weight=w,
        )
        for raw, w in zip(raws, k_norm_weights)
    ]


def draft_kv_write(
    hidden, hidden_norm, layers, rope, positions, loc_2d, commit_lens, pools
) -> None:
    """The DSpark draft's KV write after a verify step, from the gathered ``fc``
    projection of the target's hidden states (bf16 [rows, 6144]): ``hidden_norm``,
    then for every draft layer the whole qkv projection, the K head norm, RoPE on K,
    and K and V into the layer's pool rows ``loc_2d`` [requests, 8] of the rows below
    each request's commit length. What gfx942 runs: ``project_target_hidden``'s norm
    (dspark_minimax.py:174-179) and ``write_target_hidden_kv``'s per-layer path
    (dspark.py:1056-1115; memory_pool.py ``_set_kv_buffer_prefix_valid_impl``).
    ``pools``: {"k<l>", "v<l>"} bf16 [slots, 1, 128] a layer."""
    from sglang.srt.mem_cache.memory_pool import _set_kv_buffer_prefix_valid_impl

    x = hidden_norm(hidden)
    for i, layer in enumerate(layers):
        qkv = fp8_linear(layer.qkv, x)
        _, k, v = qkv.split([Q_SIZE, KV_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM], dim=-1)
        k_by_head = layer.k_norm(k.reshape(-1, HEAD_DIM))  # apply_k_norm
        k = k_by_head.view_as(k)
        _, k = rope(positions, k.new_empty(k.shape), k)  # apply_k_rope
        _set_kv_buffer_prefix_valid_impl(
            k.view(-1, KV_HEADS, HEAD_DIM),
            v.view(-1, KV_HEADS, HEAD_DIM),
            pools[f"k{i}"],
            pools[f"v{i}"],
            loc_2d,
            commit_lens,
            KV_HEADS * HEAD_DIM,
            torch.bfloat16,
            page_size=1,
            head_dim=HEAD_DIM,
        )
