# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from karverma-amd/vllm's port (vllm/models/deepseek_v41/amd/mono/gfx1250/
# weights.py), itself from ROCm/ATOM (https://github.com/ROCm/ATOM) pull request 4542 at
# c7217c23f, MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/models/deepseek_v41/mono/gfx1250/weights/{layer,planes,draft}.py
"""The gfx1250 step kernel's weights, from this rank's checkpoint copies (``ckpt``).

Each function returns tensors by the kernel's table names (``kernels/step.py`` LKEYS,
``kernels/tail.py`` TPTRS, ``kernels/draft_ctx.py`` CTPTRS). ``ck`` maps a checkpoint
name to this rank's copy (``Checkpoint``). A tensor the kernel reads as the checkpoint
stores it is that copy; others are derived once here: fp32 norms, the mHC mixes as bf16
hi / lo halves, the shared expert's plane, the MXFP8 head tiles. ``prefix`` is a layer's
checkpoint prefix: ``layers.i`` for target layer i, ``mtp.j`` for draft layer j. The
caller keeps every tensor alive: the kernel holds addresses.
"""

from __future__ import annotations

import numpy as np
import torch

from .ckpt import EXPERTS_KIND, KIND, as_bytes
from .kernels import dims as D

H, I, PAD = D.HID, D.MOE_I, D.MOE_IPAD
FN_ROWS = 128  # fnh / fnl: the hc fn's 24 x 4 H, zero padded to 32 x 4 rows of H
QKV_ROWS = D.Q_RANK + D.KV_DIM
ENG_W, ENG_N = 6144, (D.HC + 1) * H  # Engram: embedding width; kv rows
UGU, NUG, DNU, NDN = 160, I // 32, PAD // 128, H // 16
EXPU = NUG * UGU + NDN * DNU  # the shared expert plane's units
UNIT8 = 2176  # an FP8 unit: 32 lanes x 64 weight bytes + 32 lanes x 4 E8M0 codes


class MonoUnsupported(Exception):
    """The loaded model is outside what the step kernel is compiled for."""


class Checkpoint:
    """This rank's checkpoint copies kept at load (``ckpt.keep``), by name."""

    def __init__(self, copies: dict) -> None:
        self.copies = copies

    def __call__(self, name: str, shape=None) -> torch.Tensor:
        t = self.copies.get((KIND, name))
        if t is None:
            raise MonoUnsupported(f"checkpoint tensor {name} was not kept at load")
        if shape is not None and tuple(t.shape) != tuple(shape):
            raise MonoUnsupported(
                f"checkpoint tensor {name} {tuple(t.shape)}, expected {tuple(shape)}"
            )
        return t

    def has(self, name: str) -> bool:
        return (KIND, name) in self.copies

    def experts(self, prefix: str):
        stack = self.copies.get((EXPERTS_KIND, prefix))
        if stack is None or not stack.complete():
            raise MonoUnsupported(
                f"{prefix}: the routed experts were not all kept at load"
            )
        return stack.tensors


def as_dtype(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """``t`` as ``dtype``, contiguous: itself when it already is, else a copy."""
    if t.dtype == dtype and t.is_contiguous():
        return t
    return t.to(dtype).contiguous()


def fp8_rows(
    ck: Checkpoint, name: str, rows: int, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """An MXFP8 linear's ``(weight [rows, k] uint8, scale [rows / 32, k / 32] uint8)``:
    E4M3 in checkpoint row order, a 32 x 32 block's E8M0 code."""
    w = ck(f"{name}.weight", (rows, k))
    s = ck(f"{name}.scale", (rows // 32, k // 32))
    if w.element_size() != 1 or s.element_size() != 1:
        raise MonoUnsupported(
            f"{name}: {w.dtype} / {s.dtype}, not FP8 with E8M0 scales"
        )
    return as_bytes(w), as_bytes(s)


def hi_lo(fn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """An fp32 mHC mix ``fn`` as bf16 ``(hi, lo)`` with fn ~= hi + lo, flat and zero
    padded to FN_ROWS x H."""
    f = fn.detach().float().reshape(-1)
    if f.numel() > FN_ROWS * H:
        raise MonoUnsupported(f"hc fn {tuple(fn.shape)} > {FN_ROWS} x {H}")
    hi = torch.zeros(FN_ROWS * H, dtype=torch.bfloat16, device=f.device)
    lo = torch.zeros_like(hi)
    hi[: f.numel()] = f.to(torch.bfloat16)
    lo[: f.numel()] = (f - hi[: f.numel()].float()).to(torch.bfloat16)
    return hi, lo


def attention(ck: Checkpoint, prefix: str) -> dict[str, torch.Tensor]:
    """A layer's attention weights: the q latent and kv rows fused (wq_a, then wkv),
    the rank's wq_b heads, wo_a groups and wo_b columns (``ckpt.shard``)."""
    a = f"{prefix}.attn"
    wqa, sqa = fp8_rows(ck, f"{a}.wq_a", D.Q_RANK, H)
    wkv, skv = fp8_rows(ck, f"{a}.wkv", D.KV_DIM, H)
    out = {
        "wqkv": torch.cat([wqa, wkv]).contiguous(),
        "wqkv_s": torch.cat([sqa, skv]).contiguous(),
    }
    out["wqb"], out["wqb_s"] = fp8_rows(ck, f"{a}.wq_b", D.HEADS * D.KV_DIM, D.Q_RANK)
    out["woa"], out["woa_s"] = fp8_rows(
        ck, f"{a}.wo_a", D.GROUPS * D.O_RANK, 8 * D.KV_DIM
    )
    out["wob"], out["wob_s"] = fp8_rows(ck, f"{a}.wo_b", H, D.GROUPS * D.O_RANK)
    # qnw padded to the whole qkv row: the C epilogue loads qnw[col] for every
    # column, the kv ones too, before it selects
    qn = ck(f"{a}.q_norm.weight", (D.Q_RANK,))
    qnw = torch.zeros(QKV_ROWS, dtype=torch.float32, device=qn.device)
    qnw[: D.Q_RANK].copy_(qn.float())
    out["qnw"] = qnw
    out["kvnw"] = as_dtype(ck(f"{a}.kv_norm.weight", (D.KV_DIM,)), torch.float32)
    out["sink"] = as_dtype(ck(f"{a}.attn_sink", (D.HEADS,)), torch.float32)
    return out


def ffn_front(ck: Checkpoint, prefix: str, experts: int) -> dict[str, torch.Tensor]:
    """A layer's FFN front: its mHC mix, norm and router."""
    fnh, fnl = hi_lo(ck(f"{prefix}.hc_ffn_fn"))
    gate = ck(f"{prefix}.ffn.gate.weight", (experts, H))
    nw = ck(f"{prefix}.ffn_norm.weight", (H,)).to(torch.bfloat16)
    return {
        "fnh": fnh,
        "fnl": fnl,
        "hsc": as_dtype(ck(f"{prefix}.hc_ffn_scale"), torch.float32),
        "hbs": as_dtype(ck(f"{prefix}.hc_ffn_base"), torch.float32),
        "nw": nw.contiguous(),
        "gate": as_dtype(gate, torch.bfloat16),
        # the router's rows with the FFN norm weight folded in (it scales by rstd)
        "gatef": (gate.float() * nw.float()[None, :]).to(torch.bfloat16).contiguous(),
        "gbias": as_dtype(ck(f"{prefix}.ffn.gate.bias", (experts,)), torch.float32),
    }


def attention_front(
    ck: Checkpoint, next_prefix: str | None, final_norm: str | None
) -> dict[str, torch.Tensor]:
    """The attention front that ends a layer: the next layer's attention mix and norm,
    or (a segment's last layer) the final collapse, of which the kernel reads only the
    final norm's weight (V4.1 has no learned head mix)."""
    if next_prefix is not None:
        afnh, afnl = hi_lo(ck(f"{next_prefix}.hc_attn_fn"))
        return {
            "afnh": afnh,
            "afnl": afnl,
            "ahsc": as_dtype(ck(f"{next_prefix}.hc_attn_scale"), torch.float32),
            "ahbs": as_dtype(ck(f"{next_prefix}.hc_attn_base"), torch.float32),
            "anw": as_dtype(
                ck(f"{next_prefix}.attn_norm.weight", (H,)), torch.bfloat16
            ),
        }
    norm = ck(final_norm, (H,))
    zero = torch.zeros(FN_ROWS * H, dtype=torch.bfloat16, device=norm.device)
    return {
        "afnh": zero,
        "afnl": zero,
        "ahsc": torch.zeros(3, dtype=torch.float32, device=norm.device),
        "ahbs": torch.zeros(24, dtype=torch.float32, device=norm.device),
        "anw": as_dtype(norm, torch.bfloat16),
    }


def layer_row(
    ck: Checkpoint, prefix: str, experts: int, next_prefix=None, final_norm=None
) -> dict:
    """A layer-table row's weights (the caches, RoPE table, indexer, compressor and
    Engram entries are bound apart)."""
    return {
        **attention(ck, prefix),
        **ffn_front(ck, prefix, experts),
        **attention_front(ck, next_prefix, final_norm),
    }


def routed_experts(ck: Checkpoint, prefix: str) -> dict[str, torch.Tensor]:
    """A layer's routed experts in AITER's gfx1250 FlyDSL MXFP4 layout (``ckpt``)."""
    return ck.experts(prefix)


def _shared_maps(ish: int):
    lane = np.arange(32)
    r = lane % 16
    wofs = (
        16 * (lane // 16)[:, None, None]
        + 32 * np.arange(4)[None, :, None]
        + np.arange(16)[None, None, :]
    )  # [32][4][16]
    tp = np.arange(NUG * 4)
    ug_rows = np.where(
        r[None, :] < 8,
        tp[:, None] * 8 + r[None, :],
        ish + tp[:, None] * 8 + (r[None, :] - 8),
    )
    ug_off = np.arange(40)[:, None, None, None] * 128 + wofs[None]
    g, tl = tp // 4, tp % 4
    ug_u = (g[:, None] * 40 + np.arange(40)[None, :]) * 4 + tl[:, None]
    dn_rows = np.arange(NDN)[:, None] * 16 + r[None, :]
    dn_off = np.arange(DNU)[:, None, None, None] * 128 + wofs[None]
    dn_u = NUG * UGU + np.arange(NDN)[:, None] * DNU + np.arange(DNU)[None, :]
    sc_ug = np.arange(40)[:, None] * 4 + np.arange(4)[None, :]
    sc_dn = np.arange(DNU)[:, None] * 4 + np.arange(4)[None, :]
    return ug_rows, ug_off, ug_u, dn_rows, dn_off, dn_u, sc_ug, sc_dn


def pack_shared(gate_up, gate_up_scale, down, down_scale) -> torch.Tensor:
    """The shared expert's FP8 plane ``[EXPU][UNIT8]`` in the routed planes' unit order
    (lane l: row l % 16, K chunks 16 (l // 16) + 32 c, c < 4), from the rank's
    checkpoint-layout shards: gate_up ``[2 I, H]`` (gate rows, then up rows) with its
    block scales ``[2 I / 32, H / 32]``, down ``[H, I]`` with ``[H / 32, I / 32]``."""
    dev = gate_up.device
    ug_rows, ug_off, ug_u, dn_rows, dn_off, dn_u, sc_ug, sc_dn = (
        torch.as_tensor(a, device=dev) for a in _shared_maps(gate_up.shape[0] // 2)
    )
    ug, dn = as_bytes(gate_up), as_bytes(down)
    ugs = as_bytes(gate_up_scale).repeat_interleave(32, 0)  # a code a row
    dns = as_bytes(down_scale).repeat_interleave(32, 0)
    out = torch.empty((EXPU, UNIT8), dtype=torch.uint8, device=dev)
    out[ug_u.reshape(-1), :2048] = ug[
        ug_rows[:, None, :, None, None], ug_off[None]
    ].reshape(NUG * 4 * 40, 2048)
    out[ug_u.reshape(-1), 2048:] = ugs[
        ug_rows[:, None, :, None], sc_ug[None, :, None, :]
    ].reshape(NUG * 4 * 40, 128)
    kd = dn.shape[1]
    w = dn[dn_rows[:, None, :, None, None], dn_off.clamp(max=kd - 1)[None]]
    w = torch.where(
        (dn_off < kd)[None], w, torch.zeros((), dtype=torch.uint8, device=dev)
    )
    out[dn_u.reshape(-1), :2048] = w.reshape(NDN * DNU, 2048)
    sc = dns[dn_rows[:, None, :, None], sc_dn.clamp(max=NUG - 1)[None, :, None, :]]
    sc = torch.where(
        (sc_dn < NUG)[None, :, None, :],
        sc,
        torch.full((), 127, dtype=torch.uint8, device=dev),
    )
    out[dn_u.reshape(-1), 2048:] = sc.reshape(NDN * DNU, 128)
    return out


def shared_plane(ck: Checkpoint, prefix: str) -> torch.Tensor:
    """The plane of a layer's shared expert (w1 gate, w3 up, w2 down)."""
    s = f"{prefix}.ffn.shared_experts"
    g, gs = fp8_rows(ck, f"{s}.w1", I, H)
    u, us = fp8_rows(ck, f"{s}.w3", I, H)
    d, ds = fp8_rows(ck, f"{s}.w2", H, I)
    return pack_shared(torch.cat([g, u]), torch.cat([gs, us]), d, ds)


def indexer(ck: Checkpoint, prefix: str) -> dict[str, torch.Tensor]:
    """An index source's scorer weights."""
    ix = f"{prefix}.attn.indexer"
    iqw, iqws = fp8_rows(ck, f"{ix}.wq_b", D.INDEX_HEADS * D.INDEX_DIM, D.Q_RANK)
    weights = ck(f"{ix}.weights_proj.weight", (D.INDEX_HEADS, H))
    return {"iqw": iqw, "iqws": iqws, "iww": as_dtype(weights, torch.bfloat16)}


def compressor(ck: Checkpoint, prefix: str, ratio: int) -> dict[str, torch.Tensor]:
    """A kv source's compressor and index-key weights: wkv, then (ratio 2) wgate rows.
    The pad position embedding the kernel adds to the scores (``cape``) is zero in V4.1."""
    c, ix = f"{prefix}.attn.compressor", f"{prefix}.attn.indexer"
    parts = [ck(f"{c}.wkv.weight", (D.KV_DIM, H))]
    if ratio == 2:
        parts.append(ck(f"{c}.wgate.weight", (D.KV_DIM, H)))
    cw = torch.cat(parts)
    if cw.dtype != torch.bfloat16:
        raise MonoUnsupported(f"{c}: wkv {cw.dtype}, not bf16")
    return {
        "cwkv": cw.contiguous(),
        "cnw": as_dtype(ck(f"{c}.norm.weight", (D.KV_DIM,)), torch.bfloat16),
        "cape": torch.zeros(2, D.KV_DIM, dtype=torch.float32, device=cw.device),
        "cwk": as_dtype(ck(f"{ix}.wk.weight", (D.INDEX_DIM, D.KV_DIM)), torch.bfloat16),
        "cknw": as_dtype(ck(f"{ix}.k_norm.weight", (D.INDEX_DIM,)), torch.bfloat16),
    }


def engram(ck: Checkpoint, prefix: str) -> dict[str, torch.Tensor]:
    """An Engram layer's projection (whole: a rank computes its hidden columns of every
    branch) and gate."""
    e = f"{prefix}.engram"
    w, ws = fp8_rows(ck, f"{e}.wkv", ENG_N, ENG_W)
    q, k = ck(f"{e}.q_weight", (D.HC, H)), ck(f"{e}.k_weight", (D.HC, H))
    return {"engw": w, "engws": ws, "enggw": (q.float() * k.float()).contiguous()}


def tile_head(w: torch.Tensor) -> torch.Tensor:
    """The rank's LM head shard ``[V / tp, H]`` bf16 as the MXFP8 head's uint8
    ``[V / 16][H / 128 x 2112]``: per (16-row tile, 128-column step) 32 lanes x 64 B of
    E4M3 (lane l: row l % 16, the 16-column chunks (l // 16) 16 + 32 c) then 16 rows x 4
    E8M0 codes. Codes: ceil(log2(max(amax, 1e-10) / 448)) + 127 in [1, 254]; values
    w * 2^(127 - code) clamped to +-448, round to nearest even."""
    v, h = w.shape
    nt, ns = v // 16, h // 128
    res = torch.empty(nt, ns * 2112, dtype=torch.uint8, device=w.device)
    out = res.view(nt, ns, 2112)
    for t0 in range(0, nt, 256):  # in tile chunks: the fp32 copy is 2x the shard
        t1 = min(nt, t0 + 256)
        x = w[t0 * 16 : t1 * 16].float().view(t1 - t0, 16, ns, 4, 32)
        am = x.abs().amax(-1).clamp_min(1e-10) / 448.0
        m, e = torch.frexp(am)  # am = m 2^e, m in [0.5, 1)
        code = (e - (m == 0.5).to(e.dtype) + 127).clamp(1, 254)
        q = (x * torch.exp2((127 - code).float()).unsqueeze(-1)).clamp(-448.0, 448.0)
        q = q.to(torch.float8_e4m3fn).view(torch.uint8).view(t1 - t0, 16, ns, 128)
        d = q.view(t1 - t0, 16, ns, 4, 2, 16).permute(0, 2, 4, 1, 3, 5)
        out[t0:t1, :, :2048] = d.reshape(t1 - t0, ns, 2048)
        out[t0:t1, :, 2048:] = (
            code.to(torch.uint8).permute(0, 2, 1, 3).reshape(t1 - t0, ns, 64)
        )
    return res


def tail(ck: Checkpoint, ndr: int) -> dict[str, torch.Tensor]:
    """The step tail's and the draft context's weights: the whole embedding, the rank's
    LM head tiles, the Markov head (``embed`` whole, the rank's ``head`` rows), the
    draft's main projection and norm, and each draft layer's KV projection."""
    out = {"emb": ck("embed.weight", (D.VOCAB, H))}
    if out["emb"].dtype != torch.bfloat16:
        raise MonoUnsupported(f"embedding {out['emb'].dtype}")
    out["hw"] = tile_head(ck("head.weight", (D.VR, H)).to(torch.bfloat16))
    last = f"mtp.{ndr - 1}"
    out["mw1"] = as_dtype(ck(f"{last}.markov_head.embed.weight"), torch.bfloat16)
    out["mw2"] = as_dtype(ck(f"{last}.markov_head.head.weight"), torch.bfloat16)
    if (
        out["mw1"].shape[0] != D.VOCAB
        or out["mw2"].shape[0] != D.VR
        or out["mw1"].shape[1] != out["mw2"].shape[1]
    ):
        raise MonoUnsupported(
            f"Markov head {tuple(out['mw1'].shape)} / {tuple(out['mw2'].shape)}"
        )
    out["mpw"], out["mps"] = fp8_rows(ck, "mtp.0.main_proj", H, ndr * H)
    out["mnw"] = as_dtype(ck("mtp.0.main_norm.weight", (H,)), torch.bfloat16)
    for j in range(ndr):
        out[f"wkv{j}"], out[f"wks{j}"] = fp8_rows(ck, f"mtp.{j}.attn.wkv", D.KV_DIM, H)
        out[f"knw{j}"] = as_dtype(
            ck(f"mtp.{j}.attn.kv_norm.weight", (D.KV_DIM,)), torch.bfloat16
        )
    return out


def noise_row(emb: torch.Tensor, token_id: int) -> torch.Tensor:
    """The DSpark noise token's embedding row."""
    return emb[token_id].contiguous()
