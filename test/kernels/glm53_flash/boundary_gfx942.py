# SPDX-License-Identifier: Apache-2.0
"""``check_layer_gfx942.py --report-boundary``: the mHC boundaries of a gfx942 launch
against SGLang's own layer code, each on the launch's own values. A report: it counts
and judges nothing.

A KDA layer's launch has three hand-offs where streams are mixed (an ``ffn`` launch
has the last one alone); the launch leaves each in a mailbox:

1. the previous layer's post, owed at entry: the streams (``rnew_a``) against the
   write-back the layer before runs at its exit (``MHCState.apply_post``) on the
   launch's inputs;
2. the attention input: the normed row (``a_in``) and the attention's post and comb
   (``mix_a``) against the attention's read (``MHCState.read_attn_input``) of the
   launch's streams;
3. the FFN boundary: the streams after the attention's post (``rnew``), the normed
   FFN input (``a``) and the FFN's post and comb (the launch's outputs) against the
   FFN's read (``MHCState.update_and_read_ffn_input``), given the attention's output,
   the launch's streams and the launch's post and comb.

The reference is SGLang's mHC state of a GLM-5.3-Flash layer, built as the layer
builds it, with the layer class's own methods (``hc_attn_pre``, ``hc_ffn_pre``,
``hc_ffn_post_pre``, ``hc_post``) on a stand-in that holds what they read: five
config values and the two stages' parameters. Which kernels answer is then SGLang's
to decide, under the recipe's environment; the report says which did (on gfx942 with
AITER: ``mhc_post``, ``mhc_pre`` with the norm in it, and for a step of at most 16
rows the fused ``mhc_fused_post_pre``, whose mix projection reads the streams before
their rounding to bf16).

The attention's output never leaves the launch as one row; it is the sum of the
ranks' partials, which every rank holds in its peer buffer, added as SGLang's custom
all-reduce and the launch's seam add them: in f32 in rank order, rounded to bf16
once. Every reference starts from the launch's own upstream values, so what a line
counts is that hand-off's own difference. Two lines check the reading itself: the
launch's streams are its own post (``seam_post``, the launch's order of terms in
torch) of what was read, bit for bit, or the reading is wrong."""

import ast
import os
import types

import torch

from sgl_amd_mono.glm53_flash.gfx942.config import (
    EPS,
    HC_EPS,
    HC_MULT,
    HIDDEN,
    SINKHORN_ITERS,
)

MIX_A = HC_MULT * (1 + HC_MULT)
RECIPE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "e2e",
    "glm53_flash_mi300x_server.py",
)


def _words(buf: torch.Tensor, offset: int, count: int) -> torch.Tensor:
    """``count`` value words of tagged slots (a word and its tag word) at byte
    ``offset`` of a launch buffer."""
    return buf[offset:].view(torch.int32)[: 2 * count : 2].contiguous()


def launch_values(rt, rows: int, slot: int, kda: bool) -> dict:
    """What a launch left where its stages hand over (on its device): ``rnew`` [rows,
    HC_MULT, HIDDEN] the streams after the attention's post and ``a`` [rows, HIDDEN]
    the normed FFN input (bf16); ``parts`` [tp, rows, HIDDEN] the ranks' partials of
    the attention's output in peer-buffer slot ``slot``; with ``kda`` also ``rnew_a``
    (the streams after the owed post), ``a_in`` (the normed attention input, plain
    words) and ``post_a`` [rows, HC_MULT], ``comb_a`` [rows, HC_MULT, HC_MULT] (f32)."""
    sc, sy, tp = rt.sc, rt.sy, rt.key.tp

    def pairs(name, per_row):
        w = _words(rt.scratch, sc[name], rows * per_row // 2)
        return w.view(torch.bfloat16).view(rows, per_row).clone()

    out = dict(
        rnew=pairs("rnew", HC_MULT * HIDDEN).view(rows, HC_MULT, HIDDEN),
        a=pairs("a", HIDDEN),
        parts=_words(
            rt.peer.bytes,
            sy["attn"] + slot * sy["_part_stride"],
            tp * rows * HIDDEN // 2,
        )
        .view(torch.bfloat16)
        .view(tp, rows, HIDDEN)
        .clone(),
    )
    if kda:
        plain = rt.scratch[sc["a_in"] :].view(torch.int32)[: rows * HIDDEN // 2]
        mix = _words(rt.scratch, sc["mix_a"], rows * MIX_A).view(torch.float32)
        mix = mix.view(rows, MIX_A).clone()
        out.update(
            rnew_a=pairs("rnew_a", HC_MULT * HIDDEN).view(rows, HC_MULT, HIDDEN),
            a_in=plain.contiguous().view(torch.bfloat16).view(rows, HIDDEN).clone(),
            post_a=mix[:, :HC_MULT].contiguous(),
            comb_a=mix[:, HC_MULT:].reshape(rows, HC_MULT, HC_MULT).contiguous(),
        )
    return out


def reduce_parts(parts: torch.Tensor) -> torch.Tensor:
    """The attention's output of the ranks' partials [tp, rows, HIDDEN] (bf16): added
    in f32 in rank order from 0, rounded once (the launch's seam; SGLang's custom
    all-reduce on its TP group)."""
    total = torch.zeros(parts.shape[1:], dtype=torch.float32, device=parts.device)
    for part in parts:
        total = total + part.float()
    return total.bfloat16()


def seam_post(x, res, post, comb) -> torch.Tensor:
    """The launch's post in torch, its order of terms: stream j is comb[i][j] x
    res[i] added over i from 0, then post[j] x x, in f32, rounded to bf16. ``x``
    [n, HIDDEN], ``res`` [n, HC_MULT, HIDDEN] (bf16), ``post`` [n, HC_MULT], ``comb``
    [n, HC_MULT, HC_MULT] (f32)."""
    acc = torch.zeros(res.shape, dtype=torch.float32, device=res.device)
    for i in range(HC_MULT):
        acc = acc + comb[:, i, :, None].float() * res[:, i, None, :].float()
    return (acc + post[:, :, None].float() * x[:, None, :].float()).bfloat16()


def recipe_env() -> dict:
    """The environment the model's recipe gives a server (its ``ENV``), read from the
    recipe's text, set here for what is not set yet: SGLang's choice of mHC kernels
    is made under it, in the check's own process."""
    env = {}
    with open(RECIPE) as f:
        for node in ast.parse(f.read()).body:
            if isinstance(node, ast.Assign) and [
                t.id for t in node.targets if isinstance(t, ast.Name)
            ] == ["ENV"]:
                env = ast.literal_eval(node.value)
    for name, value in env.items():
        os.environ.setdefault(name, value)
    return env


def sglang_layer(ffn, attn=None):
    """SGLang's mHC state of a GLM-5.3-Flash layer as ``Glm5NextDecoderLayer`` builds
    it, the layer's methods bound to a stand-in that holds what they read (the
    config's mHC values and each stage's parameters), and each stage's input norm
    (SGLang's ``RMSNorm`` with the stage's weight). Returns (state, norms, took):
    ``took`` records, a method the state called, whether the norm was in it (None: it
    declined)."""
    from sglang.srt.layers.layer_boundary.residual.mhc import MHCState
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.models import glm5_next as model

    layer = types.SimpleNamespace(
        config=types.SimpleNamespace(
            mhc=True,
            hc_mult=HC_MULT,
            rms_norm_eps=EPS,
            hc_eps=HC_EPS,
            hc_sinkhorn_iters=SINKHORN_ITERS,
        )
    )
    norms = {}
    for stage, w in (("attn", attn), ("ffn", ffn)):
        if w is None:
            continue
        setattr(layer, f"hc_{stage}_fn", w.hc_fn)
        setattr(layer, f"hc_{stage}_scale", w.hc_scale)
        setattr(layer, f"hc_{stage}_base", w.hc_base)
        norm = RMSNorm(HIDDEN, eps=EPS)
        norm.weight = torch.nn.Parameter(w.g_norm, requires_grad=False)
        norms[stage] = norm
    for name in ("_hc_pre", "hc_attn_pre", "hc_ffn_pre", "hc_ffn_post_pre", "hc_post"):
        method = getattr(model.Glm5NextDecoderLayer, name)
        setattr(layer, name, types.MethodType(method, layer))
    took = {}

    def watched(name):
        method = getattr(layer, name)

        def call(*args, **kwargs):
            out = method(*args, **kwargs)
            took[name] = None if out is None else bool(out[-1])
            return out

        return call

    state = MHCState(
        hc_mult=HC_MULT,
        hc_attn_pre=watched("hc_attn_pre"),
        hc_ffn_pre=watched("hc_ffn_pre"),
        hc_post=layer.hc_post,
        hc_ffn_post_pre=(
            watched("hc_ffn_post_pre")
            if model.is_cross_layer_mhc_fusion_enabled()
            else None
        ),
    )
    return state, norms, took


def sglang_boundaries(ins, vals: dict, x_attn, ffn, attn=None) -> dict:
    """SGLang's layer at the launch's hand-offs, on the launch's device. ``ins``: the
    launch's inputs (x, residual, post [n, HC_MULT], comb) of its n rows; ``vals``:
    ``launch_values`` of those rows; ``x_attn`` [n, HIDDEN] the attention's output.
    Returns, a hand-off, what SGLang makes of the launch's values there, and under
    ``took`` a sentence on the kernels that answered."""
    recipe_env()
    from sglang.kernels.ops.layernorm import mhc
    from sglang.srt.models.deepseek_common.amd import deepseek_v4_fused_mhc as fused

    state, norms, took = sglang_layer(ffn, attn)
    n = x_attn.shape[0]
    ref = {}
    if attn is not None:
        x, res, post, comb = ins
        state.h_res, state.h_post = comb.reshape(n, HC_MULT * HC_MULT), post
        ref["rnew_a"] = state.apply_post(x, res.reshape(n, HC_MULT * HIDDEN)).reshape(
            n, HC_MULT, HIDDEN
        )
        ref["a_in"], _ = state.read_attn_input(
            vals["rnew_a"].reshape(n, HC_MULT * HIDDEN), out_norm=norms["attn"]
        )
        ref["post_a"] = state.h_post.reshape(n, HC_MULT).clone()
        ref["comb_a"] = state.h_res.reshape(n, HC_MULT, HC_MULT).clone()
        # the FFN's read starts from the launch's own streams and coefficients
        residual, post, comb = vals["rnew_a"], vals["post_a"], vals["comb_a"]
    else:
        _, residual, post, comb = ins
    state.h_res, state.h_post = comb.reshape(n, HC_MULT * HC_MULT), post
    a, rnew = state.update_and_read_ffn_input(
        x_attn, residual.reshape(n, HC_MULT * HIDDEN), out_norm=norms["ffn"]
    )
    ref.update(
        rnew=rnew.reshape(n, HC_MULT, HIDDEN),
        a=a,
        post=state.h_post.reshape(n, HC_MULT),
        comb=state.h_res.reshape(n, HC_MULT, HC_MULT),
    )
    torch.cuda.synchronize()
    said = []
    if attn is not None:
        said.append(
            f"the attention's read with the norm in it {took.get('hc_attn_pre')}"
        )
    if took.get("hc_ffn_post_pre") is not None:
        said.append(
            "the FFN's read by the fused boundary (hc_ffn_post_pre), the norm in it "
            f"{took['hc_ffn_post_pre']}"
        )
    else:
        said.append(
            "the FFN's read by hc_post, then hc_ffn_pre (NOT the fused boundary a "
            f"server takes at this width), the norm in it {took.get('hc_ffn_pre')}"
        )
    said.append(
        f"AITER's mHC in use {mhc._use_aiter_mhc()} (switched off at run time: "
        f"{mhc._AITER_MHC_RUNTIME_DISABLED}, the fused one "
        f"{fused._AITER_MHC_FUSED_POST_PRE_RUNTIME_DISABLED})"
    )
    ref["took"] = "; ".join(said)
    return ref


def _steps(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """bf16 values apart, element by element."""

    def line(t):
        i = t.contiguous().view(torch.int16).int()
        return torch.where(i < 0, -(i & 0x7FFF), i)

    return (line(a) - line(b)).abs()


def _whole_rows(mine: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """The rows every bf16 value of which is the reference's."""
    s = _steps(mine.cpu(), ref.to(mine.dtype).cpu())
    return (s.reshape(s.shape[0], -1) == 0).all(-1)


def _bf16_line(mine: torch.Tensor, ref) -> str:
    if ref is None:
        return "not compared"
    s = _steps(mine.cpu(), ref.to(mine.dtype).cpu())
    n = s.numel()
    rel = (mine.float().cpu() - ref.float().cpu()).norm() / ref.float().cpu().norm()
    return (
        f"{int((s == 0).sum())} of {n} bf16 values are SGLang's "
        f"({100.0 * float((s == 0).float().mean()):.3f} %), {int((s == 1).sum())} one "
        f"bf16 value off, {int((s > 1).sum())} farther (the farthest {int(s.max())}), "
        f"relative L2 {float(rel):.2e}, {int(_whole_rows(mine, ref).sum())} of "
        f"{mine.shape[0]} rows wholly"
    )


def _f32_line(mine: torch.Tensor, ref: torch.Tensor) -> str:
    a, b = mine.float().cpu().contiguous(), ref.float().cpu().contiguous()
    same = int((a.view(torch.int32) == b.view(torch.int32)).sum())
    apart = ((a - b).abs() / b.abs().clamp_min(1e-30)).max()
    return (
        f"{same} of {a.numel()} f32 values are SGLang's bits, the largest relative "
        f"difference {float(apart):.2e}"
    )


def report(ins, vals: dict, x_attn, ref: dict, what: str) -> None:
    """Print the hand-offs' lines (nothing is judged)."""
    x, res, post, comb = ins
    tag = f"{what}: (a report, nothing is judged)"
    print(f"{tag} SGLang's layer here: {ref['took']}", flush=True)
    if "rnew_a" in vals:
        own = seam_post(x, res, post, comb)
        print(
            f"{tag} the reading: the launch's streams after the owed post are its "
            f"own post of its inputs in {int((_steps(vals['rnew_a'], own) == 0).sum())} "
            f"of {own.numel()} values",
            flush=True,
        )
        print(
            f"{tag} 1. the owed post against SGLang's write-back of the launch's "
            f"inputs: {_bf16_line(vals['rnew_a'], ref['rnew_a'])}",
            flush=True,
        )
        print(
            f"{tag} 2. the attention input against SGLang's read of the launch's "
            f"streams: {_bf16_line(vals['a_in'], ref['a_in'])}; its post: "
            f"{_f32_line(vals['post_a'], ref['post_a'])}; its comb: "
            f"{_f32_line(vals['comb_a'], ref['comb_a'])}",
            flush=True,
        )
        residual, p, c = vals["rnew_a"], vals["post_a"], vals["comb_a"]
    else:
        residual, p, c = res, post, comb
    own = seam_post(x_attn, residual, p, c)
    print(
        f"{tag} the reading: the launch's streams after the attention's post are its "
        f"own post of the ranks' partials summed in "
        f"{int((_steps(vals['rnew'], own) == 0).sum())} of {own.numel()} values",
        flush=True,
    )
    print(
        f"{tag} 3. the FFN boundary against SGLang's read of the launch's values: "
        f"the streams: {_bf16_line(vals['rnew'], ref['rnew'])}; the FFN input: "
        f"{_bf16_line(vals['a'], ref['a'])}; the FFN's post: "
        f"{_f32_line(vals['post'], ref['post'])}; its comb: "
        f"{_f32_line(vals['comb'], ref['comb'])}",
        flush=True,
    )
    streams = _whole_rows(vals["rnew"], ref["rnew"])
    both = streams & _whole_rows(vals["a"], ref["a"])
    print(
        f"{tag} 3. rows whose streams are wholly SGLang's: {int(streams.sum())} of "
        f"{streams.numel()}; of those, the FFN input is wholly SGLang's in "
        f"{int(both.sum())}",
        flush=True,
    )
