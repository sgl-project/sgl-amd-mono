# SPDX-License-Identifier: Apache-2.0
"""The index keys a GLM-5.3 gfx942 indexer launch caches, against SGLang's writer of
that cache on gfx942, under torchrun (as ``check_layer.py``):

    torchrun --nproc-per-node 2 test/kernels/glm53_gfx942/check_index_key.py \\
        --shard-tp 8 [--kind index] [--rows 2,4,8] [--rowsets p0,v4] [--layers 3]

SGLang's dense indexer caches a token's key as ``k_norm(wk(x))`` (a LayerNorm), its
first 64 dimensions rotated (interleaved RoPE), Hadamard-transformed, and quantized
by AITER's ``indexer_k_quant_and_cache``: on gfx942 FNUZ bytes of the key over
``2^ceil(log2(max(amax, 1e-4) / 240))`` (``scale_fmt="ue8m0"``), in 16-token x
16-dimension tiles with the scales after a page's keys. The launch writes the same
cache (``kernel.py``'s ``index_key`` stage).

Per kind, row set and width, ``--layers`` launches run a step, and for every live row
of every launch the cached key (its 128 bytes and scale) is compared with:

- **the f32 key** (``reference_key``): the launch's own ``wk`` projection (its
  ``index_k`` mailbox) through the LayerNorm, the rotation and the transform in f32,
  as the kernel orders them. ``cosine`` and ``rel`` of the dequantized cached key
  (``layer.index.cosine``'s bound, 0.999, here against f32 instead of SGLang's key);
- **the scale rule**: the cached scale against ``2^ceil(log2(max(amax, 1e-4) / 240))``
  of the f32 key rounded to bf16, which is what SGLang's indexer hands its writer
  and what the launch quantizes (``scale_off``: rows whose scale differs;
  ``rule224_differs``: rows the 224 rule of the launch's activations would scale
  otherwise);
- **AITER's writer** on the f32 key rounded to bf16, as SGLang's indexer hands it
  over and as the launch quantizes it: ``aiter_scale_off`` (rows whose scale
  differs), ``aiter_step`` (bytes one FNUZ code off: the reference's f32 sums and
  rsqrt are torch's, not the kernel's, so a value at a rounding point may round the
  other way) and ``aiter_far`` (bytes further off: none).

Negative controls on each row: the reference without its Hadamard transform, and
rotated as the next position, must each fall below the cosine bound. Prints a ``KEY``
line per model and ``KEY_RESULT passed=True`` when every row is within the bounds."""

import argparse
import os
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_layer as cl  # noqa: E402
from check_topk import _hadamard  # noqa: E402

from sgl_amd_mono.glm53.gfx942.config import INDEX_KEY_MAX  # noqa: E402
from sgl_amd_mono.glm53.gfx942.layout import INDEX_DIM  # noqa: E402

COSINE_BOUND = 0.999  # spec.NUMERICS["layer.index.cosine"]
# the share of a model's key bytes that may be one FNUZ code off AITER's
AITER_STEP_BOUND = 0.01


def _pairs_f32(rt, name: str, n: int) -> torch.Tensor:
    """The first n value words of a mailbox's (f32, tag) pairs."""
    at = rt.sc[name]
    return rt.scratch[at : at + n * 8].view(torch.int32)[0::2].view(torch.float32)


def reference_key(rt, model, layer: int, s: int, W: int, hadamard=True, shift=0):
    """Row s's index key before its quantization, f32 [128]: the launch's wk
    projection through the k LayerNorm (f32, eps 1e-6), the rotation of its first 64
    dimensions at the row's position (+ ``shift``) and the Hadamard transform."""
    ik = _pairs_f32(rt, "index_k", W * INDEX_DIM).view(W, INDEX_DIM)[s].clone()
    keep = model.weights[layer].keep
    g, b = keep[5].float(), keep[6].float()
    mean = ik.sum() * (1.0 / INDEX_DIM)
    centered = ik - mean
    rstd = torch.rsqrt((centered * centered).sum() * (1.0 / INDEX_DIM) + 1.0e-6)
    v = centered * rstd * g + b
    pos = int(model.step_tables.positions[s]) + shift
    cos, sin = model.cos[pos].float(), model.sin[pos].float()
    v0, v1 = v[0:64:2].clone(), v[1:64:2].clone()
    v[0:64:2] = v0 * cos - v1 * sin
    v[1:64:2] = v0 * sin + v1 * cos
    return _hadamard(v[None])[0] if hadamard else v


def scale_rule(key: torch.Tensor) -> float:
    """SGLang's ue8m0 scale of a key on gfx942: 2^ceil(log2(max(amax, 1e-4) / 240))."""
    amax = max(float(key.abs().max()), 1.0e-4)
    return float(
        2.0 ** torch.ceil(torch.log2(torch.tensor(amax / INDEX_KEY_MAX).double()))
    )


def aiter_key(key_bf16: torch.Tensor):
    """(bytes [128], scale) AITER's writer caches for one bf16 key: a one-page cache
    in SGLang's layout, the token at slot 5."""
    from aiter.ops.cache import indexer_k_quant_and_cache

    page = torch.zeros(
        1, cl.PAGE, INDEX_DIM + 4, dtype=torch.uint8, device=key_bf16.device
    )
    slot = torch.tensor([5], dtype=torch.int64, device=key_bf16.device)
    indexer_k_quant_and_cache(
        key_bf16[None].contiguous(),
        page.view(cl.FP8),
        slot,
        INDEX_DIM,
        "ue8m0",
        preshuffle=True,
    )
    torch.cuda.synchronize()
    entry = cl._index_entries(page, slot)[0]
    return entry[:INDEX_DIM].clone(), float(
        entry[INDEX_DIM:].contiguous().view(torch.float32)[0]
    )


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=0))


def check_row(rt, model, layer: int, s: int, W: int, use_aiter: bool) -> dict:
    slot = model.step_tables.slots[s : s + 1]
    entry = cl._index_entries(model.caches[layer].idx, slot)[0]
    got_bytes = entry[:INDEX_DIM].clone()
    got_scale = float(entry[INDEX_DIM:].contiguous().view(torch.float32)[0])
    got = got_bytes.contiguous().view(cl.FP8).float() * got_scale
    ref = reference_key(rt, model, layer, s, W)
    key = ref.bfloat16().float()
    out = {
        "cosine": _cos(got, ref),
        "rel": float((got - ref).norm() / ref.norm().clamp_min(1e-30)),
        "scale_off": int(got_scale != scale_rule(key)),
        # where the 224 rule (the launch's activation quantizer) would differ
        "rule224_differs": int(
            scale_rule(key) != scale_rule(key * (INDEX_KEY_MAX / 224.0))
        ),
        "nan_bytes": int((got_bytes == 0x80).sum()),
        "no_hadamard": _cos(got, reference_key(rt, model, layer, s, W, hadamard=False)),
        "next_position": _cos(got, reference_key(rt, model, layer, s, W, shift=1)),
    }
    if use_aiter:
        a_bytes, a_scale = aiter_key(key.bfloat16())
        out["aiter_scale_off"] = int(a_scale != got_scale)
        # FNUZ codes order as sign-magnitude bytes: the distance of two codes
        a, b = (_signed(x) for x in (a_bytes, got_bytes))
        out["aiter_step"] = int(((a - b).abs() == 1).sum())
        out["aiter_far"] = int(((a - b).abs() > 1).sum())
    return out


def _signed(codes: torch.Tensor) -> torch.Tensor:
    """FNUZ bytes as integers in value order: the magnitude bits, negated for a set
    sign bit (0x80, FNUZ's NaN, has none here)."""
    c = codes.long()
    return torch.where(c >= 0x80, -(c - 0x80), c)


def run(model, W: int, use_aiter: bool) -> list:
    """A step of ``model``: every live row's result after each launch."""
    rows = []

    def after(i, _):
        torch.cuda.synchronize()
        rt = model.ops[i].rt
        for s in range(W):
            if int(model.step_tables.slots[s]) >= 0:
                rows.append(check_row(rt, model, i, s, W, use_aiter))

    model.step(after=after)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=("index", "dense", "embed"), default="index")
    ap.add_argument("--rows", default="2,4,8")
    ap.add_argument("--rowsets", default="p0,v4")
    ap.add_argument("--layers", type=int, default=3, help="launches a step")
    ap.add_argument("--kv", choices=("bf16", "fp8"), default="fp8")
    ap.add_argument("--deadline", type=float, default=60.0)
    ap.add_argument("--no-aiter", action="store_true", help="skip AITER's writer")
    ap.add_argument(
        "--shard-tp",
        type=int,
        default=0,
        help="each rank holds this TP size's shard (default: the ranks' count)",
    )
    args = ap.parse_args()
    rank, tp = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.device("cuda", torch.cuda.current_device())
    dist.init_process_group("gloo")
    group = dist.new_group(backend="gloo")
    ok = True
    for rowset in args.rowsets.split(","):
        for W in map(int, args.rows.split(",")):
            positions, requests = cl.rows_of(W, rowset)
            model = cl.Model(
                cl.kinds_of(args.kind, args.layers),
                positions,
                requests,
                rank,
                tp,
                group,
                device,
                args,
                raw=False,
            )
            rows = run(model, W, not args.no_aiter)
            torch.cuda.synchronize()
            rec = {
                "name": f"{args.kv}-{args.kind}/w{W}{rowset}",
                "rows_checked": len(rows),
                "cosine_min": min(r["cosine"] for r in rows),
                "rel_max": max(r["rel"] for r in rows),
                "scale_off": sum(r["scale_off"] for r in rows),
                "rule224_differs": sum(r["rule224_differs"] for r in rows),
                "nan_bytes": sum(r["nan_bytes"] for r in rows),
                "no_hadamard_max": max(r["no_hadamard"] for r in rows),
                "next_position_max": max(r["next_position"] for r in rows),
                "clean": model.errors() == 0,
            }
            if not args.no_aiter:
                rec["aiter_scale_off"] = sum(r["aiter_scale_off"] for r in rows)
                rec["aiter_step"] = sum(r["aiter_step"] for r in rows)
                rec["aiter_far"] = sum(r["aiter_far"] for r in rows)
            rec["ok"] = (
                rec["cosine_min"] >= COSINE_BOUND
                and rec["scale_off"] == 0
                and rec["nan_bytes"] == 0
                and rec["no_hadamard_max"] < COSINE_BOUND
                and rec["next_position_max"] < COSINE_BOUND
                and rec["clean"]
                and (
                    args.no_aiter
                    or (
                        rec["aiter_scale_off"] == 0
                        and rec["aiter_far"] == 0
                        and rec["aiter_step"]
                        <= AITER_STEP_BOUND * len(rows) * INDEX_DIM
                    )
                )
            )
            ok &= rec["ok"]
            if rank == 0:
                print(
                    "KEY "
                    + " ".join(
                        f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}"
                        for k, v in rec.items()
                    ),
                    flush=True,
                )
            model.close()
            del model
            torch.cuda.empty_cache()
    oks = [None] * tp
    dist.all_gather_object(oks, ok, group=group)
    if rank == 0:
        print(f"KEY_RESULT tp={tp} passed={all(oks)}", flush=True)
    dist.barrier(group=group)
    dist.destroy_process_group()
    return 0 if all(oks) else 1


if __name__ == "__main__":
    sys.exit(main())
