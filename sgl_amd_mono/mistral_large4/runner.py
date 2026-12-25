# SPDX-License-Identifier: Apache-2.0
"""Per-rank launch state of Mistral Large 4's decode monokernel inside SGLang: vLLM's
specialized-decode runner (``runtime/runner.py`` of vorapolsiloai/vllm at b55d7c2617)
on SGLang's objects.

One launch per MoE layer (1 to 71) maps the residual stream x [rows, 6144] to the next
layer's, its attention, MoE and both TP all-reduces in-kernel. The launches of a step
share one step counter and one scratch per kernel kind (the RoPE kind's scratch holds
the top-k the index-sharing layers read), so a step launches every MoE layer in order.

What the launches read from SGLang:

- weights: ``weights.build_layer`` per loaded decoder layer;
- latent cache: ``get_key_buffer(kv_source_layer_id)``, [slots, 1, 576] raw e4m3 (the
  KV-sharing layers read their provider's buffer);
- index cache: ``get_index_k_with_scale_buffer(layer_id)``, [pages, 64 * 132],
  preshuffled with ue8m0 scales (the kernels' format);
- block table: the DSA backend's ``forward_metadata.real_page_table`` [bs, w] int32,
  copied into a fixed [W, stride] buffer (the kernels are built for one stride);
- slots: ``forward_batch.out_cache_loc`` (SGLang's pad slot 0 becomes -1);
- RoPE: a RoPE layer's ``rotary_emb.cos_sin_cache`` [pos, 64];
- peers: SGLang's TP CPU group, over the HIP runtime torch loaded (``_bind_torch_hip``).
"""

from __future__ import annotations

import ctypes
import math

import torch
import torch.distributed as dist

from sgl_amd_mono.mistral_large4 import weights as W
from sgl_amd_mono.mistral_large4.spec import INDEXER_CP_TP_SIZES

HIDDEN = 6144
TOPK = 2048
PAGE = 64
FAULT_WORD_BYTES = 64
# launch-order weight arguments (vLLM runtime/runner.py, mono/op.py)
_WEIGHT_ARGS = (
    "g_in",
    "g_q",
    "g_kv",
    "g_post",
    "w_qkv_a",
    "s_qkv_a",
    "w_q_b",
    "s_q_b",
    "w_uk",
    "s_uk",
    "w_uv",
    "s_uv",
    "w_o",
    "s_o",
    "w_r",
    "bias",
    "w_ug",
    "s_ug",
    "w_dn",
    "s_dn",
)


def _ptr(t: torch.Tensor) -> int:
    return t.data_ptr()


def _cache_compiled_launch(launch, *, disable_slp=False):
    """Reuse the FlyDSL specialization for one runner, width and layer kind."""
    import inspect

    import flydsl.compiler as flyc

    # 0.4.2 already skips tracing on cache hits. Its compile() can also
    # launch the kernel, so calling the result would run the layer twice.
    if "compile_only" not in inspect.signature(flyc.compile).parameters:
        return launch

    # FlyDSL 0.5.5 on gfx950 spills 24–32 VGPRs per thread for TP4 width 4.
    # Scope the LLVM option to this specialization. Leave prefill unchanged.
    compile_fn = flyc.compile
    if disable_slp:
        compile_fn = flyc.compile[{"llvm_options": {"vectorize-slp": False}}]
    compiled = None

    def dispatch(*args):
        nonlocal compiled
        if compiled is None:
            # 0.5.5 retraces ordinary JIT calls even on an artifact cache hit.
            compiled = compile_fn(launch, *args, compile_only=True)
        compiled(*args)

    return dispatch


def _variant(kind):
    from sgl_amd_mono.mistral_large4.gfx950.runtime.variants import load_variant

    nope, kv_share, _ = W.KINDS[kind]
    return load_variant(nope, kv_share)


def _bind_torch_hip(log) -> None:
    """Point the kernels' peer-memory IPC at the HIP runtime torch loaded.

    ``gfx950/mono/common/runtime/hip_ipc.py`` opens ``libamdhip64`` by name, under
    ``ROCM_PATH`` first. In an image whose torch ships its own ROCm libraries that is a
    second HIP runtime: it does not know torch's allocations (``hipIpcGetMemHandle``
    fails) and keeps device 0 current. Opening the path torch mapped returns torch's
    library; a CDLL of its own, as ``common.peer.hip_runtime`` sets its own argtypes on
    its CDLL."""
    import sgl_amd_mono.mistral_large4.gfx950.mono.common.runtime.hip_ipc as hip_ipc

    def mapped():
        paths = []
        with open("/proc/self/maps") as maps:
            for line in maps:
                path = line.split()[-1]
                if "libamdhip64" in path and path not in paths:
                    paths.append(path)
        return paths

    libs = mapped()
    if len(libs) != 1:
        raise RuntimeError(f"expected torch's one HIP runtime mapped, found {libs}")
    hip_ipc._DEFAULT_RUNTIME._library = ctypes.CDLL(libs[0])
    hip_ipc._DEFAULT_RUNTIME._configured_library = None
    hip_ipc.load_runtime()
    if mapped() != libs:
        raise RuntimeError(f"a second HIP runtime is mapped: {mapped()}")
    log(f"peer IPC over {libs[0]}")


def _agreed(error, group, npes) -> list[str]:
    """Every rank's error (None for none), so all ranks take the same branch before
    anything collective."""
    errors = [None] * npes
    dist.all_gather_object(errors, error, group=group)
    return [f"rank {r}: {e}" for r, e in enumerate(errors) if e is not None]


class Ml4Runner:
    def __init__(
        self, layers, rank: int, npes: int, group, max_ctx: int, widths, log=print
    ):
        self.rank, self.npes, self.group, self.log = rank, npes, group, log
        self.widths = tuple(widths)
        self.layers = list(layers)
        self.kinds = W.moe_kinds(self.layers)
        self.heads = self.layers[1].self_attn.num_local_heads
        # a fixed block-table stride covering the server's context, whole pages
        self.stride = math.ceil(max_ctx / PAGE)
        self.index_max_seq = self.stride * PAGE
        rope = next(
            lyr.self_attn
            for lyr in self.layers
            if getattr(lyr.self_attn, "has_rope", False)
        )
        cs = rope.rotary_emb.cos_sin_cache
        if cs.dim() != 2 or cs.shape[1] != 64 or cs.shape[0] < max_ctx:
            raise W.Ml4Unsupported(
                f"RoPE table {tuple(cs.shape)} for a {max_ctx}-token context"
            )
        cs = cs.float()
        self.cos, self.sin = cs[:, :32].contiguous(), cs[:, 32:].contiguous()
        error = None
        try:
            self.moe = [
                W.build_layer(self.layers[i], _variant(k), rank, npes)
                for i, k in zip(range(1, len(self.layers)), self.kinds)
            ]
            torch.cuda.synchronize()
        except Exception as why:  # noqa: BLE001 - every rank must learn of one's failure
            error = f"{type(why).__name__}: {why}"
        failed = _agreed(error, group, npes)
        if failed:
            raise RuntimeError(
                "Mistral Large 4 monokernel weight build failed: " + "; ".join(failed)
            )
        copies = sum(lw.copies_bytes for lw in self.moe)
        counts = ", ".join(
            f"{k} x{self.kinds.count(k)}" for k in sorted(set(self.kinds))
        )
        log(
            f"{len(self.moe)} launches a step ({counts}), "
            f"{copies / 2**30:.2f} GiB of copied weights a rank, "
            f"block-table stride {self.stride} ({self.index_max_seq} keys)"
        )
        self.pool_checked = False

    def check_pool(self, pool) -> None:
        """The KV pool the kernels read and write: 64-token pages for both caches, raw
        e4m3 [slots, 1, 576] latent rows. Host-only (no sync, safe during capture),
        once."""
        if self.pool_checked:
            return
        index_page = getattr(pool, "index_page_size", PAGE)
        if pool.page_size != PAGE or index_page != PAGE:
            raise RuntimeError(
                f"KV pool pages {pool.page_size} / {index_page}: the kernels need {PAGE}"
            )
        kv0 = pool.get_key_buffer(self.moe[0].layer_id)
        if (
            kv0.dtype not in (torch.float8_e4m3fn, torch.uint8)
            or kv0.shape[-1] != 576
            or not kv0.is_contiguous()
        ):
            raise RuntimeError(
                f"latent cache {kv0.dtype} {tuple(kv0.shape)}: the kernels read raw "
                "e4m3 [slots, 1, 576]"
            )
        self.pool_checked = True

    def setup(self) -> None:
        """Scratch, peer buffer, step counter and step tables. Needs no KV pool, so the
        spec runs it at build, before SGLang sizes the KV cache. Collective: every TP
        rank together."""
        from sgl_amd_mono.mistral_large4.gfx950.mono.common.runtime.peer_memory import (
            SymmetricPeerBuffer,
        )

        _bind_torch_hip(self.log)
        npes, heads = self.npes, self.heads
        self.build_kwargs = dict(
            heads=heads,
            npes=npes,
            topk=TOPK,
            launches_per_step=len(self.moe),
            index_max_seq=self.index_max_seq,
            index_request_width=1,
            index_page_size=PAGE,
            index_block_table_stride=self.stride,
            index_cache_dtype="fp8",
            expert_mxfp4=True,
            atom_experts=True,
            attention_weight="fp8_block128",
            kv_cache_layout="atom",
            kv_cache_dtype="fp8",
            native_fp4_mfma=True,
            rope_dtype="fp32",
            uv_scale_rows=128,
            separate_shared=True,
        )
        scratch_bytes, sym_bytes = {}, 0
        self.indices_offset, self.specs = {}, {}
        for rows in self.widths:
            sym = {}
            for kind in sorted(set(self.kinds)):
                nope, kv_share, with_indexer = W.KINDS[kind]
                v = _variant(kind)
                inter = v.geometry_config.ml4_tp_config(npes).inter
                # vLLM's DecodeConfig.indexer_cp_tp_sizes: the indexer's CP at TP4
                cp = with_indexer and npes in INDEXER_CP_TP_SIZES
                scr, sym_l = v.layout.layout(
                    rows,
                    heads,
                    npes,
                    TOPK,
                    with_indexer,
                    self.index_max_seq,
                    inter=inter,
                    native_fp4_mfma=True,
                    indexer_cp=cp,
                )
                self.specs[(rows, kind)] = (v, inter, with_indexer, cp)
                key = (nope, kv_share)
                scratch_bytes[key] = max(scratch_bytes.get(key, 0), scr["_bytes"])
                if kind == W.LayerKind.ROPE:
                    self.indices_offset[rows] = scr["indices"]
                for name, off in sym_l.items():
                    if name != "_bytes" and sym.setdefault(name, off) != off:
                        raise RuntimeError(
                            f"peer layouts disagree on {name} at {rows} rows"
                        )
                sym_bytes = max(sym_bytes, sym_l["_bytes"])
        self.fault_offset = -(-sym_bytes // FAULT_WORD_BYTES) * FAULT_WORD_BYTES
        dev = self.cos.device
        self.scratch = {
            k: torch.zeros(n, dtype=torch.uint8, device=dev)
            for k, n in scratch_bytes.items()
        }
        self.peers = SymmetricPeerBuffer(
            self.fault_offset + FAULT_WORD_BYTES,
            rank=self.rank,
            npes=npes,
            group=self.group,
        )
        fault = self.peers.storage[self.fault_offset : self.fault_offset + 4]
        self.fault_word = fault.view(torch.int32)
        self.step = torch.zeros(1, dtype=torch.int32, device=dev)
        width = max(self.widths)
        self.x = [
            torch.zeros(width, HIDDEN, dtype=torch.bfloat16, device=dev)
            for _ in range(2)
        ]
        self.positions = torch.zeros(width, dtype=torch.int64, device=dev)
        self.slots = torch.full((width,), -1, dtype=torch.int64, device=dev)
        self.indptr = torch.zeros(width + 1, dtype=torch.int32, device=dev)
        self.block_table = torch.zeros(
            width, self.stride, dtype=torch.int32, device=dev
        )
        self.launch = {}
        self.log(
            f"peer buffer {self.fault_offset + FAULT_WORD_BYTES} B, scratch "
            f"{sum(scratch_bytes.values())} B"
        )

    def width(self, bs: int):
        return next((w for w in self.widths if w >= bs), None)

    def launcher(self, rows: int, kind: str):
        key = (rows, kind)
        if key not in self.launch:
            v, inter, with_indexer, cp = self.specs[key]
            launch = v.op.build_ml4_monokernel(
                **self.build_kwargs,
                S=rows,
                inter=inter,
                output_heads=self.heads,
                with_indexer=with_indexer,
                indexer_cp=cp,
                shared_indices=kind == W.LayerKind.ROPE_SHARED,
                fault_offset=self.fault_offset,
            )
            self.launch[key] = _cache_compiled_launch(
                launch, disable_slp=self.npes == 4 and rows == 4
            )
        return self.launch[key]

    def compile_all(self) -> None:
        """Build launchers. The first warmup call supplies the runtime arguments."""
        for w in self.widths:
            for kind in sorted(set(self.kinds)):
                self.launcher(w, kind)

    def begin_step(self, positions, out_cache_loc, real_page_table, bs: int) -> int:
        """Fill the step tables for ``bs`` rows, padded to the launch width; returns
        the width."""
        w = self.width(bs)
        self.positions.zero_()
        self.positions[:bs] = positions[:bs]
        loc = out_cache_loc[:bs].long()
        self.slots.fill_(-1)
        # SGLang's pad slot 0 -> -1, which the kernels neither write nor attend
        self.slots[:bs] = torch.where(loc != 0, loc, torch.full_like(loc, -1))
        live = self.slots[:w] >= 0
        nkeys = torch.where(live, torch.clamp(self.positions[:w] + 1, max=TOPK), 0)
        self.indptr.zero_()
        self.indptr[1 : w + 1] = torch.cumsum(nkeys.to(torch.int32), 0)
        self.block_table.zero_()
        n = min(real_page_table.shape[1], self.stride)
        self.block_table[:bs, :n] = real_page_table[:bs, :n].to(torch.int32)
        return w

    def run_step(self, x_in: torch.Tensor, w: int, pool) -> torch.Tensor:
        """Every MoE layer in order, x alternating between two persistent buffers.
        Graph-capturable: no host sync, static shapes for a width. Returns
        [w, hidden]."""
        bs = x_in.shape[0]
        self.x[0][bs:w].zero_()
        self.x[0][:bs].copy_(x_in)
        for i in range(1, len(self.moe) + 1):
            self._launch(i, w, self.x[(i - 1) % 2], self.x[i % 2], pool)
        return self.x[len(self.moe) % 2][:w]

    def _launch(self, i: int, w: int, xi: torch.Tensor, xo: torch.Tensor, pool):
        lw = self.moe[i - 1]
        attn = lw.attn
        kv = pool.get_key_buffer(attn.kv_source_layer_id)
        nope, kv_share, _ = W.KINDS[lw.kind]
        if lw.kind == W.LayerKind.ROPE_SHARED:
            # the top-k the step's last fused-indexer launch left in the RoPE scratch
            scratch = self.scratch[(False, False)]
            index_arg = _ptr(scratch) + self.indices_offset[w]
        else:
            index_arg = _ptr(pool.get_index_k_with_scale_buffer(attn.layer_id))
        a = lw.args
        self.launcher(w, lw.kind)(
            _ptr(xi),
            _ptr(xo),
            _ptr(self.block_table),
            _ptr(self.positions),
            _ptr(self.slots),
            _ptr(self.indptr),
            _ptr(kv),
            _ptr(kv),
            index_arg,
            _ptr(self.cos),
            _ptr(self.sin),
            *(_ptr(a[name]) for name in _WEIGHT_ARGS),
            _ptr(self.scratch[(nope, kv_share)]),
            self.peers.local_address,
            _ptr(self.peers.addresses),
            _ptr(lw.params),
            _ptr(self.step),
            self.rank,
            i - 1,
            torch.cuda.current_stream(),
        )

    def end_step(self) -> None:
        """Advance the step. A set fault word traps the queue on the device (vLLM's
        fail-stop), so no token of a failed step is returned. No host sync."""
        self.step.add_(1)
        torch._assert_async(self.fault_word[0] == 0)
