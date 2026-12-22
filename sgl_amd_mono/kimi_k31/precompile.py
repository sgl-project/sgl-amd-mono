# SPDX-License-Identifier: Apache-2.0
"""Offline zero-GPU parallel CPU precompiler for Kimi-K3.1 wide monokernels.

Enumerates the deduplicated ``(kda_layer, dsa_post, dsa_pre)`` FlyDSL build
specs for Kimi-K3.1-Pro (93 layers: layer 0 dense, 68 KDA+MoE layers, 24 DSA
layers) and compiles them into ``FLYDSL_RUNTIME_CACHE_DIR`` using a pool of
spawned CPU-only worker processes (100% HIP/RCCL-safe when invoked from a live
GPU server via ``Wide.warmup()`` or ``Wide.hot_reload()``).

Example CLI usage::

    python -m sgl_amd_mono.kimi_k31.precompile \\
        --draft-lens 4,6 \\
        --buckets 32,64,128,256,384,448,480,512 \\
        --workers 64
"""

from __future__ import annotations

import argparse
import concurrent.futures
import inspect
import multiprocessing
import os
import time
from typing import Any, Sequence

# NOTE: Keep top-level imports strictly stdlib-only!
# Spawned worker processes import this module BEFORE ``_worker_init`` sets
# ``HIP_VISIBLE_DEVICES=""`` / ``ROCR_VISIBLE_DEVICES=""`` / ``ARCH=gfx950``.
# Importing torch, flydsl, or sgl_amd_mono.common.arch at module import time
# would defeat zero-GPU worker isolation.

_PASSTHROUGH_ENV_VARS = (
    "FLYDSL_COMPILE_OPT_LEVEL",
    "FLYDSL_COMPILE_BACKEND",
    "FLYDSL_COMPILE_LLVM_DIR",
    "FLYDSL_DEBUG_ENABLE_DEBUG_INFO",
    "FLYDSL_EXTRA_SOURCE_DIRS",
    "FLYDSL_KTRACE_ENABLE",
    "FLYDSL_KTRACE_BLOCKS",
    "FLYDSL_KTRACE_BUFFER_BYTES",
    "FLYDSL_RUNTIME_ENABLE_CACHE",
    "HSA_XNACK",
    "LLVM_GFX1250_ANY_XNACK_CODEGEN",
    "SGLANG_AMD_MONO_ROCM_LLVM",
    "SGLANG_AMD_MONO_ROCM_LLVM_OPT",
    "SGLANG_AMD_MONO_ROCM_LLVM_SCOPE",
    "SGLANG_AMD_MONO_NO_XCNT",
    "SGLANG_AMD_MONO_BLOCKS",
    "SGLANG_AMD_MONO_FAULT_INJECT",
    "SGLANG_AMD_MONO_FAST_CACHE",
)

# Default Kimi-K3.1-Pro DFlash2 auxiliary hidden-state capture layers.
DEFAULT_CAPTURE_LAYERS: tuple[int, ...] = (7, 23, 51, 67, 83, 91)


def default_compile_workers(num_specs: int | None = None) -> int:
    """Default parallel CPU worker count for FlyDSL compilation."""
    raw = os.environ.get("SGLANG_AMD_MONO_COMPILE_WORKERS")
    if raw is not None and raw.strip() != "":
        workers = max(0, int(raw))
    else:
        workers = min(64, max(1, (os.cpu_count() or 8) // 2))
    if num_specs is not None and workers > 0:
        return max(1, min(workers, max(1, num_specs)))
    return workers


def _freeze_value(v: Any) -> Any:
    if isinstance(v, dict):
        return tuple(sorted((k, _freeze_value(val)) for k, val in v.items()))
    if isinstance(v, (list, tuple)):
        return tuple(_freeze_value(x) for x in v)
    return v


def spec_key(spec: tuple[str, dict[str, Any]]) -> tuple[str, Any]:
    """Canonical hashable key for deduplicating ``(kind, kwargs)`` build specs."""
    kind, kw = spec
    return (kind, _freeze_value(kw))


def deduplicate_specs(
    specs: Sequence[tuple[str, dict[str, Any]]],
) -> list[tuple[str, dict[str, Any]]]:
    """Return unique specs in deterministic first-seen order."""
    seen: set[tuple[str, Any]] = set()
    out: list[tuple[str, dict[str, Any]]] = []
    for spec in specs:
        k = spec_key(spec)
        if k not in seen:
            seen.add(k)
            out.append(spec)
    return out


def _worker_init(
    arch: str,
    cache_dir: str,
    extra_env: dict[str, str],
) -> None:
    """Configure a freshly spawned CPU worker before any torch/flydsl import."""
    os.environ["HIP_VISIBLE_DEVICES"] = ""
    os.environ["ROCR_VISIBLE_DEVICES"] = ""
    os.environ["ARCH"] = arch
    os.environ["FLYDSL_GPU_ARCH"] = arch
    os.environ["SGLANG_AMD_MONO_ARCH"] = arch
    if cache_dir:
        os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = cache_dir
    for k, v in extra_env.items():
        os.environ[k] = v
    llvm_dir = os.environ.get("SGLANG_AMD_MONO_ROCM_LLVM")
    if llvm_dir:
        from sgl_amd_mono.common import rocm_codegen

        rocm_codegen.install(llvm_dir)


def _build_launcher_from_spec(spec: tuple[str, dict[str, Any]]):
    """Instantiate the FlyDSL ``@flyc.jit`` launcher for one build spec."""
    from sgl_amd_mono.kimi_k31.gfx950.chain import Gemm

    kind, kw = spec
    if kind == "kda_layer":
        from sgl_amd_mono.kimi_k31.gfx950 import layer as lay

        params = dict(kw)
        cfg_key = params.pop("cfg_key")
        cfg = lay.LayerCfg(*(Gemm(*g) for g in cfg_key))
        m = params.pop("m")
        L = params.pop("L")
        nf = params.pop("nf")
        launch, _ = lay.kda_layer(m, cfg, L, nf, **params)
        return launch
    if kind == "dsa_post":
        from sgl_amd_mono.kimi_k31.gfx950 import dsa_post as dp

        params = dict(kw)
        m = params.pop("m")
        go = Gemm(*params.pop("go_key"))
        gf = Gemm(*params.pop("gf_key"))
        gs = Gemm(*params.pop("gs_key"))
        nf = params.pop("nf")
        launch, _ = dp.dsa_post(m, go, gf, gs, nf, **params)
        return launch
    if kind == "dsa_pre":
        from sgl_amd_mono.kimi_k31.gfx950 import dsa_pre as dpr

        params = dict(kw)
        m = params.pop("m")
        gu = Gemm(*params.pop("gu_key"))
        gs1 = Gemm(*params.pop("gs1_key"))
        nin = params.pop("nin")
        launch, _ = dpr.dsa_pre(m, gu, gs1, nin, **params)
        return launch
    raise ValueError(f"Unknown monokernel spec kind: {kind!r}")


def _compile_one_spec(spec: tuple[str, dict[str, Any]]) -> tuple[bool, float, str]:
    """Compile a single spec via ``JitFunction._compile_only`` into disk cache.

    Returns ``(compiled_miss, elapsed_s, label)``.
    """
    import flydsl.expr as fx

    t0 = time.perf_counter()
    launch = _build_launcher_from_spec(spec)
    info_before = launch.cache_info()
    misses_before = info_before.misses if info_before is not None else 0

    sig = inspect.signature(launch.func)
    n_scalars = len(sig.parameters) - 1  # trailing param is stream: fx.Stream
    dummy_args = [0] * n_scalars + [fx.Stream(None)]
    launch._compile_only(*dummy_args)

    info_after = launch.cache_info()
    if info_after is not None:
        compiled = (info_after.misses - misses_before) > 0
    else:
        compiled = True
    elapsed = time.perf_counter() - t0
    kind, kw = spec
    label = f"{kind}(m={kw.get('m')})"
    return compiled, elapsed, label


def _probe_fast_cache_hits(
    unique: Sequence[tuple[str, dict[str, Any]]],
    *,
    arch: str,
    cache_dir: str,
) -> tuple[list[tuple[str, dict[str, Any]]], list[tuple[str, dict[str, Any]]]]:
    """Partition ``unique`` into ``(cached_hits, misses)`` via ``_mono_index``.

    Avoids spawning CPU worker processes for specs whose ``.ref`` + ``.pkl`` are
    already warm on disk. Conservatively treats all specs as misses if fast-cache
    is disabled, if the active backend targets another arch, or if external LLVM
    configuration has not been installed in this process.
    """
    if (
        os.environ.get("SGLANG_AMD_MONO_FAST_CACHE", "1") == "0"
        or os.environ.get("FLYDSL_RUNTIME_ENABLE_CACHE", "1") == "0"
    ):
        return [], list(unique)
    llvm_dir = os.environ.get("SGLANG_AMD_MONO_ROCM_LLVM", "")
    if llvm_dir and os.environ.get("FLYDSL_COMPILE_LLVM_DIR", "") != llvm_dir:
        return [], list(unique)
    try:
        from flydsl.compiler.backends import get_backend
        from sgl_amd_mono.common import fast_cache

        if get_backend().target.arch != arch:
            return [], list(unique)
    except Exception:
        return [], list(unique)

    cached: list[tuple[str, dict[str, Any]]] = []
    misses: list[tuple[str, dict[str, Any]]] = []
    probe_cache_dir = cache_dir if cache_dir else None
    for spec in unique:
        launch = _build_launcher_from_spec(spec)
        if fast_cache.probe_launcher(launch, cache_dir=probe_cache_dir):
            cached.append(spec)
        else:
            misses.append(spec)
    return cached, misses


def _compile_stats(
    *, total, compiled=0, cached=0, index_hits=0, elapsed_s=0.0, workers=0
):
    """Preserve the aggregate cache count and distinguish hits requiring a worker."""
    return dict(
        total=total,
        compiled=compiled,
        cached=cached,
        index_hits=index_hits,
        worker_hits=cached - index_hits,
        elapsed_s=elapsed_s,
        workers=workers,
    )


def compile_specs_parallel(
    specs: Sequence[tuple[str, dict[str, Any]]],
    *,
    workers: int | None = None,
    arch: str | None = None,
    cache_dir: str | None = None,
    force_spawn: bool = True,
    verbose: bool = False,
) -> dict[str, Any]:
    """Compile deduplicated monokernel specs in parallel on CPU using spawn workers.

    Safe to call after HIP/RCCL initialization because every worker is created
    with ``multiprocessing.get_context("spawn")`` and isolates itself from GPUs
    before importing FlyDSL.
    """
    unique = deduplicate_specs(specs)
    total = len(unique)
    t0 = time.perf_counter()
    if total == 0:
        return _compile_stats(total=0)

    resolved_arch = (
        arch
        or os.environ.get("SGLANG_AMD_MONO_ARCH")
        or os.environ.get("ARCH")
        or os.environ.get("FLYDSL_GPU_ARCH")
        or "gfx950"
    ).split(":")[0]
    resolved_cache_dir = (
        cache_dir
        if cache_dir is not None
        else os.environ.get("FLYDSL_RUNTIME_CACHE_DIR", "")
    )
    extra_env = {
        k: os.environ[k] for k in _PASSTHROUGH_ENV_VARS if k in os.environ
    }

    if workers is None:
        max_workers = default_compile_workers(total)
    else:
        max_workers = max(1, min(int(workers), total))
    if max_workers == 0:
        return _compile_stats(total=total)

    fast_hits, pending = _probe_fast_cache_hits(
        unique, arch=resolved_arch, cache_dir=resolved_cache_dir
    )
    n_compiled = 0
    n_cached = len(fast_hits)
    done = n_cached
    if verbose and fast_hits:
        for idx, (kind, kw) in enumerate(fast_hits, 1):
            print(
                f"  [{idx:3d}/{total}] HIT  {kind}(m={kw.get('m')}) (fast-index)",
                flush=True,
            )

    if not pending:
        elapsed = time.perf_counter() - t0
        return _compile_stats(
            total=total,
            cached=n_cached,
            index_hits=len(fast_hits),
            elapsed_s=elapsed,
        )

    eff_workers = max(1, min(max_workers, len(pending)))

    if eff_workers == 1 and not force_spawn:
        # Pure-CPU single-worker CLI path (avoids spawn startup overhead when
        # caller explicitly requested --workers 1 from an offline CPU process).
        _worker_init(resolved_arch, resolved_cache_dir, extra_env)
        for spec in pending:
            was_miss, dt, label = _compile_one_spec(spec)
            done += 1
            if was_miss:
                n_compiled += 1
            else:
                n_cached += 1
            if verbose:
                tag = "MISS" if was_miss else "HIT "
                print(
                    f"  [{done:3d}/{total}] {tag} {label} ({dt:.2f}s)",
                    flush=True,
                )
    else:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=eff_workers,
            mp_context=ctx,
            initializer=_worker_init,
            initargs=(resolved_arch, resolved_cache_dir, extra_env),
        ) as pool:
            futures = [pool.submit(_compile_one_spec, spec) for spec in pending]
            for fut in concurrent.futures.as_completed(futures):
                was_miss, dt, label = fut.result()
                done += 1
                if was_miss:
                    n_compiled += 1
                else:
                    n_cached += 1
                if verbose:
                    tag = "MISS" if was_miss else "HIT "
                    print(
                        f"  [{done:3d}/{total}] {tag} {label} ({dt:.2f}s)",
                        flush=True,
                    )

    elapsed = time.perf_counter() - t0
    return _compile_stats(
        total=total,
        compiled=n_compiled,
        cached=n_cached,
        index_hits=len(fast_hits),
        elapsed_s=elapsed,
        workers=eff_workers,
    )


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def resolve_bucket_rows(
    draft_lens: Sequence[int],
    *,
    buckets_8tok: Sequence[int] | None = None,
    raw_rows: Sequence[int] | None = None,
) -> list[tuple[int, int]]:
    """Resolve ``(L, b)`` pairs for Kimi-K3.1 wide precompilation.

    - ``buckets_8tok`` uses the same 8-token row convention as
      ``SGLANG_AMD_MONO_K31_WIDE_BUCKETS`` (e.g. ``512`` -> ``r = 64`` requests,
      giving ``b = 64 * 6 = 384`` rows at ``L = 6`` and ``256`` at ``L = 4``).
    - ``raw_rows`` directly specifies row counts ``b`` (must satisfy
      ``b % L == 0`` and ``b // L in REQ_BUCKETS``).
    """
    from sgl_amd_mono.kimi_k31 import wide

    pairs: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()

    for L in draft_lens:
        if L not in wide.SUPPORTED_L:
            raise ValueError(
                f"Unsupported draft length L={L}; expected one of {wide.SUPPORTED_L}"
            )
        if raw_rows is not None:
            for b in raw_rows:
                if b <= wide.NARROW or b > wide.MAX_WIDE_ROWS:
                    continue
                if b % L != 0 or (b // L) not in wide.REQ_BUCKETS:
                    raise ValueError(
                        f"Raw row count b={b} is not L * r for L={L} and r in REQ_BUCKETS"
                    )
                if (L, b) not in seen:
                    seen.add((L, b))
                    pairs.append((L, b))
        else:
            if buckets_8tok is None:
                reqs = wide.REQ_BUCKETS
            else:
                reqs = []
                for val in buckets_8tok:
                    if val <= 0 or val % 8 != 0 or (val // 8) not in wide.REQ_BUCKETS:
                        raise ValueError(
                            f"Bucket {val} is not 8 * r for any supported request bucket r in {list(wide.REQ_BUCKETS)}"
                        )
                    reqs.append(val // 8)
                reqs = tuple(sorted(set(reqs)))
            for r in reqs:
                b = L * r
                if wide.NARROW < b <= wide.MAX_WIDE_ROWS and (L, b) not in seen:
                    seen.add((L, b))
                    pairs.append((L, b))
    return pairs


def kimi_k31_specs(
    *,
    draft_lens: Sequence[int] = (4, 6),
    buckets_8tok: Sequence[int] | None = None,
    raw_rows: Sequence[int] | None = None,
    opt: int | None = None,
    sort: str = "auto",
    state_bf16: bool = False,
    ring: bool = True,
    write_logits: bool = False,
    ip_fmt: int | None = None,
    ip_split: bool = False,
    o_fmt: int | None = None,
    up_norm: bool = True,
    has_front_rows: bool = True,
    eps: float = 1e-5,
    eps_n: float = 1e-5,
    captures: Sequence[int] = DEFAULT_CAPTURE_LAYERS,
    capture_stream: str = "attn_res",
    enable_dsa_post: bool = True,
    enable_dsa_pre: bool = True,
    num_layers: int = 93,
    attn_res_block_size: int = 12,
    nbk: int = 8,
) -> list[tuple[str, dict[str, Any]]]:
    """Enumerate all unique Kimi-K3.1-Pro wide build specs across ``(L, b)`` pairs.

    Matches the exact 93-layer (layer 0 dense + 68 KDA MoE + 24 DSA MoE)
    production topology and ``Wide._bucket_sizes`` / ``Wide.warmup`` /
    ``Wide.backbone`` variant parameters (including ``half_bytes``,
    ``gram_cached``, ``write_logits``, ``sort``, ``opt``, and optional
    DFlash2/DSpark capture variants).
    """
    from sgl_amd_mono.kimi_k3.gfx950.stages import wfmt
    from sgl_amd_mono.kimi_k31 import wide
    from sgl_amd_mono.kimi_k31.gfx950 import dsa_post as dp
    from sgl_amd_mono.kimi_k31.gfx950 import dsa_pre as dpr
    from sgl_amd_mono.kimi_k31.gfx950 import layer as lay
    from sgl_amd_mono.kimi_k31.gfx950.chain import Gemm
    from sgl_amd_mono.kimi_k31.opt import OPT_GRAM_CACHE

    opt_val = wide._layer_opt() if opt is None else int(opt)
    ip_fmt_val = wfmt.BF16 if ip_fmt is None else ip_fmt
    o_fmt_val = wfmt.BF16 if o_fmt is None else o_fmt
    gc_on = bool(opt_val & OPT_GRAM_CACHE)
    capture_set = set(captures or ())

    # Kimi-K3.1-Pro 93-layer layout (0-indexed 0..92):
    # - layer 0: dense MLP + KDA (not in wide)
    # - 68 KDA+MoE layers: 1..90 excluding {3, 7, 11, ..., 87}
    # - 24 DSA+MoE layers: {3, 7, 11, ..., 87, 91, 92}
    dsa_layers = [i for i in range(3, num_layers - 2, 4)] + [
        num_layers - 2,
        num_layers - 1,
    ]
    dsa_set = set(dsa_layers)
    kda_layers = [i for i in range(1, num_layers) if i not in dsa_set]
    dsa_pre_layers = list(dsa_layers) if (enable_dsa_post and enable_dsa_pre) else []
    dsa_pre_set = set(dsa_pre_layers)
    n_kda = len(kda_layers)
    n_dsa = len(dsa_layers) if enable_dsa_post else 0
    n_dsa_pre = len(dsa_pre_layers)

    pairs = resolve_bucket_rows(
        draft_lens, buckets_8tok=buckets_8tok, raw_rows=raw_rows
    )

    specs: list[tuple[str, dict[str, Any]]] = []
    for L, b in pairs:
        cfg = lay.LayerCfg(
            *(
                Gemm(*(int(v) for v in c.split(":")))
                for c in wide.cfg_rows(b, L, opt_val)
            )
        )
        cfg_key = cfg.key()
        gs1 = dpr.s1_cfg(b)
        if sort == "auto":
            sort_kind = wide._launch_sort(b)
        elif sort == "none":
            sort_kind = None
        else:
            sort_kind = sort

        # Match Wide._bucket_sizes(b, L) exactly for half_bytes!
        from sgl_amd_mono.kimi_k31.opt import OPT_IP_DIRECT

        half = 0
        tmode_kda = lay.tail_groups(b, cfg, wide.NF, sort_kind, opt_val)
        ip_direct = bool(opt_val & OPT_IP_DIRECT and 128 % cfg.inp.bn == 0)
        for i in kda_layers:
            nvb = _cdiv(i, attn_res_block_size)
            write = (i % attn_res_block_size) == 0
            nvb_a, nvb_m = nvb, nvb + int(write)
            for cap in (False, "attn_res", "prefix"):
                pl = lay.plan(
                    b,
                    cfg,
                    L,
                    nvb_a=nvb_a,
                    nvb_m=nvb_m,
                    nf=wide.NF,
                    capture=cap,
                    timeline=False,
                    gram_cache=gc_on,
                    tail_groups=tmode_kda,
                    ip_direct=ip_direct,
                )[0]
                half = max(half, pl.peer_offsets[1])

        half_dsa = 0
        if enable_dsa_post:
            tmode_dsa = dp.tail_groups(
                b, cfg.front, cfg.sdown, wide.NF, sort_kind, opt_val
            )
            for i in dsa_layers:
                nvb = _cdiv(i, attn_res_block_size)
                pl = dp.plan(
                    b,
                    cfg.oproj,
                    cfg.front,
                    cfg.sdown,
                    wide.NF,
                    nvb,
                    False,
                    nbk=nbk,
                    gram_cache=gc_on,
                    tail_groups=tmode_dsa,
                )[0]
                half_dsa = max(half_dsa, pl.peer_offsets[1])

        half_dsa_pre = 0
        if dsa_pre_layers:
            for i in dsa_pre_layers:
                nvb = _cdiv(i, attn_res_block_size)
                pl = dpr.plan(
                    b,
                    cfg.up,
                    gs1,
                    dpr.S1_NIN,
                    nvb,
                    False,
                    nbk=nbk,
                    gram_cache=gc_on,
                )
                half_dsa_pre = max(half_dsa_pre, pl.peer_offsets[1])

        # ---- KDA layer variants (matching Wide.warmup + Wide.backbone)
        gc_kda = 0
        for i in kda_layers:
            nvb = _cdiv(i, attn_res_block_size)
            write = (i % attn_res_block_size) == 0
            nvb_a, nvb_m = nvb, nvb + int(write)
            t1 = i > 1
            gram = None
            if gc_on:
                nc_a = min(gc_kda, nvb_a)
                gc_kda = max(gc_kda, nvb_a + int(write))
                gram = (nc_a, min(gc_kda, nvb_m))
                gc_kda = max(gc_kda, nvb_m)

            cap_modes = [False]
            if (i - 1) in capture_set:
                cap_modes.append(capture_stream)
            for cap in cap_modes:
                specs.append(
                    (
                        "kda_layer",
                        dict(
                            m=b,
                            cfg_key=cfg_key,
                            L=L,
                            nf=wide.NF,
                            nvb_a=nvb_a,
                            nvb_m=nvb_m,
                            write_a=write,
                            nbk=nbk,
                            launches=n_kda,
                            eps=eps,
                            eps_n=eps_n,
                            capture=cap,
                            t1=t1,
                            restart=write,
                            half_bytes=half,
                            front_rows=has_front_rows,
                            up_norm=bool(up_norm and t1),
                            sort=sort_kind,
                            ip_fmt=ip_fmt_val,
                            ip_split=ip_split,
                            o_fmt=o_fmt_val,
                            state_bf16=state_bf16,
                            ring=ring,
                            opt=opt_val,
                            timeline=False,
                            gram_cached=gram,
                            write_logits=bool(write_logits),
                        ),
                    )
                )

        # ---- DSA post variants
        if enable_dsa_post:
            gc_dsa = 0
            for i in dsa_layers:
                nvb = _cdiv(i, attn_res_block_size)
                pre_ld = dp.SL if i in dsa_pre_set else dp.H
                gc_val = min(gc_dsa, nvb) if gc_on else None
                gc_dsa = max(gc_dsa, nvb)
                specs.append(
                    (
                        "dsa_post",
                        dict(
                            m=b,
                            go_key=cfg.oproj.key(),
                            gf_key=cfg.front.key(),
                            gs_key=cfg.sdown.key(),
                            nf=wide.NF,
                            nvb_m=nvb,
                            nbk=nbk,
                            launches=n_dsa,
                            eps=eps,
                            half_bytes=half_dsa,
                            front_rows=has_front_rows,
                            sort=sort_kind,
                            o_fmt=o_fmt_val,
                            opt=opt_val,
                            timeline=False,
                            gram_cached=gc_val,
                            pre_ld=pre_ld,
                            write_logits=bool(write_logits),
                        ),
                    )
                )

        # ---- DSA pre variants
        if dsa_pre_layers:
            gc_dp = 0
            for i in dsa_pre_layers:
                nvb = _cdiv(i, attn_res_block_size)
                gc_val = min(gc_dp, nvb) if gc_on else None
                gc_dp = max(gc_dp, nvb)
                cap_modes = [False]
                if (i - 1) in capture_set:
                    cap_modes.append(capture_stream)
                for cap in cap_modes:
                    specs.append(
                        (
                            "dsa_pre",
                            dict(
                                m=b,
                                gu_key=cfg.up.key(),
                                gs1_key=gs1.key(),
                                nin=dpr.S1_NIN,
                                nvb_a=nvb,
                                nbk=nbk,
                                launches=n_dsa_pre,
                                eps=eps,
                                eps_n=eps_n,
                                capture=cap,
                                half_bytes=half_dsa_pre,
                                timeline=False,
                                up_norm=up_norm,
                                opt=opt_val,
                                gram_cached=gc_val,
                            ),
                        )
                    )

    return deduplicate_specs(specs)


def _parse_int_list(raw: str | None) -> list[int] | None:
    if raw is None or raw.strip() == "":
        return None
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m sgl_amd_mono.kimi_k31.precompile",
        description=(
            "Zero-GPU offline parallel CPU precompiler for Kimi-K3.1-Pro wide "
            "monokernels (kda_layer, dsa_post, dsa_pre)."
        ),
    )
    parser.add_argument(
        "--draft-lens",
        default="4,6",
        help="Comma-separated draft token lengths L (default: 4,6).",
    )
    parser.add_argument(
        "--buckets",
        default=None,
        help=(
            "Comma-separated 8-token bucket sizes matching SGLANG_AMD_MONO_K31_WIDE_BUCKETS "
            "(e.g. 32,64,128,256,384,448,480,512; 512 -> bs=64 -> M=384 at L=6). "
            "Defaults to all supported REQ_BUCKETS."
        ),
    )
    parser.add_argument(
        "--rows",
        default=None,
        help="Optional comma-separated raw row counts M (overrides --buckets).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of parallel CPU worker processes (default: min(64, nproc//2)).",
    )
    parser.add_argument(
        "--state-bf16",
        action="store_true",
        default=False,
        help="Build KDA layers for bf16 recurrent state (default: fp32).",
    )
    parser.add_argument(
        "--write-logits",
        action="store_true",
        default=False,
        help="Build kernels with write_logits=True (default: False for launch top-k).",
    )
    parser.add_argument(
        "--no-ring",
        action="store_true",
        default=False,
        help="Build non-ReplaySSM per-token snapshot KDA variants.",
    )
    parser.add_argument(
        "--no-front-rows",
        action="store_true",
        default=False,
        help="Build contiguous wf variants (front_rows=False) instead of merged front.",
    )
    parser.add_argument(
        "--opt",
        type=int,
        default=None,
        help="Wide opt bitmask (default: SGLANG_AMD_MONO_K31_WIDE_OPT or 16255).",
    )
    parser.add_argument(
        "--sort",
        choices=("auto", "aux16", "sgl", "none"),
        default="auto",
        help="Presort kind (default: auto, matching Wide._launch_sort).",
    )
    parser.add_argument(
        "--captures",
        default=",".join(map(str, DEFAULT_CAPTURE_LAYERS)),
        help="Comma-separated captured layer IDs (default: 7,23,51,67,83,91).",
    )
    parser.add_argument(
        "--no-captures",
        action="store_true",
        default=False,
        help="Skip DFlash2/DSpark capture variants.",
    )
    parser.add_argument(
        "--capture-stream",
        choices=("attn_res", "prefix"),
        default="attn_res",
        help="Auxiliary capture stream kind (default: attn_res).",
    )
    parser.add_argument(
        "--arch",
        default=None,
        help="Target AMDGPU architecture (default: gfx950).",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Override FLYDSL_RUNTIME_CACHE_DIR.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Enumerate and print spec counts without compiling.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Print per-spec hit/miss status and elapsed time.",
    )
    args = parser.parse_args(argv)

    # Isolate the CLI process itself from GPUs before importing sgl_amd_mono/flydsl.
    arch = (
        args.arch
        or os.environ.get("SGLANG_AMD_MONO_ARCH")
        or os.environ.get("ARCH")
        or os.environ.get("FLYDSL_GPU_ARCH")
        or "gfx950"
    ).split(":")[0]
    os.environ["HIP_VISIBLE_DEVICES"] = ""
    os.environ["ROCR_VISIBLE_DEVICES"] = ""
    os.environ["ARCH"] = arch
    os.environ["FLYDSL_GPU_ARCH"] = arch
    os.environ["SGLANG_AMD_MONO_ARCH"] = arch
    if args.cache_dir:
        os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = args.cache_dir
    llvm_dir = os.environ.get("SGLANG_AMD_MONO_ROCM_LLVM")
    if llvm_dir:
        from sgl_amd_mono.common import rocm_codegen

        rocm_codegen.install(llvm_dir)

    draft_lens = _parse_int_list(args.draft_lens) or [4, 6]
    buckets_8tok = _parse_int_list(args.buckets)
    raw_rows = _parse_int_list(args.rows)
    captures = () if args.no_captures else (_parse_int_list(args.captures) or [])

    specs = kimi_k31_specs(
        draft_lens=draft_lens,
        buckets_8tok=buckets_8tok,
        raw_rows=raw_rows,
        opt=args.opt,
        sort=args.sort,
        state_bf16=args.state_bf16,
        ring=not args.no_ring,
        write_logits=args.write_logits,
        has_front_rows=not args.no_front_rows,
        captures=captures,
        capture_stream=args.capture_stream,
    )

    by_kind: dict[str, int] = {}
    for kind, _ in specs:
        by_kind[kind] = by_kind.get(kind, 0) + 1
    breakdown = ", ".join(f"{k}={v}" for k, v in sorted(by_kind.items()))
    pairs = resolve_bucket_rows(
        draft_lens, buckets_8tok=buckets_8tok, raw_rows=raw_rows
    )
    cache_dir_display = os.environ.get(
        "FLYDSL_RUNTIME_CACHE_DIR", "~/.flydsl/cache"
    )
    print(
        f"[k31 precompile] arch={arch} cache_dir={cache_dir_display} "
        f"pairs={pairs} specs={len(specs)} ({breakdown})",
        flush=True,
    )
    if args.dry_run:
        return 0

    stats = compile_specs_parallel(
        specs,
        workers=args.workers,
        arch=arch,
        cache_dir=args.cache_dir,
        force_spawn=(args.workers != 1),
        verbose=args.verbose,
    )
    print(
        f"[k31 precompile] done: {stats['total']} unique specs "
        f"({stats['compiled']} compiled, {stats['cached']} cached) "
        f"in {stats['elapsed_s']:.2f}s with {stats['workers']} worker(s) "
        f"({stats['index_hits']} fast-index hits, {stats['worker_hits']} worker hits)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
