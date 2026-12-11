# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for ``sgl_amd_mono.common.fast_cache``."""

import os
from pathlib import Path
from unittest import mock

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr.typing import Int32

from sgl_amd_mono.common import fast_cache


def _make_trivial_launcher(keyed: tuple[tuple[str, object], ...], *, kind: str = "unit:noop"):
    @flyc.kernel
    def noop_k(x: Int32):
        _ = keyed
        _ = x

    @flyc.jit
    def launch(x: Int32, stream: fx.Stream = fx.Stream(None)):
        noop_k(x).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    fast_cache.attach(launch, kind=kind, keyed=keyed)
    return launch


def test_fast_cache_hit_skips_trace_and_matches_artifact_key(tmp_path: Path, monkeypatch):
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    cache_dir = tmp_path / "fly_cache"
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "1")
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    monkeypatch.setenv("SGLANG_AMD_MONO_FAST_CACHE", "1")
    fast_cache.clear_memory_cache()

    keyed = (("m", 64), ("sources", "digest_v1"))

    # 1) Cold compile populates both .pkl and _mono_index/*.ref
    l1 = _make_trivial_launcher(keyed)
    assert not fast_cache.probe_launcher(l1, cache_dir=str(cache_dir))
    cf1 = flyc.compile(l1, 0, fx.Stream(None))
    assert cf1 is not None
    assert l1._last_compiled is not None
    art_key_cold = l1._last_compiled[0]

    refs = list((cache_dir / "_mono_index").glob("*.ref"))
    assert len(refs) == 1
    assert fast_cache.probe_launcher(l1, cache_dir=str(cache_dir))

    # 2) Fresh launcher in same cache dir hits fast_cache WITHOUT calling _trace
    fast_cache.clear_memory_cache()
    l2 = _make_trivial_launcher(keyed)
    assert fast_cache.probe_launcher(l2, cache_dir=str(cache_dir))
    with mock.patch.object(
        l2, "_trace", side_effect=AssertionError("_trace must be bypassed on fast-cache hit")
    ):
        cf2 = flyc.compile(l2, 0, fx.Stream(None))
    assert cf2 is not None
    assert l2._last_compiled is not None
    assert l2._last_compiled[0] == art_key_cold

    # 3) Baseline (SGLANG_AMD_MONO_FAST_CACHE=0) produces the exact same artifact key
    monkeypatch.setenv("SGLANG_AMD_MONO_FAST_CACHE", "0")
    l3 = _make_trivial_launcher(keyed)
    assert not fast_cache.probe_launcher(l3, cache_dir=str(cache_dir))
    cf3 = flyc.compile(l3, 0, fx.Stream(None))
    assert cf3 is not None
    assert l3._last_compiled[0] == art_key_cold


def test_fast_cache_invalidates_on_sources_change_and_recovers_missing_pkl(
    tmp_path: Path, monkeypatch
):
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    cache_dir = tmp_path / "fly_cache"
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "1")
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    monkeypatch.setenv("SGLANG_AMD_MONO_FAST_CACHE", "1")
    fast_cache.clear_memory_cache()

    keyed_v1 = (("m", 64), ("sources", "digest_v1"))
    keyed_v2 = (("m", 64), ("sources", "digest_v2"))

    l1 = _make_trivial_launcher(keyed_v1)
    flyc.compile(l1, 0, fx.Stream(None))
    assert fast_cache.probe_launcher(l1, cache_dir=str(cache_dir))

    # Edited SOURCES digest -> guaranteed miss (hot-reload safety)
    l_v2 = _make_trivial_launcher(keyed_v2)
    assert not fast_cache.probe_launcher(l_v2, cache_dir=str(cache_dir))

    # Deleted .pkl -> probe returns False, compile falls back and rebuilds cleanly
    pkls = list((cache_dir / "launch").glob("*.pkl"))
    assert len(pkls) == 1
    pkls[0].unlink()
    fast_cache.clear_memory_cache()
    assert not fast_cache.probe_launcher(l1, cache_dir=str(cache_dir))

    l_recover = _make_trivial_launcher(keyed_v1)
    cf = flyc.compile(l_recover, 0, fx.Stream(None))
    assert cf is not None
    assert fast_cache.probe_launcher(l_recover, cache_dir=str(cache_dir))

    # Corrupt .ref -> graceful fallback and atomic overwrite
    for ref in (cache_dir / "_mono_index").glob("*.ref"):
        ref.write_text("{corrupt json", encoding="utf-8")
    fast_cache.clear_memory_cache()
    assert not fast_cache.probe_launcher(l_recover, cache_dir=str(cache_dir))
    l_corrupt = _make_trivial_launcher(keyed_v1)
    cf2 = flyc.compile(l_corrupt, 0, fx.Stream(None))
    assert cf2 is not None
    assert fast_cache.probe_launcher(l_corrupt, cache_dir=str(cache_dir))


def test_kimi_k31_gfx950_builders_attach_fast_cache():
    """Every Kimi-K3.1 gfx950 launcher module must call ``fast_cache.attach``."""
    base = Path(fast_cache.__file__).resolve().parents[1] / "kimi_k31" / "gfx950"
    for name in ("layer.py", "dsa_post.py", "dsa_pre.py", "pre_attn.py", "chain.py"):
        text = (base / name).read_text(encoding="utf-8")
        assert "fast_cache.attach(" in text, f"{name} missing fast_cache.attach(...)"


def test_fast_cache_unifies_cpu_precompile_and_gpu_scheduler_env(
    tmp_path: Path, monkeypatch
):
    """CPU precompile workers export SGLANG_AMD_MONO_ARCH=<target.arch> (and may
    set default SGLANG_AMD_MONO_BLOCKS=256 on gfx950), whereas GPU scheduler
    ranks leave both unset and auto-detect the device. Both must produce the
    exact same fast_key while still invalidating on any mismatched override or
    codegen env change."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    cache_dir = tmp_path / "fly_cache"
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "1")
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    monkeypatch.setenv("SGLANG_AMD_MONO_FAST_CACHE", "1")
    monkeypatch.setenv("SGLANG_AMD_MONO_ARCH", "gfx950")
    monkeypatch.setenv("SGLANG_AMD_MONO_BLOCKS", "256")
    fast_cache.clear_memory_cache()

    keyed = (("m", 64), ("sources", "digest_unify"))

    # 1) Simulate CPU precompile worker compiling with SGLANG_AMD_MONO_ARCH=gfx950
    l_cpu = _make_trivial_launcher(keyed)
    flyc.compile(l_cpu, 0, fx.Stream(None))
    art_key_cpu = l_cpu._last_compiled[0]
    assert len(list((cache_dir / "_mono_index").glob("*.ref"))) == 1

    # 2) Simulate GPU scheduler rank (SGLANG_AMD_MONO_ARCH / BLOCKS unset) -> MUST hit!
    monkeypatch.delenv("SGLANG_AMD_MONO_ARCH", raising=False)
    monkeypatch.delenv("SGLANG_AMD_MONO_BLOCKS", raising=False)
    fast_cache.clear_memory_cache()

    l_gpu = _make_trivial_launcher(keyed)
    assert fast_cache.probe_launcher(l_gpu, cache_dir=str(cache_dir))
    with mock.patch.object(
        l_gpu, "_trace", side_effect=AssertionError("GPU rank must hit CPU .ref without tracing")
    ):
        flyc.compile(l_gpu, 0, fx.Stream(None))
    assert l_gpu._last_compiled[0] == art_key_cpu
    # Still only 1 .ref file (no duplicate written)
    assert len(list((cache_dir / "_mono_index").glob("*.ref"))) == 1

    # 3) Explicit target feature suffix (gfx950:sramecc+:xnack-) also normalizes to gfx950
    monkeypatch.setenv("SGLANG_AMD_MONO_ARCH", "gfx950:sramecc+:xnack-")
    fast_cache.clear_memory_cache()
    assert fast_cache.probe_launcher(l_gpu, cache_dir=str(cache_dir))

    # 4) Mismatched arch override or non-default blocks or codegen env MUST invalidate
    monkeypatch.setenv("SGLANG_AMD_MONO_ARCH", "gfx1250")
    fast_cache.clear_memory_cache()
    assert not fast_cache.probe_launcher(l_gpu, cache_dir=str(cache_dir))

    monkeypatch.delenv("SGLANG_AMD_MONO_ARCH", raising=False)
    monkeypatch.setenv("SGLANG_AMD_MONO_BLOCKS", "128")
    fast_cache.clear_memory_cache()
    assert not fast_cache.probe_launcher(l_gpu, cache_dir=str(cache_dir))

    monkeypatch.delenv("SGLANG_AMD_MONO_BLOCKS", raising=False)
    monkeypatch.setenv("SGLANG_AMD_MONO_ROCM_LLVM_OPT", "-O2")
    fast_cache.clear_memory_cache()
    assert not fast_cache.probe_launcher(l_gpu, cache_dir=str(cache_dir))


def test_precompile_layer1_up_norm_matches_wide():
    """Layer 1 has t1=False, so Wide sets up_norm=False; precompile must match."""
    from sgl_amd_mono.kimi_k31 import precompile

    specs = precompile.kimi_k31_specs(
        draft_lens=(6,),
        raw_rows=[24],
        captures=(),
        up_norm=True,
    )
    kda_specs = [kw for kind, kw in specs if kind == "kda_layer"]
    t1_false = [kw for kw in kda_specs if not kw["t1"]]
    t1_true = [kw for kw in kda_specs if kw["t1"]]
    assert t1_false and all(not kw["up_norm"] for kw in t1_false)
    assert t1_true and all(kw["up_norm"] for kw in t1_true)
