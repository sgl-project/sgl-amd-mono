# SPDX-License-Identifier: Apache-2.0
"""Lock-free warm-cache fast path for FlyDSL monokernel launchers.

FlyDSL's ``JitFunction._compile_or_execute`` traces the full Python kernel body
into MLIR (~0.5..1.8 s per Kimi-K3.1 wide spec) BEFORE hashing the MLIR text to
look up ``{cache_root}/{func}/{disk_key}.pkl`` on disk. Across 384 wide specs
in ``Wide.warmup()``, that serial re-tracing burns ~455 s on every warm boot.

This module maintains a lightweight, POSIX-atomic per-spec pointer index inside
``{cache_root}/_mono_index/{fast_key}.ref`` mapping ``fast_key`` directly to
``(func_name, artifact_key, disk_key)``.

``fast_key`` hashes:
  - the launcher's ``kind``, function name, and full parameter signature;
  - ``keyed`` from ``common.plan.key_tuple(..., SOURCES)`` (every build
    parameter PLUS the transitive AST-stripped SHA-256 digest of the kernel
    module and every ``sgl_amd_mono`` / ``aiter.ops.flydsl.kernels`` module it
    imports — so any code edit or ``POST /reload_monokernel`` automatically
    invalidates the index);
  - FlyDSL's resolved ``GPUTarget``, ``backend.hash()``, pass pipeline
    fragments, LLVM options, compile hints, cache-invalidating env vars,
    monokernel codegen env vars, and ``_flydsl_key()`` toolchain fingerprint.

On a warm hit, ``JitFunction._compile_or_execute`` unpickles the cached
``CompiledArtifact`` directly from disk (~0.5 ms) and skips Python MLIR tracing
completely (~1000..2300x faster per spec). On any miss, corrupt entry, or
deleted ``.pkl``, it transparently falls back to full FlyDSL tracing/compile
and atomically writes the ``.ref`` pointer afterwards.

Set ``SGLANG_AMD_MONO_FAST_CACHE=0`` to disable the index bypass.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import os
import tempfile
import types
from pathlib import Path
from typing import Any

_INDEX_VERSION = 1
_INDEX_DIRNAME = "_mono_index"

_MONO_ENV_VARS = (
    "SGLANG_AMD_MONO_ROCM_LLVM",
    "SGLANG_AMD_MONO_ROCM_LLVM_OPT",
    "SGLANG_AMD_MONO_ROCM_LLVM_SCOPE",
    "SGLANG_AMD_MONO_NO_XCNT",
    "SGLANG_AMD_MONO_BLOCKS",
    "SGLANG_AMD_MONO_ARCH",
    "SGLANG_AMD_MONO_FAULT_INJECT",
    "HSA_XNACK",
    "LLVM_GFX1250_ANY_XNACK_CODEGEN",
)

# Process-local cache of (root_str, fast_key) -> (func_name, artifact_key, disk_key)
# to avoid repeated tiny .ref file reads within the same process.
_REF_MEM_CACHE: dict[tuple[str, str], tuple[str, str, str]] = {}


def clear_memory_cache() -> None:
    """Clear in-memory index caches (invoked on ``reload_monokernel_modules``)."""
    _REF_MEM_CACHE.clear()
    _flydsl_key_digest.cache_clear()


@functools.lru_cache(maxsize=8)
def _flydsl_key_digest(raw_flydsl_key: str) -> str:
    return hashlib.sha256(raw_flydsl_key.encode("utf-8")).hexdigest()


def _cache_root(cache_dir: str | None = None) -> Path | None:
    """Return resolved FlyDSL cache root when fast-cache bypass is eligible, else None."""
    if os.environ.get("SGLANG_AMD_MONO_FAST_CACHE", "1") == "0":
        return None
    from flydsl.utils import env as fly_env

    if (
        fly_env.debug.dump_ir
        or fly_env.debug.dump_asm
        or fly_env.debug.print_origin_ir
        or fly_env.debug.print_after_all
    ):
        return None
    if fly_env.ktrace.enable:
        return None
    root = cache_dir if cache_dir is not None else fly_env.runtime.cache_dir
    if not root or not (fly_env.runtime.enable_cache or fly_env.runtime.run_only):
        return None
    return Path(root)


def _sig_fingerprint(sig: inspect.Signature) -> list[list[str]]:
    out: list[list[str]] = []
    for name, param in sig.parameters.items():
        ann = param.annotation
        if ann is inspect.Parameter.empty:
            ann_s = ""
        elif isinstance(ann, type):
            ann_s = f"{ann.__module__}.{ann.__qualname__}"
        else:
            ann_s = repr(ann)
        out.append([name, ann_s])
    return out


def _normalized_mono_env(target: Any) -> list[list[str]]:
    """Return canonical ``[[name, value], ...]`` for ``_MONO_ENV_VARS``.

    Normalizes redundant explicit defaults that match the already-hashed
    ``target`` so zero-GPU CPU precompile workers (which export
    ``SGLANG_AMD_MONO_ARCH=gfx950`` before importing ``arch``) produce the
    exact same ``fast_key`` as GPU-initialized SGLang ranks (where
    ``SGLANG_AMD_MONO_ARCH`` is unset and auto-detected from the device),
    while still invalidating on any mismatched override or codegen env change.
    """
    arch = getattr(target, "arch", "") or ""
    out: list[list[str]] = []
    for name in _MONO_ENV_VARS:
        val = os.environ.get(name, "")
        if name == "SGLANG_AMD_MONO_ARCH":
            base = val.split(":")[0]
            val = "" if base == arch else base
        elif name == "SGLANG_AMD_MONO_BLOCKS":
            if val == "256" and not arch.startswith("gfx125"):
                val = ""
        out.append([name, val])
    return out


def _compute_fast_key(
    *,
    kind: str,
    keyed: tuple[tuple[str, Any], ...],
    func_name: str,
    sig: inspect.Signature,
    backend: Any,
    effective_hints: dict[str, Any],
) -> str:
    """Compute a deterministic SHA-256 hex digest covering every build & toolchain input."""
    from flydsl.compiler.jit_function import (
        _cache_invalidating_env_values,
        _flydsl_key,
        _pipeline_fragments_for_mode,
    )

    target = backend.target
    cfg = _pipeline_fragments_for_mode(backend, compile_hints=effective_hints)
    payload = {
        "v": _INDEX_VERSION,
        "kind": kind,
        "func": func_name,
        "sig": _sig_fingerprint(sig),
        "keyed": [[k, repr(v)] for k, v in keyed],
        "target": [target.backend, target.arch, target.warp_size],
        "backend": repr(backend.hash()),
        "pipeline": cfg.fragments,
        "llvm_options": cfg.llvm_opts,
        "hints": sorted([k, repr(v)] for k, v in effective_hints.items()),
        "fly_env": _cache_invalidating_env_values(target),
        "mono_env": _normalized_mono_env(target),
        "flydsl_key": _flydsl_key_digest(_flydsl_key()),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _ref_path(root: Path, fast_key: str) -> Path:
    return root / _INDEX_DIRNAME / f"{fast_key}.ref"


def _read_ref(root: Path, fast_key: str) -> tuple[str, str, str] | None:
    """Read ``(func_name, artifact_key, disk_key)`` from memory or ``.ref`` file."""
    mem_key = (str(root), fast_key)
    cached = _REF_MEM_CACHE.get(mem_key)
    if cached is not None:
        return cached
    p = _ref_path(root, fast_key)
    try:
        raw = p.read_bytes()
    except OSError:
        return None
    try:
        data = json.loads(raw.decode("utf-8"))
        if (
            not isinstance(data, dict)
            or data.get("v") != _INDEX_VERSION
            or not isinstance(data.get("func"), str)
            or not isinstance(data.get("artifact_key"), str)
            or not isinstance(data.get("disk_key"), str)
        ):
            return None
        entry = (data["func"], data["artifact_key"], data["disk_key"])
    except Exception:
        return None
    _REF_MEM_CACHE[mem_key] = entry
    return entry


def _write_ref(
    root: Path,
    fast_key: str,
    *,
    func_name: str,
    artifact_key: str,
    disk_key: str,
) -> None:
    """Atomically write ``{root}/_mono_index/{fast_key}.ref`` via temp-file + rename."""
    idx_dir = root / _INDEX_DIRNAME
    ref = idx_dir / f"{fast_key}.ref"
    body = json.dumps(
        {
            "v": _INDEX_VERSION,
            "func": func_name,
            "artifact_key": artifact_key,
            "disk_key": disk_key,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    try:
        idx_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{fast_key[:12]}.",
            suffix=".tmp",
            dir=str(idx_dir),
        )
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(body)
            os.replace(tmp_name, ref)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        _REF_MEM_CACHE[(str(root), fast_key)] = (func_name, artifact_key, disk_key)
    except OSError:
        # Best-effort: index write failure must never fail kernel compilation.
        pass


def _drop_ref(root: Path, fast_key: str) -> None:
    _REF_MEM_CACHE.pop((str(root), fast_key), None)
    try:
        _ref_path(root, fast_key).unlink()
    except OSError:
        pass


def _load_from_index(
    launch: Any,
    root: Path,
    fast_key: str,
) -> tuple[str, Any] | None:
    """Load ``(artifact_key, CompiledArtifact)`` via ``_mono_index`` without tracing MLIR."""
    entry = _read_ref(root, fast_key)
    if entry is None:
        return None
    ref_func, artifact_key, disk_key = entry
    if ref_func != launch.func.__name__:
        return None

    launch._ensure_cache_manager()
    manager = launch.cache_manager
    if manager is None:
        return None

    compiled_func = launch._mem_cache.get(artifact_key)
    if compiled_func is None:
        # Verify the target .pkl exists before invoking manager.get() so a stale
        # .ref does not inflate manager._misses before fallback compilation.
        if not manager._cache_file(disk_key).is_file():
            _drop_ref(root, fast_key)
            return None
        compiled_func = manager.get(disk_key)
        if compiled_func is None:
            _drop_ref(root, fast_key)
            return None

    # Never serve artifacts that require process-local post-load hooks or ktrace ID checks.
    if getattr(compiled_func, "_post_load_processors", None) or getattr(
        compiled_func, "_ktrace_traced", False
    ):
        return None
    return artifact_key, compiled_func


def _record_after_compile(launch: Any, root: Path, fast_key: str) -> None:
    """Record ``fast_key -> (func_name, artifact_key, disk_key)`` after a FlyDSL compile."""
    last = getattr(launch, "_last_compiled", None)
    manager = getattr(launch, "cache_manager", None)
    if last is None or manager is None:
        return
    artifact_key, compiled_func = last
    if getattr(compiled_func, "_post_load_processors", None) or getattr(
        compiled_func, "_ktrace_traced", False
    ):
        return
    from flydsl.compiler.jit_function import _disk_cache_key

    disk_key = _disk_cache_key(artifact_key)
    if not manager._cache_file(disk_key).is_file():
        return
    _write_ref(
        root,
        fast_key,
        func_name=launch.func.__name__,
        artifact_key=artifact_key,
        disk_key=disk_key,
    )


def probe_launcher(
    launch: Any,
    *,
    cache_dir: str | None = None,
) -> bool:
    """Return True iff ``launch`` has a valid ``.ref`` + ``.pkl`` in ``_mono_index``
    on disk (pure metadata/stat check — does NOT unpickle ``.pkl`` or trace MLIR)."""
    kind = getattr(launch, "_mono_fast_kind", None)
    keyed = getattr(launch, "_mono_fast_keyed", None)
    if kind is None or keyed is None:
        return False
    root = _cache_root(cache_dir=cache_dir)
    if root is None:
        return False
    from flydsl.compiler.backends import get_backend
    from flydsl.utils import env as fly_env

    launch._ensure_sig()
    effective_hints = launch._effective_compile_hints()
    if effective_hints.get("ktrace", fly_env.ktrace.enable):
        return False
    backend = get_backend()
    fast_key = _compute_fast_key(
        kind=kind,
        keyed=keyed,
        func_name=launch.func.__name__,
        sig=launch._sig,
        backend=backend,
        effective_hints=effective_hints,
    )
    entry = _read_ref(root, fast_key)
    if entry is None:
        return False
    ref_func, _artifact_key, disk_key = entry
    if ref_func != launch.func.__name__:
        return False
    pkl_path = root / ref_func / f"{disk_key}.pkl"
    if pkl_path.is_file():
        return True
    _drop_ref(root, fast_key)
    return False


def attach(launch: Any, *, kind: str, keyed: tuple[tuple[str, Any], ...]) -> Any:
    """Wrap a FlyDSL ``JitFunction`` launcher with the lock-free ``_mono_index`` fast path.

    Safe to call once right after ``@flyc.jit def launch(...)`` is defined; preserves
    exact FlyDSL semantics for ``launch(*args)``, ``launch._compile_only(*args)``,
    ``flyc.compile(launch, *args)``, and ``tensor_shim._run_compiled(launch, *args)``.
    """
    if getattr(launch, "_mono_fast_attached", False):
        return launch

    orig_compile_or_execute = launch._compile_or_execute

    def _fast_compile_or_execute(
        self, args, kwargs, *, execute: bool, return_compiled: bool = False
    ):
        from flydsl._mlir import ir
        from flydsl.compiler.backends import get_backend
        from flydsl.compiler.jit_function import (
            _build_call_state,
            _has_live_device_argument,
            _is_compile_placeholder,
        )
        from flydsl.utils import env as fly_env

        if ir.Context.current is not None:
            return orig_compile_or_execute(
                args, kwargs, execute=execute, return_compiled=return_compiled
            )

        root = _cache_root()
        if root is None:
            return orig_compile_or_execute(
                args, kwargs, execute=execute, return_compiled=return_compiled
            )

        bound_self, raw_args = self._split_self(args)
        if bound_self is not None:
            return orig_compile_or_execute(
                args, kwargs, execute=execute, return_compiled=return_compiled
            )

        sig = self._sig
        effective_hints = self._effective_compile_hints()
        if effective_hints.get("ktrace", fly_env.ktrace.enable):
            return orig_compile_or_execute(
                args, kwargs, execute=execute, return_compiled=return_compiled
            )

        backend = get_backend()
        fast_key = _compute_fast_key(
            kind=kind,
            keyed=keyed,
            func_name=self.func.__name__,
            sig=sig,
            backend=backend,
            effective_hints=effective_hints,
        )

        hit = _load_from_index(self, root, fast_key)
        if hit is not None:
            artifact_key, compiled_func = hit
            self._backend_target = backend.target
            bound = sig.bind(*raw_args, **kwargs)
            bound.apply_defaults()
            self._resolve_arguments(bound.arguments)
            args_tuple = tuple(bound.arguments.values())

            if return_compiled:
                has_device_args = any(
                    _has_live_device_argument(value) for value in args_tuple
                )
                execute = not any(
                    _is_compile_placeholder(
                        value, allow_null_pointers=has_device_args
                    )
                    for value in args_tuple
                )
            if execute:
                from flydsl.runtime.device_runtime import (
                    ensure_compile_runtime_pairing_from_env,
                )

                ensure_compile_runtime_pairing_from_env(backend.target.backend)

            self._mem_cache[artifact_key] = compiled_func
            self._last_compiled = (artifact_key, compiled_func)

            if fly_env.compile.compile_only:
                return None
            if not execute:
                return (
                    self._make_compiled_function(artifact_key, bound, None)
                    if return_compiled
                    else None
                )
            state = _build_call_state(sig, args_tuple, compiled_func)
            result = state(args_tuple)
            return (
                self._make_compiled_function(artifact_key, bound, state)
                if return_compiled
                else result
            )

        result = orig_compile_or_execute(
            args, kwargs, execute=execute, return_compiled=return_compiled
        )
        _record_after_compile(self, root, fast_key)
        return result

    launch._mono_fast_kind = kind
    launch._mono_fast_keyed = keyed
    launch._mono_fast_attached = True
    launch._compile_or_execute = types.MethodType(_fast_compile_or_execute, launch)
    return launch
