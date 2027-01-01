# Agent Guide

SGLang general plugin for AMD Instinct kernels and model forwards (`sgl_amd_mono`).
See [README.md](README.md) for supported models, `test/e2e/<model>_server.py` for launch recipes, and [scripts/ci/README.md](scripts/ci/README.md) for `run-ci` / `run-ci-extra`.

## Scope & Layout

- **What belongs here:** model forwards, persistent kernels, and speculative-decoding glue (DSpark, DFLASH, MTP, EAGLE). General SGLang runtime/scheduler/AITER improvements go to `sgl-project/sglang`.
- **Per-model layout** (enforced by `scripts/lint/check_repo_hygiene.py`):
  - `<model>/__init__.py` and `<model>/<isa>/__init__.py`: SPDX + short docstring only (zero code, constants, or imports).
  - `<model>/config.py`: pure-Python model constants (`HF_CONFIG`, `MAX_CTX`, etc.) shared by `spec.py`, `draft.py`, and CPU tests (zero `torch`/`flydsl`/`aiter`/`triton`/`sglang` imports).
  - `<model>/spec.py` (and `draft.py`, `forward.py`, `check.py`): plugin contract + `SGLANG_READS`.
  - `<model>/<isa>/` (`gfx942/`, `gfx950/`, `gfx1250/`): ISA-isolated kernels (`@flyc.kernel`) and `runner.py`.
  - `<model>/serving/`: the model's own forward (`--model-forward-backend mono`). `<model>/ops/`: the standalone FlyDSL operators and kernels it calls. Neither imports `<isa>/`, `spec.py`, `check.py` or another model, nor do those import them. `ops/` never imports `serving/`. Kernels directly in `ops/` are gfx950. When a second ISA needs an operator, kernel files move to `ops/gfx950/` and `ops/gfx1250/`, where the isolation lint applies, and `prepare` picks one by exact ISA.
  - A second kernel implementation lives in `<model>/<name>/` (registered in `IMPLEMENTATIONS[<name>]`, selected via `--enable-amd-monokernel <name>`), sharing host code (`weights.py`, `check.py`) without importing the other implementation's kernels. Shared runtime/setup helpers live in `common/`.
- **Operators:** An operator is one file, `<model>/ops/<op>.py`, with one public function, `prepare`. It returns a handle, or the reason it refused before changing anything. Its docstring states the rounding, the tolerance and the test. Large kernels go in `<name>_kernel.py`, device code that several kernels share in `<name>_common.py` or `device.py`, and any other file in `ops/` is a CPU helper named for its job. Imports go one way: operator, then kernel code, then the helpers. `tables.py` maps row ranges to configurations, says why, and imports no device library.
- **Registration & packaging:** Keep `sgl_amd_mono/__init__.py` pure registration and `pyproject.toml` `[project].dependencies = []` (the ROCm image provides `torch`, `aiter`, and `flydsl >= 0.6.0`; check capabilities at runtime if needed).
- **ISA isolation & exact gates:** `gfx942/`, `gfx950/`, and `gfx1250/` must not import each other or branch on another ISA. Gate on exact ISA strings (`== "gfx950"`, `== "gfx1250"`), never substrings (`"gfx95"`) or range math.
- **No raw `setattr` patching:** Attach through `MegakernelSpec` (`build`, `register_hooks`), and use a tracked `@plugin_hook` for a choice SGLang makes before the model exists. `serving/` may subclass SGLang's classes and, at load, set `_<model>_*` attributes and fields such as `quant_method` on the instances it loads. Nothing may replace an attribute of an SGLang class or module.
- **SGLang contract (CPU):** `test/unit/test_contract.py` verifies every `sglang.*` import automatically via AST (no need to duplicate imports in `SGLANG_READS`); declare non-import attribute/param reads, and every SGLang method a subclass overrides, in `SGLANG_READS` (`"new.py|old.py"` for moved files, `Class.attr` for class attributes, `f(p)` / `C.f(p)` for parameters, `"x"` for string literals). Update copied forwards before repinning `test/unit/test_*_forward_drift.py`. FlyDSL cache keys cover sources (`SOURCES = kernel_sources(__name__)`, `test/unit/test_source_digest.py`) with scalar keys only.

## Dispatch & Error Handling

- **Fail loudly at startup:** Refuse unsupported configs in `config_disable_reasons` / `model_disable_reasons` with every reason. Never fall back silently or return tokens from a failed step.
- **Route only winning shapes:** Decide per-step routing identically on every rank from shared CUDA-graph keys. Exclude widths that lose to stock SGLang.
- **No hot-path over-defense or silent swallows:** Validate contracts once at load or in the launcher, not per step. Never swallow errors in bare `except:`, `except Exception: pass`, or `except Exception: return None` (never catch `BaseException` around collectives).

## Environment variables

Enforced by `scripts/lint/check_env_vars.py` (pre-commit + Lint CI):

- **No new env vars, kill switches, or SKU toggles** (`SGLANG_DISABLE_*`, `_MI350_`, `_MI355_`, `_GFX950_`, or unreleased aliases). Decide dispatch automatically from exact ISA, layout, shape, and winning widths.
- **Remove dev/A-B switches before merge.** Settled tuning results become constants or per-shape tables.
- **No raw `os.environ` / `os.getenv` reads of `SGLANG_*` or `SGL_*`.** Read SGLang settings through `sglang.srt.environ.envs` or declare them in spec `Requirements`.
- **No runtime or import-time env mutation.** Do not write `os.environ[...]`, `os.environ.setdefault(...)`, or `envs.<NAME>.set(...)` outside approved `common/` helpers.
- **Approved shared hooks only (via `common/hooks.py` & `common/cache.py`):** `SGLANG_AMD_MONO_CHECK`, `SGLANG_AMD_MONO_FAULT_INJECT`, `SGLANG_AMD_MONO_TIMELINE`, and read-only `FLYDSL_RUNTIME_CACHE_DIR`. Read debug/test hooks through `sgl_amd_mono.common.hooks`, not raw `os.environ`. Shrink `scripts/lint/env_vars_baseline.json` when removing legacy switches.

## Kernel Invariants

- **Reader-scope fences:** Publish hand-offs at reader scope only (workgroup, `CM_DEV`, `CM_SYS`); no blanket fences.
- **Bounded, trapping waits:** Run cross-workgroup and cross-GPU waits inside `common/guard.py` with a deadline below SGLang's watchdog; any fault flags peers and stops every rank.
- **Ranks decide alike:** Routing, fallback, and fault decisions use shared or rank-agreed state; CUDA graphs replay the capture-time decision.
- **Stateless launches:** Use per-width buffers and epoch-indexed counters so eager calls never mutate graph state.
- **Built at load:** Allocate buffers and compile kernels for all covered widths at build — never inside a step or graph capture.
- **Peer memory:** Allocate, export and map memory shared between GPUs through `common/peer.py` only. It lives until the process exits.
- **In-place weights:** Read SGLang's loaded weights directly; log any one-time load-time layout copy.
- **Declared numerics:** State exact vs. tolerance bounds in `Numerics` and test accordingly; every rank gets identical all-reduce bits.
- **Profiling instrumentation:** Use FlyDSL 0.6 native `flydsl.expr.ktrace` (`fx.ktrace.mark` / `range` / `capture`) for new standalone `gfx950` kernels; use `common/stamps.py` for zero-`vmcnt` LDS-buffered all-CTA tick matrices (`stamp_begin`/`stamp`/`mark`/`stamp_flush`) and `gfx950` ATT/SQTT markers (`sqtt_stage`/`sqtt_handoff`). Do not add model-local stamp implementations or mid-kernel global timeline stores.

## PRs & Verification

- **Flow & hygiene:** Land SGLang interface PRs first so `main` stays compatible with SGLang `main`. Keep PRs small and single-concern (no piggybacked unrelated fixes; split integration scaffolding from large kernel drops), name the tested SGLang commit/PR in the body, and title as `[Type] scope: Title` or `[Type] [HARDWARE] scope: Title`. Every Python file starts with `# SPDX-License-Identifier: Apache-2.0`.
- **New model checklist (same PR):** Add `SPECS` registration, unit/kernel/serving tests, `test/e2e/<model>_server.py` recipe, `scripts/ci/models.py` entry, package `README.md`, and a row in root `README.md`.
- **Local & CI gates:** Run `pre-commit run --all-files` (`ruff`, `check-env-vars`, `check-repo-hygiene`) and `pytest test/unit` before pushing; stage files by name and set `HSA_DISABLE_COREDUMP_ON_EXCEPTION=1` on GPU tests. `run-ci` fails on missing routing logs, significant GSM8K loss, or median ITL > 3% / TPOT > 5% worse than base. Keep tests in-tree and attach manual results for setups CI nodes cannot serve (e.g. MI350X or unstaged checkpoints).
- **Verification ladder (do not skip rungs; bitwise at rung 2 may jump straight to rung 5):**
  1. **Static (CPU):** `pre-commit`, `pytest test/unit`, contract and source-digest checks.
  2. **Kernel numerics (GPU):** Reference parity at every declared TP size and width (byte-exact where declared, never `allclose`), graph replay across widths, and rank fail-stop test.
  3. **Real prompts (GPU):** Top-k KL against stock stays flat with generation depth.
  4. **Accuracy (GPU):** Full paired GSM8K (1319 questions) with real outputs and real speculative acceptance (no simulated acceptance).
  5. **Speed (Multi-GPU):** Warmed, interleaved A/B/B/A on the same box, session, and SGLang commit; confirm routing logs appear only on the candidate, state any measurement-only settings (e.g. forced acceptance), and require gain > A/A noise across covered concurrencies and one past max width.
- **Honest reporting:** Report only tests that actually ran on named hardware, TP size, and widths, plus any skipped cases. Never weaken assertions, loosen tolerances, or swap synthetic inputs to pass.
