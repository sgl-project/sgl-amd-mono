# Agent guide

This repository holds the AMD monokernels of SGLang. It is an SGLang general
plugin: `sgl_amd_mono/__init__.py` maps each HF architecture (and, where two
models share one, its model type) to a spec (`SPECS`), and SGLang imports that
spec only when the server runs with `--enable-amd-monokernel`. The spec admits
or refuses the setup, builds the kernels after the model loads, and runs the
steps it covers; every other step runs SGLang's own code. A model with a second
implementation of its monokernels (another kernel language, e.g. Gluon) lists it
in `IMPLEMENTATIONS`, which `--enable-amd-monokernel <name>` selects; `SPECS`
stays its default.

This is the guide for contributing to this repository, written for coding
agents. Read it before you edit anything. It has three parts:

1. [Dev guide](#1-dev-guide): what belongs here and how to write it.
2. [Contribution guide](#2-contribution-guide): how to submit it.
3. [CI test guide](#3-ci-test-guide): how to test it.

Terms used below: a **Mono PR** is a pull request to this repository; a
**launch** is one persistent kernel launch, in which every workgroup (CTA) takes
tasks from the layer's **stages** and waits on flags other workgroups and GPUs
publish (a **hand-off**); **stock** code is the step as SGLang runs it without
the monokernels; a **width** is the row count a launch is built for.

[README.md](README.md) lists the supported models; each model's `spec.py`
docstring or package `README.md` describes what its launches cover, and its
recipe under `test/e2e/` (`<model>_server.py`) is how to launch it.

## 1. Dev guide

### What belongs here

1. **The model's forward and its kernels.** The step the monokernel takes over,
   its launches, and the build that prepares them.
2. **Speculative decoding.** The target-verify and draft steps of DSpark,
   DFLASH, MTP and EAGLE, the glue around them (accept, draft-KV inject, draft
   head, sampling) and their kernels.
3. **Small optimizations.** An improvement to the scheduler, PD disaggregation,
   CUDA graph capture and replay, an AITER op, or a copy removed.

**Kinds 1 and 2 live in this package.** They are large, specific to one model,
and change often. SGLang keeps only the interface
(`sglang.kernels.plugin_kernels.amd`, `sglang.srt.kernel_plugins.amd`); the
package decides for itself what it serves. **Kind 3 goes to SGLang** as an
ordinary PR that applies with or without the monokernels, turned on wherever it
applies and not behind a switch.

SGLang cannot see the code behind its interface, so an SGLang change can break
this package. The contract tests and the serving tests are what catch such
breaks (see [The SGLang contract](#the-sglang-contract)).

### Package layout

- One package per model, `sgl_amd_mono/<model>/`: `__init__.py` (the HF config
  constants), `spec.py` (admission, build and the forward), `draft.py` where the
  draft model's steps run on the kernels, `check.py` (the per-layer check mode)
  and one directory per ISA (`gfx950/`, `gfx1250/`) with the kernel builders,
  the layout and `runner.py` (buffers, peer handshake, kernel cache, launch
  wrappers, precompile). Models differ; read the model's package before assuming
  this layout, and copy the nearest existing model rather than starting blank
  (`deepseek_v41/` splits a layer into two launches, `glm53/` and `glm53_flash/`
  run a whole layer as one).
- The HIP device runtime every model shares is `common/`: the guard
  (`guard.py`), epochs, the mailbox and synchronization (`sync.py`), peer memory
  (`peer.py`), the plan and kernel cache key (`plan.py`), timeline stamps. Put
  shared setup helpers (FlyDSL cache setup, test-hook parsing, SGLang version
  compatibility) in `common/` instead of copy-pasting them into model packages.
- Keep `sgl_amd_mono/__init__.py` pure plugin registration. Do not add
  model-specific resolution logic or monkey-patches to `__init__.py`.
- Keep `[project].dependencies` empty (`[]`) in `pyproject.toml`. SGLang,
  `torch`, `aiter`, and `flydsl` come from SGLang's ROCm image; hard-pinning
  them breaks offline or CPU installs and PEP 440 `.dev*` ROCm wheels. Check
  FlyDSL capabilities at runtime if a kernel requires a newer build.
- **ISA directories do not overlap.** A file under `gfx950/` does not branch on
  another ISA or import from `gfx1250/` (and vice versa). When a new ISA needs
  a kernel another has, copy it and change the copy, so each can be tuned or
  removed alone; the model picks the directory once, from `common/arch.py`.
  `scripts/lint/check_repo_hygiene.py` enforces this with a shrink-only legacy
  baseline for the remaining Muse Spark files; do not add new cross-ISA imports.
- **A second implementation is a package of its own.** It lives in
  `sgl_amd_mono/<model>/<name>/` (its `spec.py` and its ISA directories) and is
  registered in `IMPLEMENTATIONS[<name>]`. Its spec has its own name, widths and
  refusals. It shares the model's host code (the HF config constants,
  `weights.py`, `check.py`) but not the other implementation's kernels: as with
  ISA directories, copy a kernel rather than import it. Moving a model's default
  to another implementation is a change of its path in `SPECS`.
- Do not monkey-patch SGLang internals with raw `setattr`. Use SGLang's explicit
  plugin interfaces (the model-forward / megakernel provider hooks such as
  `wrap_attention_backend`, `KVPoolLayout`, `DSparkVerification`, and
  `ProviderBinding.select`/`resolve`). When an early pre-model intercept is
  unavoidable (for example selecting a loader subclass before weight loading),
  register it through SGLang's tracked `HookRegistry` (`@plugin_hook`).

### The SGLang contract

The package reads SGLang by name, so an SGLang refactor can break it. These
checks are static and run on CPU against the installed SGLang:

- A module that imports from `sglang` lists every name it reads in
  `SGLANG_READS`, by file (`"new.py|old.py"` for a file that moved between
  SGLang versions; `f(p)` for a parameter, `"x"` for a string literal).
  `test/unit/test_contract.py` checks each one.
- A forward that reproduces SGLang's own is pinned by source digest
  (`test/unit/test_<model>_forward_drift.py`). When a digest fails, read the
  SGLang change and update the copy before the digest, in the same commit.
- Every FlyDSL launcher's cache key covers its module's sources and every build
  parameter (`SOURCES = kernel_sources(__name__)`, checked by
  `test/unit/test_source_digest.py`). Build keys hold scalars only.

### Where a path runs

Decide where a path runs from what it needs, written in code: the ISA, the TP
size, the widths it was built for, the weight and KV layouts it reads. The
spec's `DeviceLimits` and `Requirements` state what the kernels are built for,
never the subset a benchmark used.

- **The whole setup cannot be served:** the spec refuses it at startup and
  names every reason (`config_disable_reasons` before the weights load,
  `model_disable_reasons` right after).
- **Some steps cannot be served:** they run SGLang's own code. The decision is
  made from the CUDA graph key alone, the same on every rank.
- **Route only the shapes that win.** The fastest design depends on batch size:
  one launch a layer at small batches, fused launches around stock GEMMs at
  medium ones, stock kernels beyond. A width where the launch loses to stock is
  not in the spec's widths.

- **Exact architecture gates.** Match exact ISA strings (`== "gfx950"`,
  `== "gfx1250"`), never substring checks (`"gfx95"`, `"gfx12"`) or open-ended
  range arithmetic.
- **No hot-path over-defense or silent swallows.** Validate weight and buffer
  contracts once at load or inside the kernel launcher, not by repeating
  redundant `dtype`, `device`, `is_contiguous`, or `shape` checks on every step.
  Never swallow errors in `except Exception: pass`, `except Exception: return None`,
  or bare `except:` (and never catch `BaseException` around collectives).

Never fall back silently, and never return tokens from a failed step.

### Environment variables

The aim is that a user enables the plugin with its CLI flag and needs no extra
environment variables. Follow SGLang's minimal env-var policy:

- **No new environment variables, kill switches, or SKU toggles.** Do not add
  `SGLANG_DISABLE_*` switches, SKU-specific flags (`_MI350_`, `_MI355_`,
  `_GFX950_`), or unreleased compatibility aliases. Enable safe paths
  automatically from exact GPU ISA, tensor layout, shape, and measured winning
  widths.
- **Remove development and A/B switches before merge.** Values found by a tuning
  sweep become constants or per-shape tables. If a new path wins, make it the
  only path and delete the old one.
- **No raw `os.environ` / `os.getenv` reads of SGLang settings.** Read SGLang
  settings through `sglang.srt.environ.envs` or declare them in the spec's
  `Requirements` so startup names them when missing. Never read legacy `SGL_*`
  names.
- **No runtime or import-time env mutation.** Do not write
  `os.environ[...] = ...`, `os.environ.setdefault(...)`, or
  `envs.<NAME>.set(...)` in model code or global hooks.
- **Approved shared hooks only.** Serving never sets test hooks. The approved
  shared variables are `SGLANG_AMD_MONO_CHECK` (per-layer eager check),
  `SGLANG_AMD_MONO_FAULT_INJECT` (stalled-wait fail-stop tests),
  `SGLANG_AMD_MONO_TIMELINE` (per-workgroup stage stamps),
  `SGLANG_AMD_MONO_ROCM_LLVM` (override compiler toolchain), and read-only
  `FLYDSL_RUNTIME_CACHE_DIR`.

`scripts/lint/check_env_vars.py` (run by `pre-commit` and Lint CI) enforces this
policy against a shrink-only legacy baseline (`scripts/lint/env_vars_baseline.json`).
New reads or writes outside the approved set fail lint; when you delete a legacy
switch, remove its baseline entry in the same PR.

### Invariants

A reviewer checks each of these on every kernel PR:

- **Reader-scope release and acquire.** Every hand-off publishes at the scope of
  its reader: workgroup, device (`CM_DEV`) between workgroups, system (`CM_SYS`)
  between GPUs. No blanket fence.
- **Bounded, trapping waits.** Every wait on another workgroup or GPU runs
  inside the guard, with a deadline below SGLang's watchdog. A failed wait flags
  every peer and stops the launch on every rank.
- **Ranks decide alike.** Routing, fallback and fault decisions depend only on
  state every rank shares, or are agreed across ranks before any acts on them. A
  captured CUDA graph replays the decision made at capture.
- **Stateless launches.** Every launch argument is a per-width buffer, counters
  are indexed by the epoch, and nothing mutable carries from one launch to the
  next, so an eager step cannot change what a graph replay reads.
- **Built at load.** Buffers and kernels for every covered width are allocated
  and compiled at build. Nothing is compiled or allocated inside a step, and no
  launcher is built during graph capture.
- **In-place weights.** The kernels read the weights SGLang loaded. A weight
  that needs another layout or precision is copied once at build, and each copy
  is logged.
- **Declared numerics.** A stage is bitwise identical to the stock op it
  replaces, differs only in reduction order, or changes the arithmetic on
  purpose. Say which in the spec's `Numerics` bounds and in the PR, and test it
  accordingly. Every rank's output of an all-reduce is the same bits.

### Code style

- New source files start with `# SPDX-License-Identifier: Apache-2.0`
  (checked by `scripts/lint/check_repo_hygiene.py`).
- Comments state what the code cannot show: layouts shared with a kernel, units,
  where a constant came from. History and measurements belong in the PR.
- No commented-out code, bare `except:`, unused imports, useless expressions, or
  duplicate/stray string literals (checked by `ruff` and
  `scripts/lint/check_repo_hygiene.py`).

## 2. Contribution guide

### The flow

1. **SGLang changes first, if the change needs them.** Open an SGLang PR for the
   interface or model support the package needs, and link it from the Mono PR.
   Keep this repository's `main` working with SGLang `main` at every step: to
   replace an interface, add the new one in SGLang, move this package to it,
   then remove the old one.
2. **Open the Mono PR against `main`** with the implementation and its unit,
   kernel and serving tests, and fill in the
   [PR template](.github/pull_request_template.md).
3. **Run the local checks:** `pre-commit run --all-files` and
   `pytest test/unit`. `pre-commit` refuses commits on `main`.
4. **Request the AMD PR test.** A maintainer adds the `run-ci` label
   (`run-ci-extra` for a change to attention, the KV cache or long sequences);
   see the [CI test guide](#3-ci-test-guide).
5. **Read the result** (the `AMD PR test` status and its PR comment) and fix
   what fails.
6. **Merge** with "Squash and merge" after the checks pass and a code owner from
   `.github/CODEOWNERS` approves.

### Pull request

- Title the PR `[Type] scope: Title` or `[Type] [HARDWARE] scope: Title`. Type is
  one of Feat, Fix, Refactor, Perf, Doc, Test, CI or Chore; the scope is a
  module or model name; the hardware tag is uppercase. The `PR Title` workflow
  checks the format.
- Name the SGLang commit or PR the change was tested against. When kernel or
  forward code changes, give accuracy results with the monokernels on and off on
  the same server, and per-user decode speed on and off, including past the
  largest width.
- Keep PRs small and single-concern. Do not piggyback unrelated model or test
  fixes in the same PR, and split integration scaffolding from large kernel or
  operator drops so diffs stay reviewable. Port each change onto current `main`
  and measure it alone there; numbers from another stack stay with that stack.
  Keep enabling a TP size or a model separate from a speed change.
- A new model adds, in the same PR: its entries in `SPECS`, its unit, kernel and
  serving tests and its recipe under `test/e2e/`, its entry in
  `scripts/ci/models.py`, a `README.md` in its package, one row in the README's
  supported-models table. The CI's scripts come from the base branch, so until
  that entry merges the author gives the model's results by hand.
- Stage files by name. A GPU fault can leave core dumps in the working
  directory; set `HSA_DISABLE_COREDUMP_ON_EXCEPTION=1` when running GPU tests.

### Reporting results

- Report only tests that ran, on the hardware they name. Say which cases were
  skipped or not run. A pass on MI355X does not qualify MI350X, and a pass at
  one TP size or width does not qualify another.
- Never weaken an assertion, loosen a tolerance, swap in synthetic inputs or
  change a baseline to make a test pass. Find the cause.
- A result holds only for the code and inputs it was measured on. Re-measure
  when either changes: a kept step can become a loss after a later change, and a
  win on random token IDs can be a loss on real text.

## 3. CI test guide

| | Unit tests | Kernel tests | Serving tests |
| --- | --- | --- | --- |
| Location | `test/unit/` | `test/kernels/` | `test/e2e/` |
| CI check | `unit-tests` | `kernel-tests` | `server-tests` |
| Runs on | the CI's MI355X nodes, in the SGLang image (the `common` job); first on a GitHub-hosted CPU runner | the CI's MI355X nodes | the CI's MI355X nodes |
| Started by | the `run-ci` label; the CPU run by every push to a PR | the `run-ci` label | the `run-ci` label |
| Checks | the specs' admission and refusals, the SGLang contract, the digests | each launch against SGLang's reference ops | routing, KL against prefill, GSM8K, the fault stop |

[scripts/ci/README.md](scripts/ci/README.md) has the checks, the table of which
run when, which models a PR runs (`scripts/ci/models.py`), the nightly and weekly
runs, and the gate. In short, with `run-ci` the PR test runs `unit-tests` and the shared
`kernel-tests` (the `common` job), then, for each model the PR touches: `server-startup`, `server-tests`, `kernel-tests` and `kernel-speed`,
then `server-accuracy` (GSM8K with the monokernels on and off) when the model's own
code changed, and `server-speed` against the base branch when the model's or the
shared code changed. It stops at the first
check that fails. It fails on a failing test, a server that logs no routing, a significant
GSM8K loss with the monokernels on, or a median ITL more than 3% or a median TPOT
more than 5% worse than the base branch at a covered concurrency.

### What a change must add

- **Unit tests** run without a GPU and without weights. Cover the spec's
  admission and each refusal reason, the plan and its widths, and the SGLang
  contract.
- **Kernel tests** compare each launch with SGLang's reference ops at every TP
  size and every width the spec declares (with `MONO_CI_QUICK_KERNELS=1` a PR run and the nightly may sample the widths; the
  weekly run sweeps them). Add a test of the graph replay across widths, and of the
  fail-stop: inject a stall on one rank and require every rank to stop.
- **Serving tests** launch the model's recipe with and without
  `--enable-amd-monokernel` and check that the covered steps are routed, the
  logprobs against prefill, and task accuracy.
- A setup the CI nodes cannot serve (MI350X, a checkpoint not staged) keeps its
  tests in the tree. Run them by hand on the hardware they name and attach the
  results to the PR.

### The verification ladder

Gate a change from the cheapest check to the most expensive, and do not skip a
rung:

| Rung | Cost | Check | Passes when |
| --- | --- | --- | --- |
| 1. Static | CPU, seconds | The unit and contract tests; the ISA of untouched variants | Every commit: the tests pass, and a TP size or width the change does not target compiles to the same ISA |
| 2. Kernel numerics | 1 GPU, minutes | The kernel tests | The raw bytes match the reference at every TP size and width, and a graph replay matches eager. Never `allclose` on a path declared bitwise |
| 3. Real prompts | GPU, minutes | Logprobs | The top-k KL against stock stays flat with generation depth |
| 4. Task scores | GPU, tens of minutes | GSM8K, all 1319 questions, paired with stock | No significant loss, and real speculative acceptance is unchanged |
| 5. Served speed | Multi-GPU, hours | End-to-end on and off | The gain exceeds the measured noise |

A change that is bitwise at rung 2 may go straight to rung 5. One that is not is
flagged until rungs 3 and 4 clear it.

### The comparison protocol

**The two arms.** The baseline is stock SGLang: the same build without
`--enable-amd-monokernel` (for a speed change, the base branch with the flag
on). The candidate is the Mono PR with the flag on.

- Use the same hardware, checkpoint, precision, TP size, server flags, requests
  and decoding parameters in both arms, on the same SGLang commit.
- Run the arms one after the other on the same box in the same session. A
  baseline measured earlier is not a baseline.
- Check that the candidate runs the path under test (the routing lines in its
  startup log) and that the baseline does not.

**Accuracy.** Compare the arms question by question; a fixed score is not the
reference. Use real model outputs and real speculative acceptance, with no
simulated acceptance: a lossy change can halve acceptance while GSM8K still
passes. Investigate any drop.

**Performance.**

- Warm both arms up the same way and keep compilation and loading out of the
  numbers. Report median time per output token per user at each concurrency the
  launches cover, and at one past the largest width.
- Interleave the arms (A B B A) and run the baseline against itself (A A) to
  measure the noise. A gain counts only if it exceeds that noise.
- Size a change by its share of the step before writing it: a kernel that is 20%
  of the step, made 1.25x faster, saves 4%. A per-launch gain in the harness
  that does not show in serving is not a gain: serving reads weights cold, and
  the step ends with the last workgroup, not the average one.
- State every measurement-only setting, such as forced acceptance, with the
  numbers. Accuracy must pass on its own, whatever the speed-up.
