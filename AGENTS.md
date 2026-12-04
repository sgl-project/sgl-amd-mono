# Agent guide

This repository holds the AMD monokernels of SGLang. It is an SGLang general
plugin: `sgl_amd_mono/__init__.py` maps each HF architecture (and, where two
models share one, its model type) to a spec (`SPECS`), and SGLang imports that
spec only when the server runs with `--enable-amd-monokernel`. The spec admits
or refuses the setup, builds the kernels after the model loads, and runs the
steps it covers; every other step runs SGLang's own code.

This is the guide for contributing to this repository, written for coding
agents. Read it before you edit anything. It has:

- [Gotchas](#gotchas): what agents have got wrong here. Read these first.
- [1. Dev guide](#1-dev-guide): what belongs here and how to write it.
- [2. Contribution guide](#2-contribution-guide): how to submit it.
- [3. CI test guide](#3-ci-test-guide): how to test it.
- [4. Maintaining this guide](#4-maintaining-this-guide): how to change it.

Terms used below: a **Mono PR** is a pull request to this repository; a
**launch** is one persistent kernel launch, in which every workgroup (CTA) takes
tasks from the layer's **stages** and waits on flags other workgroups and GPUs
publish (a **hand-off**); **stock** code is the step as SGLang runs it without
the monokernels; a **width** is the row count a launch is built for.

[README.md](README.md) lists the supported models; each model's `spec.py`
docstring or package `README.md` describes what its launches cover, and its
recipe under `test/e2e/` (`<model>_server.py`) is how to launch it.

## Read these when

| When you are | Read |
| --- | --- |
| changing kernel or forward code, or measuring anything | [docs/verification.md](docs/verification.md) |
| changing `scripts/ci/`, a workflow, or reading a PR test result | [scripts/ci/README.md](scripts/ci/README.md) |
| working on one model | its `spec.py` docstring, its package `README.md` where it has one, and its recipe `test/e2e/<model>_server.py` |
| adding a model | the nearest existing model's package, then [Pull request](#pull-request) for what the PR must add |

## Gotchas

Each of these has cost a contributor or an agent time here.

**Shared architectures and shared code**

- A change to `kimi_k3/` is a change to Kimi-K3.1: `kimi_k31` imports Kimi-K3's
  kernels and builds its spec on Kimi-K3's. Test both.
- Two models can share one HF architecture. DeepSeek-V4-Pro and V4.1 are told
  apart by model type in `SPECS`; MiniMax-M3.1-Flash is registered under the
  MiniMax-M3 architectures and its spec refuses any other checkpoint. A new
  model on a shared architecture must refuse the checkpoints it does not serve.
- A forward-drift digest (`test_<model>_forward_drift.py`) fails on any change to
  the SGLang function, a comment included. Read the SGLang diff before you
  update the digest; a changed branch gives wrong tokens only on routed steps.
- A launcher's cache key covers its module's sources, taken at import
  (`SOURCES = kernel_sources(__name__)`). Renaming or moving a kernel module
  recompiles every kernel in it.

**The PR test**

- `AMD PR test: failure (Not run ...)` is the placeholder every push gets until
  a maintainer adds `run-ci`. It is not a test failure, and re-running it does
  not test anything.
- The CI's scripts and `scripts/ci/models.py` come from the base branch. A PR
  that changes them is not tested by its own run, and a model the base branch's
  `models.py` does not list is not run: give its results by hand.
- The PR test fails a PR that changes an existing line of `.github/CODEOWNERS`.
  Add a new model's line; leave the others to an owner.
- Most packages have many open PRs against them. Moving or renaming a package
  conflicts with all of them: check the open PRs first, and ask before you do it.
- Before you push a follow-up commit, check the PR is still open. A commit
  pushed to a branch whose PR was already squash-merged does not reach `main`.

**Running on a GPU box**

- Check what is already on the GPUs before a GPU test (a server someone else
  started may hold all of them), and say so if you could not run it.
- Set `HSA_DISABLE_COREDUMP_ON_EXCEPTION=1` for any GPU test: a fault otherwise
  writes a core dump per rank into the working directory. Stage files by name,
  never `git add -A`, where GPU tests ran.
- DeepSeek-V4.x decode graph capture fails in AITER's MoE without
  `AITER_BF16_FP8_MOE_BOUND=0`. A model's recipe under `test/e2e/` has the
  environment its server needs; start from it, not from memory.
- The CI nodes are MI355X. A model whose launches cover only MI350X
  (MiniMax-M3.1-Flash) gets its unit and kernel tests there and no serving test.
- A fault-injection site number names a wait by its order in the kernel. It
  moves whenever a wait is added or removed.

**Measuring**

- A per-launch gain in the kernel harness often does not show in serving: the
  harness reads weights warm and serving reads them cold, and a step ends with
  its last workgroup, not the average one.
- A speed number from earlier in the day is not a baseline. Re-run the baseline
  next to the candidate.
- GSM8K can pass while speculative acceptance halves. Check acceptance, with
  simulated acceptance off, for any change that is not bitwise.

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
  (`peer.py`), the plan and kernel cache key (`plan.py`), timeline stamps.
- **ISA directories do not overlap.** A file under `gfx950/` does not branch on
  another ISA or import from `gfx1250/`. When a new ISA needs a kernel another
  has, copy it and change the copy, so each can be tuned or removed alone; the
  model picks the directory once, from `common/arch.py`. A few Muse Spark files
  still branch on `GFX1250`; do not add more.
- Do not patch SGLang internals from this package. To replace an SGLang op from
  the plugin, check the first call against SGLang's bit for bit, agree on the
  verdict across ranks, and keep SGLang's op where they disagree
  (`deepseek_v41/glue/` is the reference).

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

Never fall back silently, and never return tokens from a failed step.

### Environment variables

The aim is that a user turns the monokernels on with `--enable-amd-monokernel`
and needs no other setting.

- Do not add an environment variable that would always be set the same way. If
  the new path should always run, make it the only path and delete the old one.
- Remove the debug and A/B switches you used while developing before the PR
  merges. Values found by a tuning sweep become constants or per-shape tables.
- A test hook enables test-only behavior; serving never sets it. The shared ones
  are `SGLANG_AMD_MONO_CHECK` (each covered layer against SGLang's own, eager
  only), `SGLANG_AMD_MONO_FAULT_INJECT` (a stalled wait, for the fail-stop
  tests) and `SGLANG_AMD_MONO_TIMELINE` (per-workgroup stage stamps). New ones
  take the `SGLANG_AMD_MONO_` prefix.
- If the model needs an SGLang or AITER environment variable, declare it in the
  spec's `Requirements` so that startup names it when it is missing.

Many existing variables are tuning switches left from development. They are
being cleaned up; do not add more like them.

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

- New source files start with the SPDX header used across the package.
- History and measurements belong in the PR, not in comments.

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
- Keep PRs small. Port each change onto current `main` and measure it alone
  there; numbers from another stack stay with that stack. Keep enabling a TP
  size or a model separate from a speed change.
- A new model adds, in the same PR: its entries in `SPECS`, its unit, kernel and
  serving tests and its recipe under `test/e2e/`, its entry in
  `scripts/ci/models.py`, a `README.md` in its package, one row in the README's
  supported-models table, and one line in `.github/CODEOWNERS` naming its owner.
  The CI's scripts come from the base branch, so until that entry merges the
  author gives the model's results by hand.

### Reporting results

- Report only tests that ran, on the hardware they name. Say which cases were
  skipped or not run. A pass on MI355X does not qualify MI350X, and a pass at
  one TP size or width does not qualify another.
- Never weaken an assertion, loosen a tolerance, swap in synthetic inputs or
  change a baseline to make a test pass. Find the cause.

## 3. CI test guide

| | Unit tests | Kernel tests | Serving tests |
| --- | --- | --- | --- |
| Location | `test/unit/` | `test/kernels/` | `test/e2e/` |
| Runs on | a GitHub-hosted CPU runner, then a GPU node | the CI's MI355X nodes | the CI's MI355X nodes |
| Started by | every push to a PR | the `run-ci` label | the `run-ci` label |
| Checks | the specs' admission and refusals, the SGLang contract, the digests | each launch against SGLang's reference ops | routing, KL against prefill, GSM8K, the fault stop |

[scripts/ci/README.md](scripts/ci/README.md) has the stages, the tiers, which
models a PR runs (`scripts/ci/models.py`), the nightly and weekly runs, and the
gate. In short, with `run-ci` the PR test runs, for each model the PR touches:
the server check, the serving tests, the kernel tests and timing scripts, then
GSM8K with the monokernels on and off and the speed test against the base
branch. It fails on a failing test, a server that logs no routing, a significant
GSM8K loss with the monokernels on, or a median TPOT more than 5% worse than
the base branch at a covered concurrency.

### What a change must add

- **Unit tests** run without a GPU and without weights. Cover the spec's
  admission and each refusal reason, the plan and its widths, and the SGLang
  contract.
- **Kernel tests** compare each launch with SGLang's reference ops at every TP
  size and every width the spec declares (a PR run samples the widths; the
  nightly sweeps them). Add a test of the graph replay across widths, and of the
  fail-stop: inject a stall on one rank and require every rank to stop.
- **Serving tests** launch the model's recipe with and without
  `--enable-amd-monokernel` and check that the covered steps are routed, the
  logprobs against prefill, and task accuracy.
- A setup the CI nodes cannot serve (MI350X, a checkpoint not staged) keeps its
  tests in the tree. Run them by hand on the hardware they name and attach the
  results to the PR.

### Verifying a kernel or forward change

If the change touches kernel or forward code, read
[docs/verification.md](docs/verification.md) before you measure anything: the
verification ladder (which check gates which, and when a bitwise result lets you
skip the accuracy rungs) and the comparison protocol for accuracy and speed.

## 4. Maintaining this guide

`CLAUDE.md` loads this file into every agent session, so every line here is paid
for in every session. Keep it to what an agent would get wrong without it.

- **An agent got something wrong:** add one line to [Gotchas](#gotchas), with
  what goes wrong and what to do instead. Do not rewrite a section to fix one
  failure.
- **Before adding a line, ask:** would an agent get this wrong without it? If
  the model already does it, or the code or a test already says it, leave it out.
- **State the goal, not the command sequence.** Agents do better with "port the
  change onto current `main` and measure it alone" than with a list of commands.
- **Long or conditional material goes in a file of its own**, linked from
  [Read these when](#read-these-when) with the condition that should send an
  agent there. Per-model detail goes in the model package's `README.md`.
- **Write entries from failures that happened**, in this repository or its CI.
  Do not have an agent generate a section from first principles.
