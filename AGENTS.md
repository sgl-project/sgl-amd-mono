# Agent guide

This repository holds the AMD monokernels of SGLang. It is an SGLang general
plugin: `sgl_amd_mono/__init__.py` maps each HF architecture to a spec (`SPECS`),
which SGLang imports only under `--enable-amd-monokernel`. The spec admits or
refuses the setup, builds the kernels after the model loads, and runs the steps
it covers; every other step runs SGLang's own code.

Terms: a **launch** is one persistent kernel launch, whose workgroups take tasks
from the layer's **stages** and wait on flags that other workgroups and GPUs
publish (a **hand-off**); **stock** is the step as SGLang runs it without the
monokernels; a **width** is the row count a launch is built for.

## Read these when

| When you are | Read |
| --- | --- |
| changing kernel or forward code, or measuring anything | [docs/verification.md](docs/verification.md) |
| changing `scripts/ci/` or a workflow, or reading a PR test result | [scripts/ci/README.md](scripts/ci/README.md) |
| working on one model | its `spec.py` docstring, its package `README.md` if it has one, its recipe `test/e2e/<model>_server.py` |
| adding a model | the nearest existing model's package, then [Pull request](#pull-request) |

## Gotchas

Each of these has cost a contributor or an agent time here.

**Shared code and shared architectures**

- A change to `kimi_k3/` is a change to Kimi-K3.1: `kimi_k31` imports Kimi-K3's
  kernels and builds its spec on Kimi-K3's. Test both.
- Two models can share one HF architecture. DeepSeek-V4-Pro and V4.1 are told
  apart by model type in `SPECS`; MiniMax-M3.1-Flash is registered under the
  MiniMax-M3 architectures and refuses any other checkpoint. A new model on a
  shared architecture must refuse the checkpoints it does not serve.
- A forward-drift digest (`test_<model>_forward_drift.py`) fails on any change
  to the SGLang function, a comment included. Read the SGLang diff before you
  update the digest: a changed branch gives wrong tokens only on routed steps.
- A launcher's cache key covers its module's sources, taken at import
  (`SOURCES = kernel_sources(__name__)`). Moving or renaming a kernel module
  recompiles every kernel in it.

**The PR test**

- `AMD PR test: failure (Not run ...)` is the placeholder every push gets until
  a maintainer adds `run-ci`. It is not a test failure, and re-running it tests
  nothing.
- The CI's scripts and `scripts/ci/models.py` come from the base branch. A PR
  that changes them is not tested by its own run, and a model the base branch's
  `models.py` does not list is not run: give its results by hand.
- The PR test fails a PR that changes an existing line of `.github/CODEOWNERS`.
  Add a new model's line; leave the others to an owner.
- Most packages have many open PRs against them, and moving or renaming one
  conflicts with all of them. Check the open PRs and ask first.
- A commit pushed to a branch whose PR was already squash-merged does not reach
  `main`. Check the PR is still open before a follow-up push.

**On a GPU box**

- Check what is already on the GPUs before a GPU test; a server someone else
  started may hold all of them. If you could not run a test, say so.
- Set `HSA_DISABLE_COREDUMP_ON_EXCEPTION=1` for any GPU test: a fault otherwise
  writes a core dump per rank into the working directory. Stage files by name.
- Take a server's flags and environment from its recipe under `test/e2e/`, not
  from memory. DeepSeek-V4.x, for one, fails decode graph capture in AITER's MoE
  without `AITER_BF16_FP8_MOE_BOUND=0`.
- The CI nodes are MI355X. A model whose launches cover only MI350X
  (MiniMax-M3.1-Flash) gets its unit and kernel tests there and no serving test.

**Measuring**

- A per-launch gain in the kernel harness often does not show in serving: the
  harness reads weights warm and serving reads them cold, and a step ends with
  its last workgroup, not the average one.
- A speed number from earlier in the day is not a baseline. Re-run it next to
  the candidate.

## 1. Dev guide

### What belongs here

A model's forward and kernels, and its speculative-decoding steps and the glue
around them, live here: they are large, specific to one model and change often.
SGLang keeps only the interface (`sglang.kernels.plugin_kernels.amd`,
`sglang.srt.kernel_plugins.amd`).

A small general optimization (the scheduler, PD disaggregation, graph capture,
an AITER op, a copy removed) goes to SGLang as an ordinary PR, on wherever it
applies and not behind a switch.

### Package layout

- One package per model, `sgl_amd_mono/<model>/`, flat: `__init__.py` (the HF
  config constants), `spec.py` (admission, build, forward), `draft.py` where the
  draft's steps run on the kernels, `check.py` (the per-layer check mode) and one
  directory per ISA (`gfx950/`, `gfx1250/`) with the kernels, the layout and
  `runner.py`. Models differ: read the package first, and copy the nearest model
  rather than starting blank (`deepseek_v41/` runs two launches a layer,
  `glm53/` and `glm53_flash/` one).
- `common/` is the device runtime every model shares: the guard, epochs, the
  mailbox, peer memory, the plan and cache key, timeline stamps.
- ISA directories do not overlap. A file under `gfx950/` does not branch on
  another ISA or import from `gfx1250/`; copy a kernel and change the copy. A few
  Muse Spark files still branch on `GFX1250`; do not add more.
- Do not patch SGLang internals. To replace an SGLang op, check the first call
  against SGLang's bit for bit, agree on the verdict across ranks, and keep
  SGLang's op where they disagree (`deepseek_v41/glue/` is the reference).

### The SGLang contract

The package reads SGLang by name, so an SGLang refactor can break it. A module
that imports from `sglang` lists every name it reads in `SGLANG_READS`, by file
(`"new.py|old.py"` for a file that moved, `f(p)` for a parameter, `"x"` for a
string literal). `test/unit/test_contract.py` checks them on CPU against the
installed SGLang.

### Where a path runs

Decide where a path runs from what it needs, in code: the ISA, the TP size, the
widths it was built for, the layouts it reads. `DeviceLimits` and `Requirements`
state what the kernels are built for, never the subset a benchmark used.

- A setup that cannot be served is refused at startup with every reason
  (`config_disable_reasons` before the weights load, `model_disable_reasons`
  after).
- A step that cannot be served runs SGLang's code, decided from the CUDA graph
  key alone so every rank decides alike.
- A width where the launch loses to stock is not in the spec's widths. The
  fastest design depends on batch size: one launch a layer at small batches,
  fused launches around stock GEMMs at medium ones, stock beyond.

### Environment variables

A user turns the monokernels on with `--enable-amd-monokernel` and needs no
other setting.

- Do not add a variable that would always be set one way: make the path the only
  path. Remove debug and A/B switches before the PR merges; a tuned value becomes
  a constant or a per-shape table. Many existing variables are such leftovers.
- Test hooks, which serving never sets: `SGLANG_AMD_MONO_CHECK` (each covered
  layer against SGLang's, eager only), `SGLANG_AMD_MONO_FAULT_INJECT` (a stalled
  wait) and `SGLANG_AMD_MONO_TIMELINE` (stage stamps per workgroup).
- An SGLang or AITER variable the model needs goes in the spec's `Requirements`,
  so startup names it when it is missing.

### Invariants

A reviewer checks each of these on every kernel PR:

- **Reader-scope release and acquire.** A hand-off publishes at the scope of its
  reader: device (`CM_DEV`) between workgroups, system (`CM_SYS`) between GPUs.
  No blanket fence.
- **Bounded, trapping waits.** Every wait on another workgroup or GPU runs
  inside the guard, with a deadline below SGLang's watchdog. A failed wait flags
  every peer and stops the launch on every rank; no step returns tokens after
  one.
- **Ranks decide alike.** Routing, fallback and fault decisions depend only on
  state every rank shares, or are agreed across ranks first.
- **Stateless launches.** Every launch argument is a per-width buffer and
  counters are indexed by the epoch, so an eager step cannot change what a graph
  replay reads.
- **Built at load.** Every covered width is allocated and compiled at build.
  Nothing compiles or allocates inside a step or during graph capture.
- **In-place weights.** The kernels read the weights SGLang loaded. A copy in
  another layout or precision is made once at build and logged.
- **Declared numerics.** A stage is bitwise identical to the stock op, differs
  only in reduction order, or changes the arithmetic on purpose. Say which in the
  spec's `Numerics` bounds and in the PR. Every rank's all-reduce output is the
  same bits.

## 2. Contribution guide

### The flow

1. If the change needs an SGLang interface or model support, open that SGLang PR
   first and link it. Keep `main` here working with SGLang `main` at every step:
   add the new interface, move this package to it, then remove the old one.
2. Open the PR against `main` with its unit, kernel and serving tests, after
   `pre-commit run --all-files` and `pytest test/unit`.
3. A maintainer adds `run-ci` (`run-ci-extra` for a change to attention, the KV
   cache or long sequences). Read the `AMD PR test` status and its PR comment.
4. Squash-merge after a code owner from `.github/CODEOWNERS` approves.

### Pull request

- Title: `[Type] scope: Title` or `[Type] [HARDWARE] scope: Title`, with Type one
  of Feat, Fix, Refactor, Perf, Doc, Test, CI, Chore. A workflow checks it.
- Name the SGLang commit or PR the change was tested against. For kernel or
  forward code, give accuracy with the monokernels on and off on the same
  server, and per-user decode speed on and off, including past the largest width.
- Keep PRs small. Port each change onto current `main` and measure it alone
  there. Keep enabling a TP size or a model separate from a speed change.
- A new model adds, in one PR: its `SPECS` entries, its unit, kernel and serving
  tests, its recipe under `test/e2e/`, its entry in `scripts/ci/models.py`, a
  `README.md` in its package, one row in the README's table, and one line in
  `.github/CODEOWNERS`.

### Reporting results

- Report only tests that ran, on the hardware they name, and say what was
  skipped. A pass on MI355X does not qualify MI350X; a pass at one TP size or
  width does not qualify another.
- Never weaken an assertion, loosen a tolerance, swap in synthetic inputs or
  change a baseline to make a test pass. Find the cause.

## 3. CI test guide

| | Unit tests | Kernel tests | Serving tests |
| --- | --- | --- | --- |
| Location | `test/unit/` | `test/kernels/` | `test/e2e/` |
| Runs on | a CPU runner, then a GPU node | the CI's MI355X nodes | the CI's MI355X nodes |
| Started by | every push to a PR | the `run-ci` label | the `run-ci` label |

A change adds:

- **Unit tests**, with no GPU and no weights: the spec's admission and each
  refusal reason, the plan and its widths, the SGLang contract.
- **Kernel tests**: each launch against SGLang's reference ops at every TP size
  and every width the spec declares, the graph replay across widths, and the
  fail-stop (a stall injected on one rank stops every rank).
- **Serving tests**: the model's recipe with and without
  `--enable-amd-monokernel`, checking that the covered steps are routed, the
  logprobs against prefill, and task accuracy.

A setup the CI nodes cannot serve keeps its tests in the tree: run them by hand
on the hardware they name and attach the results.

## 4. Maintaining this guide

`CLAUDE.md` loads this file into every agent session, so every line is paid for
every time. A sentence stays only if an agent would get it wrong without it.

- When an agent gets something wrong, add one line to [Gotchas](#gotchas): what
  goes wrong and what to do instead. Do not rewrite a section for one failure.
- State the goal, not the command sequence.
- Long or conditional material goes in its own file, linked from
  [Read these when](#read-these-when) with the condition that sends an agent
  there. Per-model detail goes in the package's `README.md`.
- Write entries from failures that happened here. A section an agent generates
  from first principles does not help the next agent.
