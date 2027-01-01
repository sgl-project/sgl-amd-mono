# SPDX-License-Identifier: Apache-2.0
"""Compile a GLM-5.3 gfx942 launch without a GPU and read what it takes of the
target's budgets from its assembly: a workgroup's 64 KB of LDS, the 256 vector
registers, the stack. And, of a launch that splits its rows among the ranks, that the
stores of a list it pushes to the other ranks follow one another.

FlyDSL builds the launch for gfx942 as ``gfx942.runner`` builds it, in a process of
its own (the target is chosen when the package is imported), and LLVM writes its
assembly. Nothing is launched, so this says that the code fits the target, not that
it computes the layer.

``test/unit/test_glm53_gfx942_budget.py`` compiles the tightest launch of each kind
up to 8 rows (``TIGHTEST``) and every launch above 8 rows (``TIGHTEST_WIDE``) in
every unit test run, and ``test/kernels/test_glm53_gfx942_compile.py`` every launch
(``CELLS``).
"""

import json
import os
import re
import subprocess
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
# gfx942: a workgroup's LDS; the vector registers a wave of this package may use. A
# workgroup is 8 waves on a compute unit's 4 SIMDs, two waves a SIMD, and a SIMD's
# register file holds 512: vector registers and accumulators together, at most 256
LDS_BYTES = 64 * 1024
REGISTERS = 256
# The launches whose code keeps values on the stack (``scratch_load_*`` and
# ``scratch_store_*`` on the private segment): the tail past 8 rows, whose sweeps of
# 4 rows leave values there. No other launch has one.
STACK_USERS = {("head", 12), ("head", 16)}
# the most such instructions each of them has, by FlyDSL release; under a release
# not listed, the most it has under a listed one
STACK_USES = {
    "0.5.0": {("head", 12): 4, ("head", 16): 23},
    "0.5.5": {("head", 12): 16, ("head", 16): 31},
}
# The private segment a launch's descriptor reserves, in bytes, by FlyDSL release
# (its LLVM's choice): 0 where not listed. FlyDSL 0.5.0 reserves 20 bytes for layer
# 0's launch from the tokens at 2 rows; FlyDSL 0.5.5 for the three dense layers'
# launch at 2 rows. No instruction of them touches those bytes; the tails past 8
# rows use theirs. A launch on the bf16 MLA cache reserves what it reserves on the
# FP8 one (``ON_BF16``).
STACK_BYTES = {
    "0.5.0": {("embed", 2): 20, ("head", 12): 8, ("head", 16): 40},
    "0.5.5": {("dense3", 2): 20, ("head", 12): 20, ("head", 16): 56},
}
# GLM-5.3 (zai-org/GLM-5.3): 57 of the 78 layers reuse the previous layer's top-k; the
# vocabulary a rank at TP8; the served context
SHARED_LAYERS = 57
VOCAB_ROWS = 154880 // 8
CONTEXT = 1 << 20
# a dense layer's MLP at TP8: its 1536 intermediates a rank as 6 expert-shaped slices
DENSE_SLICES = 6
# the Glm53Build fields of a launch, as glm53/spec.py sets them for the FP8
# checkpoint: each kind of layer on the FP8 and on the bf16 MLA cache (``kv_fp8``, a
# field of every layer's build), and the tail
KINDS = {
    "shared": dict(launches_per_step=SHARED_LAYERS, kv_fp8=True),
    # the same layers on the bf16 MLA cache
    "shared_bf16": dict(launches_per_step=SHARED_LAYERS, kv_fp8=False),
    "head": dict(launches_per_step=1, head=True, vocab_rows=VOCAB_ROWS),
    # the layers that run their own indexer over the served context: every fourth MoE
    # layer from 6 and the dense layers 0 to 2
    "index": dict(
        launches_per_step=18, kv_fp8=True, with_indexer=True, index_max_seq=CONTEXT
    ),
    "index_bf16": dict(
        launches_per_step=18, kv_fp8=False, with_indexer=True, index_max_seq=CONTEXT
    ),
    # layer 0 from the step's tokens, then the dense layers 1 and 2
    "embed": dict(
        launches_per_step=1,
        kv_fp8=True,
        with_indexer=True,
        index_max_seq=CONTEXT,
        dense=DENSE_SLICES,
        tokens=True,
        vocab_rows=VOCAB_ROWS,
    ),
    "dense": dict(
        launches_per_step=2,
        kv_fp8=True,
        with_indexer=True,
        index_max_seq=CONTEXT,
        dense=DENSE_SLICES,
    ),
    # the three dense layers where layer 0 cannot start from the tokens: a dense
    # launch on SGLang's embedding rows (``admission.embed_reasons``)
    "dense3": dict(
        launches_per_step=3,
        kv_fp8=True,
        with_indexer=True,
        index_max_seq=CONTEXT,
        dense=DENSE_SLICES,
    ),
}
# the dense layers' three kinds on the bf16 MLA cache
KINDS.update(
    {
        f"{kind}_bf16": {**KINDS[kind], "kv_fp8": False}
        for kind in ("embed", "dense", "dense3")
    }
)
WIDTHS = (2, 4, 8, 12, 16)
# every launch gfx942 builds: (kind, rows)
CELLS = [(kind, rows) for kind in KINDS for rows in WIDTHS]
# the same layers on the bf16 MLA cache: the LDS they take on FP8, and a few vector
# registers more or fewer, as LLVM allocates them
ON_BF16 = {kind: kind[: -len("_bf16")] for kind in KINDS if kind.endswith("_bf16")}
# The launches above 8 rows, where the MoE stages half of each row's K in a CTA's LDS
# and keeps down's products out of it (``layout.COMPACT_ROWS``): every kind at 12 and
# at 16 rows (at 16 a launch that runs an indexer packs its arena, ``PACKED_ARENA``
# in the builder: the MoE one to fit, the dense ones for the one layout)
WIDER = {12: tuple(KINDS), 16: tuple(KINDS)}
# The LDS such a launch takes at most, in bytes: (one without an indexer, one that
# runs an indexer). The builder lays a launch's LDS out, so the bytes are the same
# under every FlyDSL release; a launch that takes more has given up room
WIDE_LDS = {12: (62080, 63024), 16: (65448, 64712)}
# The launch of each kind with the least room left in a budget up to 8 rows, which
# every unit test run compiles: at 8 rows a launch has 0.8% to 2.3% of the LDS left
# (8% and more at 4 rows). The tail is listed at 12 rows too, where it takes every
# register. Above 8 rows every launch is compiled (``TIGHTEST_WIDE``) and held to
# ``WIDE_LDS``.
# ``test_glm53_gfx942_compile.py`` checks the two lists against every launch's numbers.
TIGHTEST = [
    ("shared", 8),
    ("shared_bf16", 8),
    ("head", 8),
    ("head", 12),
    ("index", 8),
    ("index_bf16", 8),
    ("embed", 8),
    ("dense", 8),
    ("dense3", 8),
    ("embed_bf16", 8),
    ("dense_bf16", 8),
    ("dense3_bf16", 8),
]
# every other launch above 8 rows, which every unit test run compiles too: each kind
# at 12 and at 16 rows
TIGHTEST_WIDE = [
    (kind, rows)
    for rows, kinds in WIDER.items()
    for kind in kinds
    if (kind, rows) not in TIGHTEST
]
# From SPLIT_ROWS rows a launch that runs an indexer gives each row one rank
# (``layout.INDEX_RANK_ROWS``), and a row's rank pushes the row's list to the other
# ranks in parts. PUSH_STORES: the stores a pushing lane's code has for a part, for
# every two of its places a store of both and one of the first alone, which a list of
# an odd count takes for its last place (``layout.INDEX_PUSH_PARTS`` parts of the
# top-k's 2048 places; a lane's two-place stores are 128 places apart)
SPLIT_ROWS = 4
PUSH_STORES = 8

_COMPILE = r"""
import inspect, json, sys

from sgl_amd_mono.glm53.gfx942.runner import Glm53Build, build_launch

launch = build_launch(Glm53Build(**json.loads(sys.argv[1])))
names = [n for n in inspect.signature(launch.func).parameters if n != "stream"]
launch(*([0] * len(names)))
"""
# build without compiling: the builder lays a launch's LDS out, and refuses it, before
# FlyDSL traces anything
_BUILD = r"""
import json, sys

from sgl_amd_mono.glm53.gfx942.runner import Glm53Build, build_launch

said = {}
for name, key in json.loads(sys.argv[1]).items():
    try:
        build_launch(Glm53Build(**key))
        said[name] = "builds"
    except ValueError as e:
        said[name] = str(e)
print("BUILT " + json.dumps(said))
"""
REFUSED = r"gfx942: a workgroup needs (\d+) bytes of LDS, the target has 65536"


def key(kind: str, rows: int) -> dict:
    base = dict(rows=rows, tp=8, with_indexer=False, index_max_seq=0, fp8_shuffled=True)
    return {**base, **KINDS[kind]}


def env(work: Path) -> dict:
    """The environment of a process that builds for gfx942 without a GPU."""
    e = dict(os.environ)
    e.update(
        # the target, for the package and for FlyDSL (up to 0.5.0 it reads ARCH first)
        SGLANG_AMD_MONO_ARCH="gfx942",
        FLYDSL_GPU_ARCH="gfx942",
        ARCH="gfx942",
        COMPILE_ONLY="1",
        FLYDSL_DEBUG_DUMP_ASM="1",
        FLYDSL_DUMP_DIR=str(work / "dump"),
        FLYDSL_RUNTIME_ENABLE_CACHE="0",
        FLYDSL_RUNTIME_CACHE_DIR=str(work / "cache"),
        CUDA_VISIBLE_DEVICES="",
        HIP_VISIBLE_DEVICES="",
        PYTHONPATH=os.pathsep.join(
            p for p in (str(REPO), os.environ.get("PYTHONPATH")) if p
        ),
    )
    e.pop("SGLANG_AMD_MONO_BLOCKS", None)
    return e


def compile_launch(kind: str, rows: int, work: Path):
    """Compile one launch for gfx942: (return code, output, its assembly or None)."""
    work.mkdir(parents=True, exist_ok=True)
    run = subprocess.run(
        [sys.executable, "-c", _COMPILE, json.dumps(key(kind, rows))],
        env=env(work),
        cwd=work,
        capture_output=True,
        text=True,
        timeout=900,
    )
    isa = sorted((work / "dump").rglob("*_final_isa.s"))
    text = "\n".join(f.read_text(errors="replace") for f in isa) if isa else None
    return run.returncode, run.stdout + run.stderr, text


def compile_launches(cells, work: Path, jobs: int = 0) -> dict:
    """``compile_launch`` of each of ``cells``, a few processes side by side (a launch
    compiles on one core in half a minute): (kind, rows) -> its result."""
    jobs = jobs or max(1, min(8, (os.cpu_count() or 2) // 2))
    with ThreadPoolExecutor(jobs) as pool:
        done = pool.map(
            lambda cell: compile_launch(*cell, work / f"{cell[0]}_{cell[1]}"), cells
        )
        return dict(zip(cells, done))


def build_only(keys: dict, work: Path):
    """Build the launches of ``keys`` (name -> Glm53Build fields) in one process,
    without compiling: (return code, output, name -> "builds" or what the builder
    refused it with)."""
    work.mkdir(parents=True, exist_ok=True)
    run = subprocess.run(
        [sys.executable, "-c", _BUILD, json.dumps(keys)],
        env=env(work),
        cwd=work,
        capture_output=True,
        text=True,
        timeout=900,
    )
    built = re.search(r"(?m)^BUILT (.*)$", run.stdout)
    said = json.loads(built.group(1)) if built else {}
    return run.returncode, run.stdout + run.stderr, said


def _field(isa: str, name: str) -> int:
    return max(int(x) for x in re.findall(rf"\.amdhsa_{name}\s+(\d+)", isa))


def _named(isa: str, reg: str) -> int:
    """How many registers of a class the code names: the highest of ``v187`` and of
    the grouped ``v[184:187]`` an MFMA takes, plus one."""
    top = [int(x) for x in re.findall(rf"\b{reg}(\d+)\b", isa)]
    top += [int(hi) for _, hi in re.findall(rf"\b{reg}\[(\d+):(\d+)\]", isa)]
    return max((n for n in top if n < 256), default=-1) + 1


def _stack_uses(isa: str) -> int:
    """The instructions of the code that read or write the stack (the private
    segment, addressed as flat scratch on gfx942)."""
    return len(re.findall(r"(?m)^\s*scratch_(?:load|store)_\w+", isa))


def flydsl_release(version: str) -> str:
    """``major.minor.patch`` of a FlyDSL version string."""
    found = re.match(r"\d+\.\d+\.\d+", version)
    return found.group(0) if found else version


# FlyDSL 0.6.0 writes every launch's instructions as 0.5.5 does, and reserves the same
STACK_BYTES["0.6.0"] = STACK_BYTES["0.5.5"]
STACK_USES["0.6.0"] = STACK_USES["0.5.5"]


def taken(isa: str) -> tuple:
    """(LDS bytes, registers) a launch's assembly takes: the registers are its vector
    registers in whole groups of four, plus its accumulators."""
    vector, accumulators = _named(isa, "v"), _named(isa, "a")
    total = -(-vector // 4) * 4 + accumulators if accumulators else vector
    return _field(isa, "group_segment_fixed_size"), total


def splits(kind: str, rows: int) -> bool:
    """Whether the launch splits its rows among the ranks for index scoring."""
    return bool(KINDS[kind].get("with_indexer")) and rows >= SPLIT_ROWS


def pushed_together(isa: str) -> int:
    """The most stores to another GPU's memory that follow one another in a launch's
    assembly with no load from memory and no wait on memory between two of them:
    its 8- and 16-byte system-scope stores, which is how the places of a pushed list
    go (one place, or two, with their tags)."""
    best = run = 0
    for line in isa.splitlines():
        text = line.strip()
        if re.match(r"(?:buffer|global|flat)_load_|s_waitcnt\b.*\bvmcnt\(", text):
            run = 0
        elif re.match(r"buffer_store_dwordx[24]\b.*\bsc0 sc1$", text):
            run += 1
            best = max(best, run)
    return best


def assert_pushes_together(kind: str, rows: int, result) -> None:
    """In a compiled launch that splits its rows (``splits``) the stores a pushing
    lane's code has for a part of a list follow one another, with no load from
    memory and no wait for one between them. A wave's wait for a load covers every
    load and store it issued before the load: a store behind such a wait goes out
    once the stores ahead of it are done, and the other ranks' split waits that
    much longer for the list."""
    rc, out, isa = result
    assert rc == 0 and isa is not None, out[-3000:]
    together = pushed_together(isa)
    assert together >= PUSH_STORES, (
        f"{kind} at {rows} rows: at most {together} of the {PUSH_STORES} stores a "
        "pushing lane's code has for a part follow one another without a load or a "
        "wait on memory between them"
    )


def assert_fits(kind: str, rows: int, result, flydsl_version: str) -> None:
    """A compiled launch (``compile_launch``'s result) fits gfx942: LLVM had nothing
    to say, its LDS and registers are within the target's, it keeps nothing on the
    stack unless listed, and its descriptor agrees with its code."""
    rc, out, isa = result
    assert rc == 0 and isa is not None, out[-3000:]
    # LLVM reports an instruction the target lacks, or an LDS past its limit, and may
    # still write code: a clean log is part of "it compiles"
    said = re.findall(
        r"(?m)^.*(?:error:|LLVM ERROR|requires target feature|Cannot select).*$", out
    )
    assert not said, said[:4]
    # by the chip alone: FlyDSL 0.6.0's LLVM names the target "amdgpu9.42-...", where
    # 0.5.5's names it "amdgcn-..."
    assert re.search(r'\.amdgcn_target "[^"\n]*-amd-amdhsa-unknown-gfx942"', isa)
    lds, total = taken(isa)
    assert lds <= LDS_BYTES, f"{kind} at {rows} rows: {lds} bytes of LDS"
    if rows in WIDE_LDS:
        most = WIDE_LDS[rows][bool(KINDS[kind].get("with_indexer"))]
        assert lds <= most, (
            f"{kind} at {rows} rows: {lds} bytes of LDS, more than the {most} such "
            "a launch takes (WIDE_LDS)"
        )
    vector, accumulators = _named(isa, "v"), _named(isa, "a")
    assert total <= REGISTERS, (
        f"{kind} at {rows} rows: {vector} vector registers and {accumulators} "
        "accumulators (values the allocator could not keep in a vector register)"
    )
    # the stack: what the code does with it, then what the descriptor reserves
    stack, uses = _field(isa, "private_segment_fixed_size"), _stack_uses(isa)
    release = flydsl_release(flydsl_version)
    if (kind, rows) in STACK_USERS:
        assert uses and stack, (
            f"{kind} at {rows} rows is listed as keeping values on the stack: "
            f"{uses} instructions use it, {stack} bytes are reserved"
        )
        listed = {
            name: most[kind, rows]
            for name, most in STACK_USES.items()
            if (kind, rows) in most
        }
        most = listed.get(release, max(listed.values()))
        assert uses <= most, (
            f"{kind} at {rows} rows: {uses} instructions read or write the stack "
            f"under FlyDSL {release}, more than the {most} of STACK_USES"
        )
    else:
        assert not uses, (
            f"{kind} at {rows} rows: {uses} instructions read or write the stack "
            f"(spills; {stack} bytes reserved)"
        )
    if release in STACK_BYTES:
        on_fp8 = (ON_BF16.get(kind, kind), rows)
        assert stack == STACK_BYTES[release].get(on_fp8, 0), (
            f"{kind} at {rows} rows: {stack} bytes of stack reserved under FlyDSL "
            f"{release} ({uses} instructions use it)"
        )
    elif stack:
        warnings.warn(
            f"{kind} at {rows} rows reserves {stack} bytes of stack under FlyDSL "
            f"{release}, whose sizes are not pinned (STACK_BYTES)",
            stacklevel=2,
        )
    # the descriptor agrees with the registers counted in the code
    assert vector <= _field(isa, "next_free_vgpr") <= -(-vector // 4) * 4
