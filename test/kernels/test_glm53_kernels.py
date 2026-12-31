"""The GLM-5.3 gfx950 layer launch on random weights in SGLang's layouts (RFC
#43949), under torchrun at TP2, TP4 and TP8 (``glm53/check_layer.py``), at every width
the spec builds at that TP size: each launch kind finishes on every rank with no error
word and the same output, on the bf16 and the E4M3 MLA cache, and writes exactly its
live rows' cache rows (none of a pad row's); a step of 2 to 4 requests' verify rows
equals a 4-row launch of each request (FP8 and MXFP4 MLPs, and MXFP4 experts on
MXFP8 rows up to the rows they are served at); a graph of the model
order's first launches, and of layer 0, the dense layers, the first MoE layers and
the tail, replays the eager step bitwise, for one request a row and for verify rows;
every selected token of a row past 2048 keys is a pair tagged with its indexer
launch's tag that holds the slot the launch publishes; a dense layer's MLP and the tail's
logits are within the spec's bounds against f32 references, and fail them with a
scale or the final norm off; layer 0 from the token ids equals the dense launch fed
the gathered embedding rows; every indexer row's list is the exact top-k of the
launch's scores in the selection's order (``glm53/check_topk.py``), on random, tied,
zero and recency-heavy index caches, at about 8K and 300K keys (and for layer 0 and
a dense layer at 8K and 128K); and each NextN (MTP draft) launch equals the plain
launch of its kind fed its own entry rows, bitwise, with its entry within its
bounds, its step tables equal to the torch ops, and a draft step's graph replaying
bitwise (``glm53/check_nextn.py``). With MXFP4 MLPs: each
launch kind's MLP against the AITER ops SGLang runs (``glm53/check_mxfp4.py``), the
cache writes, the graph replays and the NextN launches as above. At TP2 with A4W4
weights, the MTP verify launches of widths 8 and 12 (MTP4 chains, and MTP6 chains
with pad rows): the dense layers, the shared and indexer layers and the tail write
only their live rows' caches, tag their selections and replay the eager step; the
experts, routed slots repeated across rows included, within the AITER ops; and each
row's exact top-k at about 8K and 100K keys on random and tied caches."""

import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import psutil
import torch
from sglang.test.test_utils import CustomTestCase, terminate_and_kill_process_tree

from sgl_amd_mono.glm53 import spec as glm53


def _gfx950_gpus() -> int:
    if not (torch.cuda.is_available() and torch.version.hip):
        return 0
    if "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        return 0
    return torch.cuda.device_count()


def _visible_gpus(count: int) -> list[str]:
    """Device tokens to slice for child processes' ``HIP_VISIBLE_DEVICES``."""
    env = os.environ.get("HIP_VISIBLE_DEVICES") or os.environ.get(
        "CUDA_VISIBLE_DEVICES"
    )
    if env:
        devs = [d.strip() for d in env.split(",") if d.strip()]
        if len(devs) < count:
            raise RuntimeError(
                f"need {count} GPUs, but visible device mask has only {len(devs)}: {env!r}"
            )
        return devs[:count]
    return [str(i) for i in range(count)]


_BATCH_TAG_ENV = "_GLM53_BATCH_TAG"


def _kill_tagged_workers(job_tag: str, wait_s: float = 5.0) -> None:
    """Kill and wait for any surviving process carrying ``job_tag`` in its environ,
    catching separate-session elastic workers even if the agent exited immediately."""
    self_pid = os.getpid()
    deadline = time.monotonic() + wait_s
    while True:
        victims = []
        for p in psutil.process_iter(["pid"]):
            if p.pid == self_pid:
                continue
            try:
                if (
                    p.environ().get(_BATCH_TAG_ENV) == job_tag
                    and p.is_running()
                    and p.status() != psutil.STATUS_ZOMBIE
                ):
                    p.kill()
                    victims.append(p)
            except psutil.Error:
                continue
        if not victims:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        psutil.wait_procs(victims, timeout=min(remaining, 0.5))


def _kill_proc_group_and_wait(proc: subprocess.Popen, wait_s: float = 5.0) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        return
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        try:
            os.killpg(proc.pid, 0)
        except (ProcessLookupError, PermissionError):
            return
        time.sleep(0.05)


def _stop_torchrun(
    proc: subprocess.Popen,
    job_tag: str,
    *,
    terminate_timeout: float = 10.0,
) -> None:
    """Terminate a torchrun agent and any detached elastic workers before releasing GPUs."""
    if proc.poll() is None:
        terminate_and_kill_process_tree(proc, terminate_timeout=terminate_timeout)
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)
    _kill_tagged_workers(job_tag)
    _kill_proc_group_and_wait(proc)


def _run_torchrun_batch(
    jobs: list[tuple[int, Path, list[str], str]],
    *,
    base_port: int = 29630,
    extra_env: dict[str, str] | None = None,
    timeout: float = 3600.0,
    total_gpus: int | None = None,
) -> list[tuple[str, int]]:
    """Run ``(tp, script, args, label)`` torchrun jobs, packing concurrent jobs onto
    disjoint ``HIP_VISIBLE_DEVICES`` slices and distinct ``--master-port``s.
    Returns ``[(label, returncode)]`` in submission order."""
    if not jobs:
        return []
    avail_gpus = _gfx950_gpus() if total_gpus is None else total_gpus
    max_tp = max(tp for tp, *_ in jobs)
    if avail_gpus < max_tp:
        raise RuntimeError(f"need at least {max_tp} gfx950 GPUs, found {avail_gpus}")
    free_gpus = _visible_gpus(avail_gpus)
    pending = [
        (i, tp, script, args, label) for i, (tp, script, args, label) in enumerate(jobs)
    ]
    active: list[tuple[int, str, list[str], subprocess.Popen, object, float, str]] = []
    results: dict[int, tuple[str, int]] = {}
    base_env = {**os.environ, **(extra_env or {})}
    # Child processes receive explicit HIP_VISIBLE_DEVICES slices; drop inherited
    # CUDA_VISIBLE_DEVICES so ROCm/PyTorch never sees conflicting masks.
    base_env.pop("CUDA_VISIBLE_DEVICES", None)

    def _start(idx, tp, script, args, label, slice_gpus):
        job_tag = f"glm53-{os.getpid()}-{idx}-{time.monotonic_ns()}"
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            f"--nproc-per-node={tp}",
            f"--master-port={base_port + idx}",
            str(script),
            *args,
        ]
        env = {
            **base_env,
            "HIP_VISIBLE_DEVICES": ",".join(slice_gpus),
            _BATCH_TAG_ENV: job_tag,
        }
        spool = (
            None
            if (len(jobs) == 1 or tp >= avail_gpus)
            else tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
        )
        try:
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=spool,
                stderr=subprocess.STDOUT if spool is not None else None,
                start_new_session=True,
            )
        except BaseException:
            if spool is not None:
                spool.close()
            raise
        active.append(
            (idx, label, slice_gpus, proc, spool, time.monotonic() + timeout, job_tag)
        )

    try:
        while pending or active:
            launched = True
            while launched:
                launched = False
                for pos, (idx, tp, script, args, label) in enumerate(pending):
                    if tp <= len(free_gpus):
                        slice_gpus = free_gpus[:tp]
                        del free_gpus[:tp]
                        pending.pop(pos)
                        _start(idx, tp, script, args, label, slice_gpus)
                        launched = True
                        break
            assert active, f"no GPU slice fits remaining jobs: {pending}"
            still_active = []
            finished_any = False
            now = time.monotonic()
            for idx, label, slice_gpus, proc, spool, deadline, job_tag in active:
                rc = proc.poll()
                timed_out = False
                if rc is None and now >= deadline:
                    _stop_torchrun(proc, job_tag, terminate_timeout=10.0)
                    rc = 124
                    timed_out = True
                if rc is None:
                    still_active.append(
                        (idx, label, slice_gpus, proc, spool, deadline, job_tag)
                    )
                    continue
                finished_any = True
                if rc != 0 and not timed_out:
                    _stop_torchrun(proc, job_tag, terminate_timeout=5.0)
                free_gpus.extend(slice_gpus)
                if spool is not None:
                    spool.seek(0)
                    text = spool.read()
                    spool.close()
                    if text:
                        sys.stdout.write(text)
                        sys.stdout.flush()
                results[idx] = (f"{label} (timed out)" if timed_out else label, rc)
            active = still_active
            if not finished_any and active:
                time.sleep(0.2)
    finally:
        for _, _, _, proc, spool, _, job_tag in active:
            _stop_torchrun(proc, job_tag, terminate_timeout=5.0)
            if spool is not None:
                spool.close()

    return [results[i] for i in range(len(jobs))]


CHECK = Path(__file__).with_name("glm53") / "check_layer.py"
TOPK = Path(__file__).with_name("glm53") / "check_topk.py"
NEXTN = Path(__file__).with_name("glm53") / "check_nextn.py"
MXFP4 = Path(__file__).with_name("glm53") / "check_mxfp4.py"
# the widths the spec builds at each TP size for decode and MTP4 (TP2's MTP widths 8
# and 12 on A4W4 weights: TestMonoGlm53Tp2WideKernels)
WIDTHS = {2: "4", 4: "2,4,8,12", 8: "2,4,8,12,16"}
# Fast PR gate (MONO_CI_PR_FAST=1) checks served TP8 at widths 2 (S < 4), 12
# (NATIVE_FP4_ROWS[8]), and 16 (max). Nightly and run-ci-full
# (MONO_CI_QUICK_KERNELS=1) check every TP size at its first and last width;
# weekly sweeps every width.
_PR_FAST = os.environ.get("MONO_CI_PR_FAST") == "1"


def _widths() -> dict[int, str]:
    if os.environ.get("MONO_CI_PR_FAST") == "1":
        return {8: "2,12,16"}
    if os.environ.get("MONO_CI_QUICK_KERNELS"):
        return {
            tp: ",".join(dict.fromkeys((rows.split(",")[0], rows.split(",")[-1])))
            for tp, rows in WIDTHS.items()
        }
    return WIDTHS


@unittest.skipIf(_gfx950_gpus() < 8, "needs 8 gfx950 GPUs")
class TestMonoGlm53Kernels(CustomTestCase):
    def _jobs(
        self,
        *args: str,
        script: Path = CHECK,
        min_rows: int = 1,
        max_rows=None,
    ) -> list[tuple[int, Path, list[str], str]]:
        """Build ``(tp, script, args, label)`` jobs for every TP size with at least
        one width in ``[min_rows, cap]``."""
        out = []
        for tp, widths in _widths().items():
            cap = (max_rows or {}).get(tp, 16)
            rows = ",".join(w for w in widths.split(",") if min_rows <= int(w) <= cap)
            if not rows:
                continue
            out.append(
                (tp, script, ["--rows", rows, *args], f"{' '.join(args)} at TP{tp}")
            )
        return out

    def _run(self, jobs: list[tuple[int, Path, list[str], str]]) -> None:
        for label, rc in _run_torchrun_batch(jobs):
            self.assertEqual(rc, 0, label)

    def _check(self, *args: str, script: Path = CHECK) -> None:
        self._run(self._jobs(*args, script=script))

    def test_each_launch_kind_writes_its_rows(self):
        # the last row a pad row
        self._check(
            "--kind",
            "shared,index,dense,embed",
            "--kv",
            "bf16,fp8",
            "--rowsets",
            "p1",
            "--writes",
        )

    def test_graph_replays_equal_the_eager_step(self):
        # 3 shared launches, an indexer launch, 3 shared, an indexer launch
        self._check(
            "--kind",
            "model",
            "--launches",
            "8",
            "--replays",
            "20",
            "--rowsets",
            "p0,v4",
        )

    def test_graph_replays_with_the_dense_layers_and_the_tail(self):
        # layer 0 from the tokens, 2 dense launches, 3 shared, an indexer launch and
        # the tail
        self._check(
            "--kind", "full", "--launches", "7", "--replays", "20", "--rowsets", "p1,v4"
        )

    def test_a_wide_step_s_rows_equal_4_row_launches_on_them(self):
        # each run of 4 rows of a wider step against a 4-row launch on them, bitwise:
        # one request a row (decode, the CI recipe's step) and 4 verify rows a
        # request, on the bf16 and the E4M3 MLA cache, and on FP8 and MXFP4 MLPs; and
        # GLM-5.2's MXFP4 experts on MXFP8 rows, whose wide steps' down (DEDUP)
        # against the 4-row launch's per-row one, up to the rows they are served at.
        # Widths <= 4 do not enter check_split, so filter them out (min_rows=5).
        jobs = []
        for kv, mlp, cap in (
            ("bf16,fp8", (), None),
            ("fp8", ("--mxfp4",), None),
            ("fp8", ("--mxfp4", "--native-fp4"), glm53.NATIVE_FP4_ROWS),
        ):
            jobs.extend(
                self._jobs(
                    "--kind",
                    "model",
                    "--launches",
                    "4",
                    "--rowsets",
                    "p0,v4",
                    "--kv",
                    kv,
                    "--split-check",
                    "4",
                    *mlp,
                    min_rows=5,
                    max_rows=cap,
                )
            )
        self._run(jobs)

    def test_dense_mlp_within_its_bounds(self):
        self._check(
            "--kind", "dense", "--kv", "bf16,fp8", "--rowsets", "p0,p1", "--check-dense"
        )

    def test_layer_0_from_the_tokens_equals_the_dense_launch(self):
        self._check(
            "--kind", "embed", "--launches", "1", "--rowsets", "p0,p1", "--check-embed"
        )

    def test_tail_logits_within_their_bounds(self):
        self._check("--kind", "head", "--launches", "0", "--check-head")

    def test_selected_tokens_carry_the_launch_tag(self):
        self._check("--kind", "index", "--check-tags", "--rowsets", "p0,v4")

    def test_the_nextn_launches_equal_the_plain_ones_on_their_entry(self):
        self._check("--kv", "bf16,fp8", script=NEXTN)

    def test_indexer_selects_the_exact_top_k(self):
        jobs = [
            *self._jobs("--pos", "8447,300000", script=TOPK),
            # layer 0 from the tokens and a dense layer: the same indexer stages
            *self._jobs("--kind", "embed", "--pos", "8447,131071", script=TOPK),
        ]
        self._run(jobs)

    def test_mxfp4_mlps_within_the_aiter_ops(self):
        self._check("--kind", "shared,index,dense", script=MXFP4)

    def test_mxfp4_launches_write_their_rows_and_replay(self):
        self._check(
            "--kind",
            "shared,index,dense,embed",
            "--rowsets",
            "p1",
            "--writes",
            "--mxfp4",
        )

    def test_mxfp8_rows_launches_write_their_rows_and_replay(self):
        # GLM-5.2's Quark checkpoint: MXFP4 experts on MXFP8 rows (the FP4 MFMA), as
        # served (up to spec.NATIVE_FP4_ROWS); the dense layers and the NextN layer
        # keep FP8 experts
        def jobs_for(*args):
            return self._jobs(
                *args, "--mxfp4", "--native-fp4", max_rows=glm53.NATIVE_FP4_ROWS
            )

        jobs = [
            *jobs_for(
                "--kind",
                "shared,index",
                "--kv",
                "bf16,fp8",
                "--rowsets",
                "p1",
                "--writes",
            ),
            *jobs_for(
                "--kind",
                "model",
                "--launches",
                "8",
                "--replays",
                "20",
                "--rowsets",
                "p0,v4",
            ),
            *jobs_for(
                "--kind",
                "full",
                "--launches",
                "7",
                "--replays",
                "20",
                "--rowsets",
                "p1,v4",
            ),
            *jobs_for("--kind", "index", "--check-tags", "--rowsets", "p0,v4"),
        ]
        self._run(jobs)

    def test_mxfp4_nextn_launches_equal_the_plain_ones_on_their_entry(self):
        self._check("--mxfp4", script=NEXTN)


@unittest.skipIf(_PR_FAST, "TP2 wide kernels run on nightly/weekly or with run-ci-full")
@unittest.skipIf(_gfx950_gpus() < 2, "needs 2 gfx950 GPUs")
class TestMonoGlm53Tp2WideKernels(CustomTestCase):
    def _run_widths(self, script, cases, *args):
        jobs = [
            (
                2,
                script,
                ["--rows", str(width), "--rowsets", rowset, "--kv", "fp8", *args],
                f"{script.name} w{width} {rowset} {' '.join(args)}",
            )
            for width, rowset in cases
        ]
        results = _run_torchrun_batch(
            jobs,
            base_port=29632,
            extra_env={"HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1"},
        )
        for (width, rowset), (label, rc) in zip(cases, results):
            with self.subTest(width=width, rowset=rowset):
                self.assertEqual(rc, 0, label)

    def test_wide_verify_chains_write_only_live_rows_and_replay(self):
        self._run_widths(
            CHECK,
            ((8, "v4,v6p2"), (12, "v4,v6,v6p6")),
            "--kind",
            "full",
            "--launches",
            "7",
            "--mxfp4",
            "--writes",
            "--check-tags",
            "--replays",
            "5",
        )

    def test_the_wide_moe_matches_aiter(self):
        self._run_widths(MXFP4, ((8, "v6p2"), (12, "v6")), "--kind", "index")

    def test_packed_slots_with_repeated_experts_match_aiter(self):
        self._run_widths(
            MXFP4,
            ((8, "v4,v6p2"), (12, "v6")),
            "--kind",
            "shared",
            "--similar",
            "0.05",
        )

    def test_exact_topk_for_wide_verify_chains(self):
        self._run_widths(
            TOPK,
            ((8, "v4,v6p2"), (12, "v4,v6")),
            "--pos",
            "8447,100351",
            "--caches",
            "random,ties",
            "--mxfp4",
        )


if __name__ == "__main__":
    unittest.main()
