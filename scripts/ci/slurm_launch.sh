#!/usr/bin/env bash
# Run one model's checks as a Slurm job on one of the CI's nodes.
#
# The GitHub runner lives on a cluster host that can submit Slurm jobs (a login node
# or a runner VM) and does no GPU work. This
# script submits slurm_job.sh for the GPUs the model needs (models.py job_gpus), and
# server-speed as a second job on a whole node when that is fewer than 8, streams the
# job's log into the step output, unpacks the job's out/ into $CI_RESULTS, and
# exits non-zero only when the job itself failed to run (the test outcome is in
# result.json, which report.py judges). The job fetches the commits under test
# itself; from here it takes only this directory, the base branch's CI scripts.
#
# Usage: slurm_launch.sh MODEL CHECKS   (CHECKS: the job's checks, comma-separated;
#        see run_model.py --checks. Not needed with CI_STAGE_ONLY)
#
# Runner environment (its .env):
#   SLURM_PARTITION, SLURM_ACCOUNT, SLURM_QOS
#   CI_NODE_SCRATCH  node-local directory for the checkouts, model mirror and cache
#   CI_MODEL_ROOT    the checkpoints' root on shared storage (models.py's paths)
# Job environment (the workflow): CI_IMAGE, CI_PR, CI_PR_SHA, CI_BASE_SHA (the PR's
#   merge-base), CI_RESULTS (where to unpack the results; default
#   $GITHUB_WORKSPACE/results/MODEL), CI_MODE (pr, the default; nightly or weekly:
#   CI_PR_SHA = CI_BASE_SHA = main)
# Optional: TIME_LIMIT (default 16:00:00), CI_SHARED_DIR (default ~/.sgl_amd_mono_ci),
#           SUBMIT_ATTEMPTS (default 3)
#
# The cluster's Slurm-compatible scheduler needs some care: the batch log is read
# back by offset from shared storage, a job held before it starts is resubmitted,
# one empty queue answer is not "finished", the time limit must be HH:MM:SS, and
# the exit-code file may take a minute to show over NFS.

set -euo pipefail

MODEL="${1:?usage: slurm_launch.sh MODEL CHECKS}"
CHECKS="${2:-}"
if [[ -z "$CHECKS" && -z "${CI_STAGE_ONLY:-}" ]]; then
    echo "usage: slurm_launch.sh MODEL CHECKS" >&2
    exit 2
fi
: "${SLURM_PARTITION:?set in the runner environment}"
: "${SLURM_ACCOUNT:?set in the runner environment}"
: "${SLURM_QOS:?set in the runner environment}"
: "${CI_NODE_SCRATCH:?set in the runner environment}"
: "${CI_MODEL_ROOT:?set in the runner environment}"
: "${CI_IMAGE:?}" "${CI_PR_SHA:?}" "${CI_BASE_SHA:?}"
CI_RESULTS="${CI_RESULTS:-${GITHUB_WORKSPACE:?}/results/$MODEL}"
TIME_LIMIT="${TIME_LIMIT:-16:00:00}"
SUBMIT_ATTEMPTS="${SUBMIT_ATTEMPTS:-3}"
if [[ ! "$TIME_LIMIT" =~ ^([0-9]+-)?[0-9]+:[0-9]{2}:[0-9]{2}$ ]]; then
    echo "ERROR: TIME_LIMIT must be HH:MM:SS or D-HH:MM:SS (got '$TIME_LIMIT')" >&2
    exit 2
fi

# The CI's nodes are crsuse2-m2m-v3-060 and v3-123, kept for it, and v3-010 and
# v3-022, shared with SGLang's scheduled MI35x jobs (a few short jobs a day). The
# partition is also Miles' CI's, so keep the scheduler off its nodes.
SLURM_EXCLUDE=crsuse2-m2m-v3-025,crsuse2-m2m-v3-090
# An 8-GPU job takes a whole node (--exclusive), whichever of the four is free. A
# smaller job asks for its GPUs only and shares v3-022 or v3-123 with others; the
# other two are kept for 8-GPU jobs, so that small jobs packed on every node cannot
# keep them from ever finding a whole one (SGLang's jobs treat v3-010 the same way).
WHOLE_NODE_ONLY=crsuse2-m2m-v3-010,crsuse2-m2m-v3-060

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CI_GPUS="$(python3 "$SCRIPT_DIR/models.py" gpus "$MODEL")"
# server-speed gates on a few percent of TPOT: no neighbours on the node. For a
# model of fewer GPUs it is a job of its own, after one that runs the other checks
# (run_model.py --speed). This script runs once for each: CI_SPEED_AFTER, set for
# the second, is the first one's out.tgz.
CI_SPEED=with
if [[ -n "${CI_SPEED_AFTER:-}" ]]; then
    CI_SPEED=only CI_GPUS=8
elif (( CI_GPUS < 8 )); then
    CI_SPEED=later
fi
SPEED_LATER=75   # run_model.py's exit code when server-speed has to run
if (( CI_GPUS == 8 )); then
    SBATCH_GPUS=(--exclusive --gres=gpu:8 --exclude="$SLURM_EXCLUDE")
else
    SBATCH_GPUS=(--gres="gpu:$CI_GPUS" --exclude="$SLURM_EXCLUDE,$WHOLE_NODE_ONLY")
fi
# The workflow's cleanup step cancels by this name.
JOB_NAME="sgl-amd-mono-ci-${GITHUB_RUN_ID:-0}-${MODEL}"
RUN_DIR="${CI_SHARED_DIR:-$HOME/.sgl_amd_mono_ci}/runs/${JOB_NAME}-${GITHUB_RUN_ATTEMPT:-1}${CI_SPEED_AFTER:+-speed}"
rm -rf "$RUN_DIR"
mkdir -p "$RUN_DIR"
# The node reads the CI scripts from shared storage; the runner's own disk may be local.
cp -r "$SCRIPT_DIR" "$RUN_DIR/ci"

# Read by slurm_job.sh; sbatch exports the submitting environment.
export CI_MODE="${CI_MODE:-pr}" CI_MODEL="$MODEL" CI_CHECKS="$CHECKS" CI_HARNESS="$RUN_DIR/ci" CI_RUN_DIR="$RUN_DIR"
export CI_REPO="${CI_REPO:-${GITHUB_SERVER_URL:-https://github.com}/${GITHUB_REPOSITORY:-sgl-project/sgl-amd-mono}}"
export CI_EXIT_FILE="$RUN_DIR/exit_code" CI_NODE_SCRATCH CI_PR="${CI_PR:-}" CI_GPUS CI_SPEED
# What the first job compiled, for the server-speed job's container to start from.
CI_KERNELS="${CI_SPEED_AFTER:-$RUN_DIR/out.tgz}"
export CI_KERNELS="${CI_KERNELS%/*}/kernels.tar"

JOB_ID=""
cleanup() {
    rm -f "$CI_KERNELS"
    if [[ -n "$JOB_ID" && ! -f "$CI_EXIT_FILE" ]]; then
        echo "Cancelling cluster job $JOB_ID"
        scancel "$JOB_ID" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM

LOG_OFFSET=0
stream_log() {  # print what the job appended to $LOG since the last call
    local size
    size="$(stat -c %s "$LOG" 2>/dev/null || echo 0)"
    if (( size > LOG_OFFSET )); then
        # One process, no pipe: `tail | head` takes SIGPIPE, which pipefail and
        # set -e turn into the launcher's exit.
        dd if="$LOG" bs=64K iflag=skip_bytes,count_bytes skip="$LOG_OFFSET" \
            count="$((size - LOG_OFFSET))" status=none || true
        LOG_OFFSET="$size"
    fi
}

wait_for_exit_file() {  # up to 90s; listing the directory forces a fresh NFS lookup
    local _
    for _ in $(seq 1 18); do
        ls "$RUN_DIR" > /dev/null 2>&1 || true
        [[ -s "$CI_EXIT_FILE" ]] && return 0
        sleep 5
    done
    return 1
}

job_state() {  # "<STATE> <REASON>", or empty if neither the controller nor accounting knows the job
    local s
    s="$(scontrol show job "$1" 2>/dev/null \
        | awk '{for (i = 1; i <= NF; i++) if ($i ~ /^(JobState|Reason)=/) {sub(/^[^=]*=/, "", $i); printf "%s ", $i}}' || true)"
    # scontrol forgets a finished job, and sometimes answers empty for a live one:
    # ask accounting before calling it gone.
    # (-n and -o only: the cluster's sacct takes no -X or -P)
    [[ -n "${s// }" ]] || s="$(sacct -n -j "$1" -o State 2>/dev/null | awk 'NF {print $1; exit}' || true)"
    echo "$s"
}

collect() {
    local out="$RUN_DIR/out.tgz"
    # (a server-speed job that left none: what the job before it found still counts)
    [[ -s "$out" ]] || out="${CI_SPEED_AFTER:-$out}"
    mkdir -p "$CI_RESULTS"
    tar xzf "$out" -C "$CI_RESULTS" 2>/dev/null || echo "no results from the job"
    rm -rf "$CI_RESULTS/job.log"
    cat ${CI_SPEED_AFTER:+"${CI_SPEED_AFTER%/*}"/attempt*.log} "$LOG" > "$CI_RESULTS/job.log" 2>/dev/null || true
}

for attempt in $(seq 1 "$SUBMIT_ATTEMPTS"); do
    LOG="$RUN_DIR/attempt${attempt}.log"
    : > "$LOG"
    rm -f "$CI_EXIT_FILE"
    JOB_ID="$(sbatch --parsable -p "$SLURM_PARTITION" -A "$SLURM_ACCOUNT" -q "$SLURM_QOS" \
        -N1 "${SBATCH_GPUS[@]}" -t "$TIME_LIMIT" \
        -J "$JOB_NAME" --output "$LOG" "$CI_HARNESS/slurm_job.sh")"
    JOB_ID="${JOB_ID%%;*}"
    echo "Submitted job $JOB_ID (attempt $attempt/$SUBMIT_ATTEMPTS): model=$MODEL gpus=$CI_GPUS checks=$CHECKS image=$CI_IMAGE"

    LOG_OFFSET=0
    misses=0
    started=0
    while true; do
        sleep 15
        stream_log
        # The job writes its exit code last; COMPLETING can linger after that.
        [[ -f "$CI_EXIT_FILE" ]] && break
        read -r state reason <<< "$(job_state "$JOB_ID")" || true
        case "${state:-}" in
            PENDING)
                misses=0
                # Slurm: JobHeldUser / JobHeldAdmin; Spur: JobHoldMaxRequeue
                if [[ "${reason:-}" == JobHold* || "${reason:-}" == JobHeld* ]]; then
                    echo "Job $JOB_ID held ($reason) before starting; cancelling"
                    scancel "$JOB_ID" 2>/dev/null || true
                    break
                fi ;;
            RUNNING|CONFIGURING|COMPLETING) misses=0; started=1 ;;
            # Unknown to both for 5 minutes: gone. Breaking early would cancel a live job.
            "") misses=$((misses + 1)); (( misses >= 20 )) && break ;;
            *) break ;;
        esac
    done
    if [[ "${state:-}" == PENDING ]]; then
        sleep 5          # held before starting: no exit code is coming
    else
        wait_for_exit_file || true
    fi
    stream_log           # also picks up the last lines of the log

    if [[ -s "$CI_EXIT_FILE" ]]; then
        rc="$(tr -dc 0-9 < "$CI_EXIT_FILE")"
        if [[ "$CI_SPEED" == later && "$rc" == "$SPEED_LATER" ]]; then
            echo "Job $JOB_ID ran the other checks; server-speed runs next, alone on a node"
            exec env CI_SPEED_AFTER="$RUN_DIR/out.tgz" bash "$SCRIPT_DIR/slurm_launch.sh" "$MODEL" "$CHECKS"
        fi
        collect
        echo "Job $JOB_ID finished with exit code ${rc:-unknown}"
        exit "${rc:-1}"
    fi
    if (( started )) || grep -q '^\[mono-ci-job\] start' "$LOG"; then
        collect
        echo "ERROR: job $JOB_ID started but ended (${state:-gone} ${reason:-}) without writing an exit code" >&2
        exit 1
    fi
    echo "Job $JOB_ID never started (${state:-gone} ${reason:-}); resubmitting"
    JOB_ID=""
done
[[ -z "${CI_SPEED_AFTER:-}" ]] || collect
echo "ERROR: no job started after $SUBMIT_ATTEMPTS attempts" >&2
exit 1
