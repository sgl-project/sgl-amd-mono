#!/usr/bin/env bash
# Body of one slurm_launch.sh job: one model's checks on an MI355X node.
#
# An 8-GPU job holds the node whole; a smaller one shares it with other jobs of
# this CI. Each job runs in its own container, named after the job, that sees
# only the GPUs the scheduler gave the job (their render devices) and has its own
# network and IPC namespaces, so the servers' and the tests' fixed ports and
# shared memory cannot collide.
# The jobs share the node's checkpoint mirror and the dataset and pip caches.
#
# Fetches the PR and base commits onto node-local scratch (the shared home is too
# slow to hold checkouts), copies in the CI scripts the runner checked out from
# the base branch (so a PR cannot change what runs outside the container), starts
# the SGLang ROCm container and runs scripts/ci/run_model.py in it. The run's
# out/ (result.json, logs) goes back to $CI_RUN_DIR/out.tgz on shared storage.
#
# Environment (exported by slurm_launch.sh): CI_MODEL CI_CHECKS CI_MODE CI_HARNESS CI_REPO
# CI_PR CI_PR_SHA CI_BASE_SHA CI_IMAGE CI_NODE_SCRATCH CI_MODEL_ROOT CI_RUN_DIR
# CI_EXIT_FILE CI_GPUS CI_SPEED CI_SPEED_AFTER CI_KERNELS

exec 2>&1   # some schedulers' batch --output captures stdout only
set -uo pipefail

: "${CI_MODEL:?}" "${CI_HARNESS:?}" "${CI_REPO:?}" "${CI_PR_SHA:?}" "${CI_BASE_SHA:?}"
: "${CI_IMAGE:?}" "${CI_NODE_SCRATCH:?}" "${CI_MODEL_ROOT:?}" "${CI_RUN_DIR:?}" "${CI_EXIT_FILE:?}"
JOB_ID="${SLURM_JOB_ID:-${SPUR_JOB_ID:-$$}}"
# A fresh one per attempt: a requeued job must not run what the last attempt's
# container could have written.
WS="$(mkdir -p "$CI_NODE_SCRATCH" && mktemp -d "$CI_NODE_SCRATCH/job-$JOB_ID.XXXXXX")" || exit 1
CACHE="$CI_NODE_SCRATCH/cache"
NAME="sgl-amd-mono-ci-$JOB_ID"
# The CI's HF token (read access to gated datasets such as GPQA), if the runner
# account has one. Used once, before any PR code runs, to fill the dataset cache.
HF_TOKEN_FILE="${HF_TOKEN_FILE:-$HOME/.sgl_amd_mono_ci/hf_token}"
# The monokernel-off reference: the weekly run's off-side results that the PR test
# and the nightly compare against (run_model.py, /cache/monokernel_off_ref). On
# shared storage, since the weekly run that writes it and the jobs that read it can
# land on either node. The container mounts it directly (the shared home does not
# squash root): writable in a weekly run only (CI_MODE=weekly, the nightly workflow's
# Saturday or `weekly` run), read-only in the PR test and the nightly.
MONOKERNEL_OFF_REF_SHARED="${CI_SHARED_DIR:-$HOME/.sgl_amd_mono_ci}/monokernel_off_ref"
MONOKERNEL_OFF_REF_MOUNT=ro
[[ "${CI_MODE:-pr}" == weekly ]] && MONOKERNEL_OFF_REF_MOUNT=rw

CI_GPUS="${CI_GPUS:-8}"

echo "[mono-ci-job] start on $(hostname) job=$JOB_ID model=$CI_MODEL gpus=$CI_GPUS checks=${CI_CHECKS:-} image=$CI_IMAGE $(date -u +%FT%TZ)"

finish() {
    local rc=$?
    [[ -z "${CID:-}" ]] || docker rm -f "$CID" >/dev/null 2>&1 || true
    [[ -z "${NET:-}" ]] || docker network rm "$NET" >/dev/null 2>&1 || true
    # (out/ is the PR's to write: files only, as a link would name one of another job
    # or of the runner host, where this is unpacked and uploaded)
    [[ -L "$WS/out" ]] || (cd "$WS/out" && find . -type f -print0 | tar czf "$CI_RUN_DIR/out.tgz" --null -T -) 2>/dev/null || true
    # The container wrote as root; remove its files from inside one (never pulling).
    { docker image inspect "$CI_IMAGE" >/dev/null 2>&1 \
        && docker run --rm -v "$CI_NODE_SCRATCH:/s" "$CI_IMAGE" rm -rf "/s/${WS##*/}" >/dev/null 2>&1; } \
        || rm -rf "$WS" 2>/dev/null || true
    echo "$rc" > "$CI_EXIT_FILE"
    echo "[mono-ci-job] exit $rc $(date -u +%FT%TZ)"
}
trap finish EXIT
set -e

checkout() {  # DIR SHA: the commit's tree, fetched by SHA (a fork's PR head via refs/pull)
    git init -q "$1"
    git -C "$1" fetch -q --depth 1 "$CI_REPO" "$2" \
        || git -C "$1" fetch -q "$CI_REPO" "refs/pull/${CI_PR:?}/head"
    git -C "$1" -c advice.detachedHead=false checkout -q "$2"
    echo "[mono-ci-job] $(basename "$1"): $(git -C "$1" log -1 --format='%h %s')"
}

mkdir -p "$WS/out" "$WS/harness/scripts" "$CACHE"
[[ "${CI_SPEED:-with}" != only ]] || tar xzf "$CI_SPEED_AFTER" -C "$WS/out"
cp -a "$CI_HARNESS" "$WS/harness/scripts/ci"

# The model's checkpoints, mirrored to local disk: shared storage reads too slowly
# to load servers from. A mirror is redone when its source's config or index
# changes; the container sees the mirror at the checkpoint's path (models.py's).
# A checkpoint kept elsewhere on the cluster is named in the runner account's
# CHECKPOINT_SOURCES file, one "<path in models.py> <where it is>" a line.
MIRROR="$CI_NODE_SCRATCH/models"
CHECKPOINT_SOURCES="${CHECKPOINT_SOURCES:-$HOME/.sgl_amd_mono_ci/checkpoint_sources}"
mkdir -p "$MIRROR$CI_MODEL_ROOT"
# Jobs on a node share the mirror: a job holds a shared lock on each of its
# checkpoints while it runs, and one that has to copy a checkpoint takes its lock
# exclusively, so it waits for the jobs that read it. A job holds the
# checkpoint's gate while it takes that lock, so jobs that come later wait behind
# a copy instead of keeping it from ever starting.
mirror() {
    local path=$1 dst="$MIRROR$1" src stamp lock gate
    mkdir -p "$MIRROR/.locks$path"
    exec {gate}> "$MIRROR/.locks$path/.gate" {lock}> "$MIRROR/.locks$path/.lock"
    flock -x "$gate"
    # (|| true: no sources file is fine, and a failed substitution would end the job under set -e)
    src="$(awk -v p="$path" '$1 == p {print $2; exit}' "$CHECKPOINT_SOURCES" 2>/dev/null || true)"
    src="${src:-$path}"
    if [[ ! -d "$src" ]]; then
        # downloaded straight to the mirror, or not on the cluster
        [[ -d "$dst" ]] || echo "[mono-ci-job] no checkpoint at $src"
    else
        stamp="$(stat -c '%n %s %Y' "$src"/config.json "$src"/*.index.json 2>/dev/null || true)"
        if [[ ! -f "$dst/.mirror" || "$(cat "$dst/.mirror")" != "$stamp" ]]; then
            flock -x "$lock"
            echo "[mono-ci-job] mirroring $src to $dst $(date -u +%FT%TZ)"
            mkdir -p "$dst"
            rm -f "$dst/.mirror"
            # -L: a hub-cache snapshot is symlinks into its blobs. .cache: huggingface-cli's
            # download metadata, not always readable by others
            rsync -aL --delete --exclude .mirror --exclude .cache "$src/" "$dst/"
            echo "$stamp" > "$dst/.mirror"
            echo "[mono-ci-job] mirrored $src $(date -u +%FT%TZ)"
        fi
    fi
    flock -s "$lock"
    exec {gate}>&-
}
# CI_MODEL=all with CI_STAGE_ONLY: every checkpoint the library supports
if [[ "$CI_MODEL" == all ]]; then
    paths="$(python3 "$WS/harness/scripts/ci/models.py" checkpoints)"
else
    paths="$(python3 "$WS/harness/scripts/ci/models.py" paths "$CI_MODEL")"
fi
# in one order, so that two jobs never wait on each other's locks
for path in $(printf '%s\n' $paths | sort -u); do
    mirror "$path"
done
# CI_STAGE_ONLY=1: fill the mirror and stop (staging a node ahead of the CI)
[[ -n "${CI_STAGE_ONLY:-}" ]] && exit 0

checkout "$WS/pr" "$CI_PR_SHA"
checkout "$WS/base" "$CI_BASE_SHA"

mkdir -p "$MONOKERNEL_OFF_REF_SHARED"

# The containers and networks of this CI, and SGLang's containers, whose job ended
# without removing them (killed before its EXIT trap ran), and this job's own from before a requeue. A job that
# holds the node removes all of them. Otherwise other jobs of ours may be running
# on the node, so only a job that accounting reports ended (an empty answer may be
# a live job; a long state is cut to 10 characters). By ID, as a requeued job's
# new container has the old one's name.
remove_ended() {
    local kind id name state
    while read -r kind id name; do
        if [[ "$name" == "$NAME" ]]; then
            state="this job before a requeue"
        elif (( CI_GPUS == 8 )); then
            state="this job holds the node"
        else
            state="$(sacct -n -j "${name##*[-_]}" -o State 2>/dev/null </dev/null | awk 'NF {print $1; exit}' || true)"
            [[ "$state" =~ ^(COMPLETED|FAILED|CANCELLED|TIMEOUT|NODE_FAIL|OUT_OF_ME|PREEMPTED|BOOT_FAIL|DEADLINE) ]] || continue
        fi
        echo "[mono-ci-job] removing $kind $name ($id): $state"
        if [[ "$kind" == container ]]; then
            docker rm -f "$id" >/dev/null 2>&1 || true
        else
            docker network rm "$id" >/dev/null 2>&1 || true
        fi
    done < <({ docker ps -a --format 'container {{.ID}} {{.Names}}'
               docker network ls --format 'network {{.ID}} {{.Name}}'; } | grep -E ' (sgl-amd-mono-ci-|ci_sglang_)[0-9]+$')
}

# The GPUs the scheduler gave this job: the job's own /dev/dri holds only their
# render devices. The container is not in the job's cgroup, so it gets only these.
shopt -s nullglob
DEVICES=(/dev/dri/renderD*)
shopt -u nullglob
if (( ${#DEVICES[@]} != CI_GPUS )); then
    echo "ERROR: asked for $CI_GPUS GPUs, the job sees ${DEVICES[*]} (SPUR_JOB_GPUS=${SPUR_JOB_GPUS:-})"
    exit 1
fi
echo "[mono-ci-job] GPUs ${SPUR_JOB_GPUS:-} -> ${DEVICES[*]}"
# A running container of ours or of SGLang's CI that maps one of these GPUs belongs
# to no live job: a killed job's, which accounting may not report ended yet and
# which may hold no memory right now. Memory a removed container held can take a few
# seconds to drop.
for attempt in 1 2 3 4 5 6; do
    remove_ended
    busy=""
    running="$(docker ps -q --filter name='^(sgl-amd-mono-ci-|ci_sglang_)')"
    for c in $running; do
        # (one that cannot be inspected counts as mapping all of them)
        mapped=" $(docker inspect -f '{{range .HostConfig.Devices}}{{.PathOnHost}} {{end}}' "$c" 2>/dev/null || echo /dev/dri) "
        for dev in "${DEVICES[@]}"; do
            [[ "$mapped" == *" $dev "* || "$mapped" == *" /dev/dri "* ]] && busy+=" $dev:container-$c"
        done
    done
    for dev in "${DEVICES[@]}"; do
        d="/sys/class/drm/${dev##*/}/device"
        used=$(< "$d/mem_info_vram_used")
        total=$(< "$d/mem_info_vram_total")
        [[ "$used" =~ ^[0-9]+$ && "$total" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: cannot read $dev's memory"; exit 1; }
        (( used * 100 > total * 5 )) && busy+=" $dev:$((used >> 30))GiB"
    done
    [[ -z "$busy" ]] && break
    (( attempt == 6 )) && { echo "ERROR: this job's GPUs are in use:$busy"; docker ps -a; exit 1; }
    sleep 10
done

# The cluster's anonymous pulls share one egress IP that Docker Hub rate-limits.
if ! docker image inspect "$CI_IMAGE" >/dev/null 2>&1; then
    for wait in 60 120 240 480 0; do
        docker pull "$CI_IMAGE" && break
        [[ "$wait" == 0 ]] && { echo "cannot pull $CI_IMAGE"; exit 1; }
        echo "pull failed; retrying in ${wait}s"; sleep "$wait"
    done
fi

# Its own bridge network: on the default bridge, other jobs' containers could
# reach its servers and torchrun stores.
NET="$(docker network create "$NAME")"
CID="$(docker run -d --name "$NAME" --hostname "$(hostname)" --network "$NET" \
    --device /dev/kfd ${DEVICES[@]/#/--device } --group-add video \
    --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
    --shm-size 64g --ulimit memlock=-1 --ulimit stack=67108864 \
    -v "$WS:/ci" -v "$CACHE:/cache" -v "$MONOKERNEL_OFF_REF_SHARED:/cache/monokernel_off_ref:$MONOKERNEL_OFF_REF_MOUNT" \
    -v "$MIRROR$CI_MODEL_ROOT:$CI_MODEL_ROOT:ro" \
    -e HF_HOME=/cache/hf -e PIP_CACHE_DIR=/cache/pip \
    -e CI_MODEL_ROOT="$CI_MODEL_ROOT" -e CI_IMAGE="$CI_IMAGE" -e CI_PR_SHA="$CI_PR_SHA" -e CI_BASE_SHA="$CI_BASE_SHA" \
    -e MONO_CI_NUM_EXAMPLES -e MONO_CI_CONCURRENCY -e CI_EXTRA \
    -w /ci "$CI_IMAGE" sleep infinity)"

if [[ -s "$HF_TOKEN_FILE" ]]; then
    echo "[mono-ci-job] filling the gated dataset cache"
    docker exec --env-file <(printf 'HF_TOKEN=%s\n' "$(tr -d '[:space:]' < "$HF_TOKEN_FILE")") "$NAME" \
        bash -c 'pip install -q sgl-eval==0.1.3 && sgl-eval run gpqa --base-url http://127.0.0.1:9/v1 \
                 --model none --num-examples 1 --out-dir /tmp/warm >/dev/null 2>&1; true'
fi

RUN_MODEL=(python3 /ci/harness/scripts/ci/run_model.py
    --model "$CI_MODEL" --checks "${CI_CHECKS:?}" --mode "${CI_MODE:-pr}" --speed "${CI_SPEED:-with}" --pr /ci/pr --base /ci/base --out /ci/out --cache /cache)

[[ "${CI_SPEED:-with}" != only ]] || docker exec -i "$NAME" tar xf - -C / < "$CI_KERNELS" \
    || echo "[mono-ci-job] no compiled kernels from the job before this one"
rc=0
docker exec "$NAME" "${RUN_MODEL[@]}" || rc=$?
# 75 (run_model.py SPEED_LATER): the server-speed job is next, and holds a whole node.
# Only its container unpacks this, as the PR's code wrote it.
if [[ "$rc" == 75 ]]; then
    docker exec "$NAME" sh -c 'cd / && find root/.cache root/.flydsl sgl-workspace/aiter/aiter/jit tmp/sgl-amd-mono-cache-* \
        ! -type d -newer ci/harness -print0 2>/dev/null | tar cf - --null -T -' \
        > "$CI_KERNELS.part" && mv "$CI_KERNELS.part" "$CI_KERNELS" || rm -f "$CI_KERNELS.part"
fi
exit "$rc"
