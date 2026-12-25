#!/usr/bin/env bash
# Downloads what the last scheduled nightly handed on, its `nightly-state` artifact, if one
# of the last ten did: failures.json and known-good.json. Only scheduled runs are read:
# any PR can upload an artifact of that name. Needs GH_TOKEN (actions: read) and GH_REPO.
set -euo pipefail

runs="$(gh run list -w nightly-amd.yml -e schedule -s completed -L 10 --json databaseId -q '.[].databaseId')"
for run in $runs; do
    n="$(gh api "repos/$GH_REPO/actions/runs/$run/artifacts?name=nightly-state" --jq .total_count)"
    [[ "$n" != 0 ]] || continue
    gh run download "$run" -n nightly-state
    break
done
