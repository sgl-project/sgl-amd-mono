#!/usr/bin/env bash
# The tree the PR test tests: the PR merged into its base branch, as after its merge.
#
# Usage: merge_pr.sh DIR REPO BASE_SHA PR_SHA
#   Makes DIR. Exits 3 when the two conflict, with the files that git names on stdout.
#
# The plan job runs it to tell that, and each cluster job on its node to get the tree: the
# same two commits give the same one. (GitHub's own test merge, refs/pull/N/merge, keeps
# the main it was made with when main moves on.) The nightly gives main twice, for main.
set -euo pipefail
# The files are a PR's, and this runs outside the container: no hook, filter or other
# setting of the host's git, and no file name in the log (it can hold a workflow command).
unset XDG_CONFIG_HOME
export HOME=/nonexistent GIT_CONFIG_NOSYSTEM=1 GIT_ATTR_NOSYSTEM=1

dir=$1 repo=$2 base=$3 pr=$4
git init -q "$dir"
# with their history: a merge starts from the last commit the two have in common
git -C "$dir" fetch -q "$repo" "$base" "$pr"
git -C "$dir" -c advice.detachedHead=false checkout -q "$base"
git -C "$dir" -c user.name=ci -c user.email=ci@localhost merge -q --no-edit "$pr" > /dev/null && exit 0
# a conflict leaves the merge open (of two directory renames, git names no file)
git -C "$dir" rev-parse -q --verify MERGE_HEAD > /dev/null || exit 1
git -C "$dir" -c core.quotePath=false diff --name-only --diff-filter=U
exit 3
