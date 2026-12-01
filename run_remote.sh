#!/usr/bin/env bash
# Run an experiment of this bundle on a remote compute host instead of a local machine.
#
# The FE jobs are small but relentless, and there is no reason to load a local machine with
# them. With the same ccx version the numbers are the same: exp9 reproduces on both hosts to the
# last printed digit, which is itself worth knowing for a paper about reproducibility.
#
#   ./run_remote.sh experiments.exp9_experimental_validation
#   ./run_remote.sh experiments.exp6_haftka_walsh
#
# Results are copied back into code/experiments/_out/ so the local tree stays authoritative.
set -euo pipefail

MODULE="${1:?usage: run_remote.sh <python.module.path>}"
# Host to run on, and remote directory. They used to be hard-wired to the home host: parametrised on
# 2026-08-26 for the public release, because a tool that is published must not carry around
# the network topology of whoever wrote it.
REMOTE="${CCX_REMOTE:?set CCX_REMOTE to an ssh host with CalculiX installed, e.g. CCX_REMOTE=mybox}"
# ⚠️ No quotes inside ${:-}: they stayed LITERAL, the tilde was not expanded by the remote and the
# `cd` failed for anyone who did not set CCX_REMOTE_DIR -- i.e. with the default, always.
RDIR="${CCX_REMOTE_DIR:-composite-opt-code}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "==> sync -> ${REMOTE}"
rsync -az --delete --exclude '_out' --exclude '__pycache__' "${HERE}/" "${REMOTE}:${RDIR}/"

echo "==> run ${MODULE} on ${REMOTE}"
ssh "${REMOTE}" "cd ${RDIR} && CCX_BIN=/usr/bin/ccx python3 -m ${MODULE}"

echo "==> fetch results"
rsync -az "${REMOTE}:${RDIR}/experiments/_out/" "${HERE}/experiments/_out/" 2>/dev/null || true
echo "done: results in code/experiments/_out/"
