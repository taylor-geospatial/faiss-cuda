#!/usr/bin/env bash
# Submit one sbatch job per (variant, python) pair so all 8 builds run in parallel.
# Usage: scripts/submit_matrix.sh [--account ACCOUNT]
#
# Each job lands in logs/<jobid>.out/.err with job-name faiss-cuda-<variant>-<py>.
set -euo pipefail

ACCOUNT=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --account) ACCOUNT="$2"; shift 2 ;;
        *) echo "Unknown arg: $1" >&2; exit 1 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

VARIANTS=(cuda12 cuda13)
PY_VERSIONS=(3.11 3.12 3.13 3.14)

mkdir -p "$REPO_DIR/logs"

account_flag=()
[[ -n "$ACCOUNT" ]] && account_flag=(--account "$ACCOUNT")

submitted=()
for variant in "${VARIANTS[@]}"; do
    for py in "${PY_VERSIONS[@]}"; do
        pytag="${py//./}"
        jobname="faiss-${variant}-py${pytag}"
        jobid=$(sbatch \
            "${account_flag[@]}" \
            --job-name="$jobname" \
            --export="ALL,VARIANTS=${variant},PY_VERSION=${py}" \
            "$SCRIPT_DIR/rails.sbatch" \
            | grep -oE '[0-9]+')
        echo "Submitted $jobname → job $jobid"
        submitted+=("$jobid")
    done
done

echo
echo "All jobs submitted: ${submitted[*]}"
echo "Watch with: squeue -u $USER -j $(IFS=,; echo "${submitted[*]}")"
