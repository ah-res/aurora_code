#!/usr/bin/env bash
set -euo pipefail

# Skip-aware non-encoded IRL MKCT-NQS-ELPH launcher.
# It reuses the encoded-suite Huang-Rhys relative cutoff and only runs
# molecules that do not already have the target non-encoded spectrum CSV.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-/home/ah494165/miniforge3/envs/KPNQS/bin/python}"

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/run_nonencoded_irl_mkct_nqs_elph_from_encoded_hr.py" "$@"
