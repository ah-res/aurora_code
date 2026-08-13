#!/usr/bin/env bash
set -euo pipefail

# Compatibility wrapper. The suite now force-retrains NQS and ELPH-NQS/VMC
# while still using 1000 supervised ELPH VMC exact-init warmstart epochs.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${SCRIPT_DIR}/run_large_systems_pi_suite.sh" "$@"
