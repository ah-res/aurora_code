#!/usr/bin/env bash
# Benchmark encoded ELPH VMC sampled-SR spectra versus post-init VMC steps.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-/home/ubuntu/miniconda3/envs/mkct/bin/python}"
MOL_NAME="${MOL_NAME:-N2}"
BASIS="${BASIS:-sto-3g}"
ACTIVE_ELECTRONS="${ACTIVE_ELECTRONS:-10}"
ACTIVE_ORBITALS="${ACTIVE_ORBITALS:-8}"
BACKEND="${BACKEND:-pyscf}"
NQS_DEVICE="${NQS_DEVICE:-cuda}"
ELPH_ENCODER_STRATEGY="${ELPH_ENCODER_STRATEGY:-svd}"
ELPH_ENCODER_BACKEND="${ELPH_ENCODER_BACKEND:-cupy}"

MOLECULE_TAG="${MOLECULE_TAG:-${MOL_NAME}_${BASIS//[^A-Za-z0-9]/}_${ACTIVE_ELECTRONS}_${ACTIVE_ORBITALS}_${BACKEND}}"
RESULT_ROOT="${RESULT_ROOT:-result/${MOLECULE_TAG}_sr_vmc_epoch_benchmark_sr0_001}"
LOG_ROOT="${LOG_ROOT:-result/logs/${MOLECULE_TAG}_sr_vmc_epoch_benchmark0_001}"

# Override from the environment, e.g.
#   EPOCH_GRID="0 25 50 75 100 150" bash py_scripts/benchmark_h2o_sr_vmc_epochs.sh
EPOCH_GRID="${EPOCH_GRID:-0 25 50 75 100 150 200}"

mkdir -p "${RESULT_ROOT}" "${LOG_ROOT}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${RESULT_ROOT}/.matplotlib}"
mkdir -p "${MPLCONFIGDIR}"

run_index=0
for vmc_epochs in ${EPOCH_GRID}; do
    run_index=$((run_index + 1))
    run_label="${MOLECULE_TAG}_sr_exact1000_vmc${vmc_epochs}"
    run_result_root="${RESULT_ROOT}/${run_label}"
    log_file="${LOG_ROOT}/$(printf '%02d' "${run_index}")_${run_label}.log"

    echo "[$(date --iso-8601=seconds)] Running ${run_label}; log=${log_file}"
    if ! "${PYTHON_BIN}" -u py_scripts/main_total.py \
        --mol-name "${MOL_NAME}" \
        --basis "${BASIS}" \
        --active-electrons "${ACTIVE_ELECTRONS}" \
        --active-orbitals "${ACTIVE_ORBITALS}" \
        --backend "${BACKEND}" \
        --nqs-device "${NQS_DEVICE}" \
        --elph-nqs-backend vmc \
        --elph-vmc-phonon-parameterization modewise \
        --elph-vmc-exact-init-epochs 1000 \
        --elph-vmc-train-epochs "${vmc_epochs}" \
        --elph-vmc-optimizer sampled-sr \
        --elph-vmc-sr-damping 1e-3 \
        --elph-vmc-sr-max-update-norm 1 \
        --elph-encoder-strategy "${ELPH_ENCODER_STRATEGY}" \
        --elph-encoder-backend "${ELPH_ENCODER_BACKEND}" \
        --result-root "${run_result_root}" \
        --run-label "${run_label}" \
        "$@" \
        > "${log_file}" 2>&1; then
        echo "[$(date --iso-8601=seconds)] FAILED ${run_label}; showing tail of ${log_file}" >&2
        tail -80 "${log_file}" >&2 || true
        exit 1
    fi
    echo "[$(date --iso-8601=seconds)] Finished ${run_label}"
done

echo "Benchmark complete. Results: ${RESULT_ROOT}; logs: ${LOG_ROOT}"
