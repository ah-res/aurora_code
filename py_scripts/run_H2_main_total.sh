#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/ubuntu/miniconda3/envs/mkct/bin/python}"
RESULT_ROOT="${RESULT_ROOT:-result/H2_main_total}"
LOG_ROOT="${LOG_ROOT:-${RESULT_ROOT}/logs}"
H2_RANGE="${H2_RANGE:-1 2 3 4}"

cd "${REPO_ROOT}"
mkdir -p "${LOG_ROOT}"

for n in ${H2_RANGE} ; do
    active_size=$((2 * n))
    mol_name="H2_${n}"
    run_label="${RUN_LABEL_PREFIX:-main_total}_${mol_name}"
    log_file="${LOG_ROOT}/${mol_name}.log"

    echo "Running ${mol_name}; log: ${log_file}"
    "${PYTHON_BIN}" -u py_scripts/main_total.py \
        --mol-name "${mol_name}" \
        --basis "${BASIS:-sto-3g}" \
        --active-electrons "${active_size}" \
        --active-orbitals "${active_size}" \
        --backend "${BACKEND:-pyscf}" \
        --result-root "${RESULT_ROOT}" \
        --run-label "${run_label}" \
        --xlim "${XLIM:-50.0}" \
        --n-points "${N_POINTS:-1000}" \
        --spectral-convergence "${SPECTRAL_CONVERGENCE:-1e-3}" \
        --phonon-cutoffs "${PHONON_CUTOFFS:-7}" \
        --encoded-phonon-levels "${ENCODED_PHONON_LEVELS:-4}" \
        --elph-nqs-init-epochs "${ELPH_NQS_INIT_EPOCHS:-100}" \
        --nqs-train-epochs "${NQS_TRAIN_EPOCHS:-3000}" \
        --elph-nqs-train-epochs "${ELPH_NQS_TRAIN_EPOCHS:-3000}" \
        "$@" \
        > "${log_file}" 2>&1
done

echo "Done. Results root: ${RESULT_ROOT}"
