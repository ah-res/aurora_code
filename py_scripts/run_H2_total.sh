#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

eval "$(~/miniforge3/bin/conda shell.zsh hook)"
conda activate KPNQS

cd "${REPO_ROOT}"

METHODS=(MKCT MKCT-NQS MKCT-NQS-ELPH)
RUN_OUTPUT_ROOT="${RUN_OUTPUT_ROOT:-${SCRIPT_DIR}/H2_total_outputs}"
ELPH_FULL_PHONON_LEVELS="${ELPH_FULL_PHONON_LEVELS:-3}"
ELPH_ENCODED_PHONON_LEVELS="${ELPH_ENCODED_PHONON_LEVELS:-2}"
ELPH_VMC_PHONON_CUTOFF="${ELPH_VMC_PHONON_CUTOFF:-3}"

# Use the same phonon cutoff for VMC and enumerated ELPH runs so spectra are comparable.
ELPH_ARGS=(
    --phonon-cutoffs "${ELPH_VMC_PHONON_CUTOFF}"
)

# Keep VMC defaults explicit so this total run is reproducible from the log file.
VMC_ARGS=(
    --elph-nqs-backend vmc
    --elph-nqs-vmc-samples "${ELPH_NQS_VMC_SAMPLES:-10000}"
    --elph-nqs-vmc-samples-max "${ELPH_NQS_VMC_SAMPLES_MAX:-1000000}"
    --elph-nqs-vmc-unique-min "${ELPH_NQS_VMC_UNIQUE_MIN:-100}"
    --elph-nqs-vmc-unique-max "${ELPH_NQS_VMC_UNIQUE_MAX:-10000}"
)

ENCODING_ARGS=(
    --elph-encoded-modes
    --elph-full-phonon-levels "${ELPH_FULL_PHONON_LEVELS}"
    --elph-encoded-phonon-levels "${ELPH_ENCODED_PHONON_LEVELS}"
)

run_case() {
    local i="$1"
    local tag="$2"
    shift 2

    local active_size=$((2 * i))
    local run_dir="${RUN_OUTPUT_ROOT}/H2_${i}/${tag}"
    local out_file="${run_dir}/run.out"
    mkdir -p "${run_dir}"

    echo "Running H2_${i} (${tag}); writing ${out_file}"
    python -u py_scripts/main.py \
        --mol-name "H2_${i}" \
        --active-orbitals "${active_size}" \
        --active-electrons "${active_size}" \
        --methods "${METHODS[@]}" \
        --run-label "${tag}" \
        "$@" \
        > "${out_file}" 2>&1
}

for i in {1..4}; do
    run_case "${i}" no_encoding_no_vmc "${ELPH_ARGS[@]}"
    run_case "${i}" no_encoding_vmc "${ELPH_ARGS[@]}" "${VMC_ARGS[@]}"
    run_case "${i}" encoding_no_vmc "${ELPH_ARGS[@]}" "${ENCODING_ARGS[@]}"
    run_case "${i}" encoding_vmc "${ELPH_ARGS[@]}" "${ENCODING_ARGS[@]}" "${VMC_ARGS[@]}"
done

conda deactivate
