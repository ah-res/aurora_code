"""Benchmark VMC-trained MKCT-NQS-ELPH spectra for molecular test sets.

The normal path resolves PySCF electron-phonon couplings, trains the VMC
ELPH-NQS backend, and writes the resulting MKCT spectrum.
For the local H2_1 fixture, whose HDF5 container may be invalid in this
workspace, an optional cached-qphonon fallback trains directly against the
prebuilt ELPH sparse Hamiltonian/dipoles and then runs MKCT from those caches.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
from pathlib import Path
import pickle
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_CACHE_ROOT = ROOT / "result" / ".benchmark_irl_mkct_nqs_elph_cache"
os.environ.setdefault("TMPDIR", str(_DEFAULT_CACHE_ROOT / "tmp"))
os.environ.setdefault("TEMP", os.environ["TMPDIR"])
os.environ.setdefault("TMP", os.environ["TMPDIR"])
os.environ.setdefault("MPLCONFIGDIR", str(_DEFAULT_CACHE_ROOT / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_DEFAULT_CACHE_ROOT / "xdg"))
os.environ.setdefault("TORCH_HOME", str(_DEFAULT_CACHE_ROOT / "torch"))
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.90")
for _cache_dir in (
    os.environ["TMPDIR"],
    os.environ["MPLCONFIGDIR"],
    os.environ["XDG_CACHE_HOME"],
    os.environ["TORCH_HOME"],
):
    Path(_cache_dir).mkdir(parents=True, exist_ok=True)

import numpy as np
import scipy.sparse as sp
import torch
import h5py


if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import aurora_mkct
from aurora_mkct.elph import calculate_pyscf_eph_couplings_and_frequencies
from aurora_mkct.elph import (
    parse_phonon_cutoffs,
    save_molecular_phonon_encoder_result,
    svd_molecular_phonon_encoders,
)
from aurora_mkct.elph.elph_vmc import (
    ElphQubitHilbert,
    ElphQubitWavefunction,
    _run_hybrid_irl,
    _save_elph_vmc_training_curve,
    _state_dict_model,
    _state_energy,
    _state_variance,
)
from aurora_mkct.elph.hamiltonian import load_active_space_states
from aurora_mkct.filenames import elph_nqs_artifact_name
from aurora_mkct.mkct.utils_mkct import MKCT_AS, MKCT_NQS_ELPH_AS, _load_mkct_operators
from aurora_mkct.nqs.optimizer.energy import PartialSamplingOptimizer
from aurora_mkct.chem.utils_geometry import generate_mol_data


DEFAULT_DATASETS = (
    #"H2_1_sto3g_2_2_pyscf",
    #"H2_2_sto3g_4_4_pyscf",
    #"H2O_sto3g_8_6_pyscf",
    #"H2S_sto3g_8_6_pyscf",
    #"NH3_sto3g_8_7_pyscf",
    #"N2_sto3g_10_8_pyscf",
    #"O2_sto3g_12_8_pyscf",
    #"C2_sto3g_8_8_pyscf",
    "C6H6_sto3g_6_6_pyscf"
)

OLD_SAMPLING_DEFAULTS = {
    "samples": 100000,
    "samples_max": 10000000000,
    "unique_min": 10000,
    "unique_max": 100000,
}

MOLECULE_AWARE_SAMPLING_DEFAULTS = {
    "samples": 1000,
    "samples_max": 10000,
    "unique_min": 16,
    "unique_max": 1000,
}


def _parse_hidden_size(text):
    values = tuple(int(value) for value in str(text).split(",") if value.strip())
    if not values or any(value <= 0 for value in values):
        raise ValueError("--hidden-size must contain positive comma-separated integers.")
    return values


def _safe_label(value):
    return str(value).replace("-", "_")


def _sampling_defaults(profile):
    profile = str(profile)
    if profile == "old":
        return OLD_SAMPLING_DEFAULTS
    if profile == "molecule-aware":
        return MOLECULE_AWARE_SAMPLING_DEFAULTS
    raise ValueError("sampling profile must be 'old' or 'molecule-aware'.")


def _resolve_variant_sampling(args, sampling_profile):
    defaults = _sampling_defaults(sampling_profile)
    return {
        "samples": defaults["samples"] if args.samples is None else int(args.samples),
        "samples_max": (
            defaults["samples_max"]
            if args.samples_max is None
            else int(args.samples_max)
        ),
        "unique_min": (
            defaults["unique_min"] if args.unique_min is None else int(args.unique_min)
        ),
        "unique_max": (
            defaults["unique_max"] if args.unique_max is None else int(args.unique_max)
        ),
    }


def _method_settings(method):
    method = str(method)
    if method == "irl":
        return "qubit", "hybrid-irl"
    if method == "old-naqs-vmc":
        # This is the historical modewise NAQS-style phonon parameterization,
        # intentionally not the newer NAQS joint-correction model.
        return "modewise", "adam"
    raise ValueError("method must be 'irl' or 'old-naqs-vmc'.")


def _clear_accelerator_caches(context="benchmark run"):
    """Release Python, Torch CUDA, and CuPy/GPU4PySCF memory pools."""
    started = time.perf_counter()
    gc.collect()
    torch_cuda_cleared = False
    cupy_cleared = False
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except RuntimeError:
            pass
        torch_cuda_cleared = True
    try:
        import cupy as cp

        cp.cuda.Stream.null.synchronize()
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
        gc.collect()
        cupy_cleared = True
    except Exception:
        cupy_cleared = False
    elapsed = time.perf_counter() - started
    print(
        f"Cleared accelerator caches after {context}: "
        f"torch_cuda={torch_cuda_cleared}, "
        f"cupy_gpu4pyscf={cupy_cleared}, "
        f"elapsed={elapsed:.3f}s.",
        flush=True,
    )
    return {
        "cache_clear_elapsed_s": float(elapsed),
        "torch_cuda_cache_cleared": bool(torch_cuda_cleared),
        "cupy_cache_cleared": bool(cupy_cleared),
        "gpu4pyscf_cache_cleared": bool(cupy_cleared),
    }


def _parse_qualified_dataset_name(data_name):
    """Infer generation inputs from names like NH3_sto3g_8_7_pyscf."""
    parts = str(data_name).rsplit("_", 4)
    if len(parts) != 5:
        raise ValueError(
            "Cannot infer molecule generation inputs from dataset name "
            f"{data_name!r}; expected <mol>_<basis>_<electrons>_<orbitals>_<backend>."
        )
    molecule, basis_tag, electrons, orbitals, backend = parts
    active_electrons = None if electrons == "all" else int(electrons)
    active_orbitals = None if orbitals == "all" else int(orbitals)
    return {
        "molecule": molecule,
        "basis": basis_tag,
        "active_electrons": active_electrons,
        "active_orbitals": active_orbitals,
        "backend": backend,
    }


def _required_molecular_artifacts(data_name, path_root):
    dataset_dir = Path(path_root) / str(data_name)
    return (
        dataset_dir / f"{data_name}.hdf5",
        dataset_dir / f"{data_name}_active_space.json",
        dataset_dir / f"{data_name}_qubit_hamiltonian.pkl",
        dataset_dir / f"{data_name}_qubit_dipole_series.pkl",
    )


def _missing_molecular_artifacts(data_name, path_root):
    return [path for path in _required_molecular_artifacts(data_name, path_root) if not path.is_file()]


def _invalid_molecular_artifacts(data_name, path_root):
    invalid = []
    dataset_dir = Path(path_root) / str(data_name)
    hdf5_path = dataset_dir / f"{data_name}.hdf5"
    if hdf5_path.is_file():
        try:
            with h5py.File(hdf5_path, "r"):
                pass
        except Exception as exc:
            invalid.append((hdf5_path, f"{type(exc).__name__}: {exc}"))

    json_path = dataset_dir / f"{data_name}_active_space.json"
    if json_path.is_file():
        try:
            json.loads(json_path.read_text())
        except Exception as exc:
            invalid.append((json_path, f"{type(exc).__name__}: {exc}"))

    for suffix in ("qubit_hamiltonian.pkl", "qubit_dipole_series.pkl"):
        path = dataset_dir / f"{data_name}_{suffix}"
        if not path.is_file():
            continue
        try:
            with path.open("rb") as handle:
                pickle.load(handle)
        except Exception as exc:
            invalid.append((path, f"{type(exc).__name__}: {exc}"))
    return invalid


def _ensure_molecular_data(data_name, args):
    missing = _missing_molecular_artifacts(data_name, args.path_root)
    invalid = _invalid_molecular_artifacts(data_name, args.path_root)
    if not missing and not invalid:
        return data_name, False
    if not args.generate_missing_mol_data:
        missing_text = ", ".join(str(path) for path in missing)
        invalid_text = ", ".join(f"{path} ({reason})" for path, reason in invalid)
        details = "; ".join(part for part in (missing_text, invalid_text) if part)
        raise FileNotFoundError(
            f"Missing or invalid molecular data for {data_name}: {details}. "
            "Rerun with --generate-missing-mol-data."
        )
    spec = _parse_qualified_dataset_name(data_name)
    print(
        f"{data_name}: generating missing/invalid molecular data with "
        f"mol={spec['molecule']}, basis={spec['basis']}, "
        f"active=({spec['active_electrons']}, {spec['active_orbitals']}), "
        f"backend={spec['backend']}.",
        flush=True,
    )
    generated = generate_mol_data(
        spec["molecule"],
        path_root=args.path_root,
        basis=spec["basis"],
        active_electrons=spec["active_electrons"],
        active_orbitals=spec["active_orbitals"],
        backend=spec["backend"],
        run_scf=True,
        run_mp2=False,
        run_cisd=False,
        run_ccsd=False,
        run_ccsd_t=False,
        run_fci=True,
        use_cache=not bool(invalid),
    )
    # PySCF generation can leave large AO/MO tensors and accelerator pools live.
    _clear_accelerator_caches("molecular data generation")
    if str(generated) != str(data_name):
        raise ValueError(
            "Generated molecular dataset name did not match requested name: "
            f"requested={data_name}, generated={generated}."
        )
    missing_after = _missing_molecular_artifacts(data_name, args.path_root)
    invalid_after = _invalid_molecular_artifacts(data_name, args.path_root)
    if missing_after or invalid_after:
        invalid_text = ", ".join(
            f"{path} ({reason})" for path, reason in invalid_after
        )
        raise FileNotFoundError(
            "Molecular data generation finished but required files are still "
            "missing or invalid: "
            f"{', '.join(str(path) for path in missing_after)}"
            f"{'; ' if missing_after and invalid_text else ''}{invalid_text}"
        )
    return str(generated), True


def _write_spectrum_csv(path, energy, intensity):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["energy_eV", "intensity"])
        writer.writerows(zip(energy, intensity))


def _write_cfmkct_history_csv(path, history):
    path.parent.mkdir(parents=True, exist_ok=True)
    history = list(history or [])
    fieldnames = sorted({key for row in history for key in row})
    if not fieldnames:
        fieldnames = ["N_cutoff", "error", "elapsed_s", "converged"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def _write_molecular_log(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n"
    )


def _plot_spectrum(path, energy, intensity, title):
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(7.0, 4.2))
    axis.plot(energy, intensity, lw=1.5)
    axis.set_xlabel("Energy (eV)")
    axis.set_ylabel("Normalized intensity")
    axis.set_title(title)
    axis.set_ylim(bottom=0.0)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _load_npz_couplings(couplings_dir, data_name):
    if couplings_dir is None:
        return None
    path = Path(couplings_dir) / f"{data_name}.npz"
    if not path.is_file():
        return None
    with np.load(path) as archive:
        return np.asarray(archive["couplings"]), np.asarray(
            archive["frequencies"], dtype=float
        )


def _resolve_couplings(data_name, args):
    cached = _load_npz_couplings(args.couplings_npz_dir, data_name)
    if cached is not None:
        return cached
    return calculate_pyscf_eph_couplings_and_frequencies(
        data_name,
        path_root=args.path_root,
        coupling_model=args.elph_coupling_model,
    )


def _coupling_n_modes(couplings):
    couplings = np.asarray(couplings)
    if couplings.ndim == 1:
        return 1
    if couplings.ndim == 2:
        return int(couplings.shape[1])
    if couplings.ndim == 3:
        return int(couplings.shape[2])
    raise ValueError("couplings must be a 1D, 2D, or 3D array.")


def _filter_couplings_by_relative_huang_rhys(data_name, args, couplings, frequencies):
    """Keep modes with Huang-Rhys factor at least cutoff * S_max."""
    couplings = np.asarray(couplings)
    frequencies = np.asarray(frequencies, dtype=float).reshape(-1)
    n_modes = _coupling_n_modes(couplings)
    if frequencies.size != n_modes:
        raise ValueError("phonon frequencies must match coupling modes.")
    cutoffs = parse_phonon_cutoffs(args.phonon_cutoffs, n_modes=n_modes)
    if args.no_hr_selection:
        return couplings, frequencies, cutoffs, {
            "enabled": False,
            "cutoff": np.nan,
            "selected": tuple(range(n_modes)),
            "discarded": (),
            "s_all": tuple(),
            "s_max": np.nan,
        }

    if couplings.ndim == 1:
        mode_g = np.asarray([np.sqrt(np.mean(np.abs(couplings) ** 2))], dtype=float)
    elif couplings.ndim == 2:
        mode_g = np.sqrt(np.mean(np.abs(couplings) ** 2, axis=0))
    elif couplings.ndim == 3:
        mode_g = np.sqrt(np.mean(np.abs(couplings) ** 2, axis=(0, 1)))
    else:
        raise ValueError("couplings must be a 1D, 2D, or 3D array.")

    s_all = np.zeros(n_modes, dtype=float)
    positive = frequencies > 0.0
    s_all[positive] = mode_g[positive] ** 2 / (2.0 * frequencies[positive] ** 3)
    s_max = float(np.max(s_all, initial=0.0))
    cutoff = float(args.hr_relative_cutoff)
    if cutoff < 0.0:
        raise ValueError("--hr-relative-cutoff must be non-negative.")
    if s_max <= 0.0:
        selected = np.arange(n_modes, dtype=int)
    else:
        selected = np.flatnonzero(s_all >= cutoff * s_max)
        if selected.size == 0:
            selected = np.asarray([int(np.argmax(s_all))], dtype=int)
    discarded = tuple(index for index in range(n_modes) if index not in set(selected))

    print(
        f"{data_name}: Huang-Rhys relative mode selection "
        f"S/S_max >= {cutoff:g}; kept {selected.size}/{n_modes} modes.",
        flush=True,
    )
    print("mode, frequency_cm^-1, S, S/S_max, status", flush=True)
    for mode_index in np.argsort(s_all)[::-1]:
        ratio = 0.0 if s_max <= 0.0 else float(s_all[mode_index] / s_max)
        status = "KEPT" if int(mode_index) in set(selected) else "DISCARDED"
        print(
            f"{int(mode_index)}, {frequencies[mode_index] * 219474.6313705:.8f}, "
            f"{s_all[mode_index]:.12e}, {ratio:.12e}, {status}",
            flush=True,
        )

    if couplings.ndim == 1:
        filtered_couplings = couplings
    elif couplings.ndim == 2:
        filtered_couplings = couplings[:, selected]
    else:
        filtered_couplings = couplings[:, :, selected]
    filtered_cutoffs = tuple(int(cutoffs[index]) for index in selected)
    return filtered_couplings, frequencies[selected], filtered_cutoffs, {
        "enabled": True,
        "cutoff": cutoff,
        "selected": tuple(int(index) for index in selected),
        "discarded": discarded,
        "s_all": tuple(float(value) for value in s_all),
        "s_max": s_max,
    }


def _load_saved_encoders(path, n_modes):
    with np.load(path) as archive:
        if "encoders" not in archive:
            raise ValueError(f"Encoder cache lacks 'encoders': {path}")
        encoders = np.asarray(archive["encoders"], dtype=np.complex128)
    if encoders.ndim != 3 or encoders.shape[0] != int(n_modes):
        raise ValueError(
            f"Encoder cache has shape {encoders.shape}; expected one matrix per mode."
        )
    return tuple(encoders[index] for index in range(encoders.shape[0]))


def _hr_cache_tag(hr_info):
    if not hr_info or not hr_info.get("enabled"):
        return "hrnone"
    selected = "_".join(str(index) for index in hr_info.get("selected", ()))
    cutoff = str(hr_info.get("cutoff", 0.0)).replace(".", "p").replace("-", "m")
    return f"hrrel{cutoff}_m{selected or 'none'}"


def _svd_encoder_cache_path(data_name, args, result_dir, hr_info=None):
    return (
        Path(result_dir)
        / "encoders"
        / (
            f"{data_name}_svd_encoders"
            f"_f{int(args.svd_full_phonon_levels)}"
            f"_r{int(args.svd_encoded_phonon_levels)}"
            f"_m{int(args.svd_macroiterations)}"
            f"_{_hr_cache_tag(hr_info)}.npz"
        )
    )


def _prepare_svd_phonon_encoders(
    data_name, args, result_dir, couplings, frequencies, phonon_cutoffs, hr_info=None
):
    n_modes = _coupling_n_modes(couplings)
    cutoffs = parse_phonon_cutoffs(phonon_cutoffs, n_modes=n_modes)
    full_levels = max(int(args.svd_full_phonon_levels), max(cutoffs) + 1)
    encoded_levels = int(args.svd_encoded_phonon_levels)
    if encoded_levels < 1:
        raise ValueError("--svd-encoded-phonon-levels must be positive.")
    width = int(round(np.log2(encoded_levels)))
    if 2**width != encoded_levels:
        raise ValueError(
            "--svd-encoded-phonon-levels must be a power of two because the "
            "VMC backend represents retained encoded levels with qubits."
        )
    if encoded_levels > full_levels:
        raise ValueError("SVD encoded levels cannot exceed full phonon levels.")

    cache_path = _svd_encoder_cache_path(data_name, args, result_dir, hr_info=hr_info)
    if args.reuse_existing and cache_path.is_file():
        print(f"{data_name}: reusing SVD phonon encoders from {cache_path}.", flush=True)
        return _load_saved_encoders(cache_path, n_modes), str(cache_path), {
            "reused_cache": True,
            "total_elapsed_s": 0.0,
        }

    electronic_hamiltonian, _ = _load_mkct_operators(
        data_name, path_root=args.path_root, use_nqs=False
    )
    states = load_active_space_states(data_name, path_root=args.path_root)
    print(
        f"{data_name}: building SVD phonon encoders "
        f"(full={full_levels}, retained={encoded_levels}, "
        f"macroiterations={args.svd_macroiterations}, backend={args.svd_backend}).",
        flush=True,
    )
    svd_started = time.perf_counter()
    result = svd_molecular_phonon_encoders(
        electronic_hamiltonian,
        states,
        couplings,
        frequencies,
        full_phonon_levels=full_levels,
        encoded_phonon_levels=encoded_levels,
        macroiterations=args.svd_macroiterations,
        energy_tol=args.svd_energy_tol,
        c_tol=args.svd_c_tol,
        projector_tol=args.svd_projector_tol,
        discarded_weight_tol=args.svd_discarded_weight_tol,
        force_macroiterations=args.svd_force_macroiterations,
        verbose=True,
        backend=args.svd_backend,
    )
    svd_elapsed_s = time.perf_counter() - svd_started
    result["total_elapsed_s"] = float(result.get("total_elapsed_s", svd_elapsed_s))
    result["benchmark_elapsed_s"] = float(svd_elapsed_s)
    macro_count = int(result.get("n_macroiterations", 0))
    per_macro = (
        result["total_elapsed_s"] / macro_count if macro_count > 0 else np.nan
    )
    print(
        f"{data_name}: SVD encoder timing: total={result['total_elapsed_s']:.3f} s, "
        f"macroiterations={macro_count}, mean_per_macro={per_macro:.3f} s.",
        flush=True,
    )
    save_molecular_phonon_encoder_result(cache_path, result)
    result["post_svd_cache_clear"] = _clear_accelerator_caches(
        f"{data_name} SVD encoder construction"
    )
    return tuple(result["encoders"]), str(cache_path), result


def _variant_for_args(args, data_name, method="irl", sampling_profile="molecule-aware"):
    label = args.artifact_label or "vmc_benchmark"
    if getattr(args, "brief_artifact_names", False):
        return (
            f"qv_hs{args.hidden_size.replace(',', 'x')}"
            f"_k{args.irl_krylov_dim}e{args.irl_krylov_every}"
            f"_d{args.irl_distill_steps}_{_safe_label(label)}"
        )
    return (
        f"qphonon_vmc_hs{args.hidden_size.replace(',', 'x')}"
        f"_initloss_normalized_state_opt_hybrid_irl"
        f"_kdim_{args.irl_krylov_dim}_kevery_{args.irl_krylov_every}"
        f"_dsteps_{args.irl_distill_steps}"
        f"_{label}_{_safe_label(method)}_{_safe_label(sampling_profile)}_{data_name}"
    )


def _cached_qphonon_h2_export(data_name, args, artifact_variant, sampling):
    dataset_dir = Path(args.path_root) / data_name
    ham_path = dataset_dir / elph_nqs_artifact_name(
        data_name, "ham_sp.pkl", variant="qphonon_vmc"
    )
    dip_path = dataset_dir / elph_nqs_artifact_name(
        data_name, "dip_sp_XYZ.pkl", variant="qphonon_vmc"
    )
    qubit_ham_path = dataset_dir / f"{data_name}_qubit_hamiltonian.pkl"
    qubit_dip_path = dataset_dir / f"{data_name}_qubit_dipole_series.pkl"
    for path in (ham_path, dip_path, qubit_ham_path, qubit_dip_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing cached H2_1 fallback input: {path}")

    with ham_path.open("rb") as handle:
        hamiltonian = pickle.load(handle).tocsr().astype(np.complex128)
    with dip_path.open("rb") as handle:
        dipoles = [sp.csr_matrix(dipole, dtype=np.complex128) for dipole in pickle.load(handle)]
    with qubit_ham_path.open("rb") as handle:
        qubit_hamiltonian = pickle.load(handle)
    with qubit_dip_path.open("rb") as handle:
        qubit_dipoles = pickle.load(handle)

    electronic_states = load_active_space_states(data_name, path_root=args.path_root)
    if hamiltonian.shape[0] % electronic_states.shape[0] != 0:
        raise ValueError("Cached H2_1 ELPH dimension does not match electronic basis.")
    phonon_dimension = hamiltonian.shape[0] // electronic_states.shape[0]
    n_phonon_qubits = int(round(np.log2(phonon_dimension)))
    if 2**n_phonon_qubits != phonon_dimension:
        raise ValueError("Cached H2_1 qphonon dimension is not a power of two.")

    hilbert = ElphQubitHilbert(electronic_states, n_phonon_qubits)
    wavefunction = ElphQubitWavefunction(
        hilbert,
        hidden_size=_parse_hidden_size(args.hidden_size),
        seed=args.seed,
        device=args.training_device,
    )
    opt = PartialSamplingOptimizer(
        wavefunction=wavefunction,
        qubit_hamiltonian=qubit_hamiltonian,
        qubit_dipole_series=list(qubit_dipoles),
        pre_compute_H=False,
        normalise_psi=True,
        optimizer=torch.optim.Adam,
        optimizer_args={"lr": float(args.lr), "amsgrad": False},
        save_loc=str(dataset_dir),
        n_samples=int(sampling["samples"]),
        n_samples_max=int(sampling["samples_max"]),
        n_unq_samples_min=int(sampling["unique_min"]),
        n_unq_samples_max=int(sampling["unique_max"]),
        log_exact_energy=False,
    )
    states, _ = hilbert.get_subspace(ret_states=True, ret_idxs=True)
    opt.pauli_hamiltonian.update_H(
        hilbert.restricted2full_basis_idxs,
        check_unseen=True,
        assume_unique=True,
    )
    opt.pauli_hamiltonian.freeze_H()

    started = time.perf_counter()
    _run_hybrid_irl(
        opt,
        wavefunction,
        hamiltonian,
        states,
        args.train_epochs,
        args.lr,
        args.output_freq,
        args.irl_krylov_dim,
        args.irl_krylov_every,
        args.irl_overlap_eps,
        args.irl_distill_steps,
        args.irl_distill_lr,
        args.irl_distill_grad_clip,
        track_best_local_energy=args.export_frame_policy
        == "best_sampled_local_energy_last_1000",
        track_best_exact_energy=False,
        best_energy_window_steps=(
            1000
            if args.export_frame_policy == "best_sampled_local_energy_last_1000"
            else None
        ),
    )
    training_elapsed_s = time.perf_counter() - started
    training_paths = _save_elph_vmc_training_curve(
        str(dataset_dir), data_name, opt, artifact_variant
    )

    state_model = _state_dict_model(wavefunction.model)
    best_state = getattr(opt, "best_local_energy_state_dict", None)
    use_best_state = (
        args.export_frame_policy == "best_sampled_local_energy_last_1000"
        and best_state is not None
    )
    if use_best_state:
        state_model.load_state_dict(best_state)
    psi0 = wavefunction.normalized_psi(states)
    energy = _state_energy(psi0, hamiltonian)
    export_frame = {
        "policy": args.export_frame_policy,
        "window_start_step": int(getattr(opt, "best_energy_window_start_step", 1)),
        "source": "sampled_local_energy_window" if use_best_state else "final",
        "step": (
            int(getattr(opt, "best_local_energy_step", opt.n_steps))
            if use_best_state
            else int(opt.n_steps)
        ),
        "sampled_E_loc": (
            float(getattr(opt, "best_local_energy", np.nan))
            if use_best_state
            else np.nan
        ),
        "export_E": float(energy),
    }
    diagnostics = {
        "exact_state_diagnostics": False,
        "reason": "disabled to avoid exact diagonalization during ELPH VMC export",
        "nqs_energy": float(energy),
        "variance": _state_variance(psi0, hamiltonian),
        "export_frame": export_frame,
    }

    with (dataset_dir / elph_nqs_artifact_name(data_name, "ham_sp.pkl", variant=artifact_variant)).open("wb") as handle:
        pickle.dump(hamiltonian, handle)
    with (dataset_dir / elph_nqs_artifact_name(data_name, "dip_sp_XYZ.pkl", variant=artifact_variant)).open("wb") as handle:
        pickle.dump(dipoles, handle)
    np.save(dataset_dir / elph_nqs_artifact_name(data_name, "psi0.npy", variant=artifact_variant), psi0)
    np.save(
        dataset_dir / elph_nqs_artifact_name(data_name, "e_gs_HSC_NOM.npy", variant=artifact_variant),
        np.asarray([energy, np.nan, 0], dtype=np.complex128),
    )
    with (dataset_dir / elph_nqs_artifact_name(data_name, "state_diagnostics.json", variant=artifact_variant)).open("w") as handle:
        json.dump(diagnostics, handle, indent=2, sort_keys=True)

    summary = {
        "artifact_variant": artifact_variant,
        "energy": float(energy),
        "dimension": int(hamiltonian.shape[0]),
        "training_elapsed_s": float(training_elapsed_s),
        "training_history": training_paths.get("training_history"),
        "diagnostics": diagnostics,
        "sampling": {"export_frame": export_frame},
        "used_cached_h2_fallback": True,
    }
    del (
        hamiltonian,
        dipoles,
        qubit_hamiltonian,
        qubit_dipoles,
        electronic_states,
        hilbert,
        wavefunction,
        opt,
        states,
        psi0,
        state_model,
    )
    del best_state, diagnostics, training_paths
    return summary


def _run_variant(
    data_name,
    args,
    result_dir,
    generated_molecular_data,
    couplings,
    frequencies,
    *,
    method,
    sampling_profile,
    phonon_variant,
    phonon_cutoffs,
    hr_info,
    phonon_encoders=None,
    encoder_cache_path=None,
    encoder_result=None,
):
    started = time.perf_counter()
    artifact_variant = _variant_for_args(args, data_name, method, sampling_profile)
    export_summary = None

    if export_summary is None:
        phonon_parameterization, optimizer = _method_settings(method)
        sampling = _resolve_variant_sampling(args, sampling_profile)
        if getattr(args, "brief_artifact_names", False):
            # Keep VMC-side artifact filenames below common filesystem limits.
            label = _safe_label(args.artifact_label or "vmc")
        else:
            label = (
                f"{args.artifact_label or 'vmc_benchmark'}"
                f"_{method}_{sampling_profile}_{phonon_variant}_{data_name}"
            )
        energy, intensity, info = MKCT_NQS_ELPH_AS(
            data_name,
            N_cutoff=args.n_cutoff,
            XLIM=args.xlim,
            SAVE=False,
            path_root=args.path_root,
            n_points=args.n_points,
            cutoff_tolerance=args.cutoff_tolerance,
            electron_phonon_couplings=couplings,
            electron_phonon_frequencies=frequencies,
            phonon_cutoffs=phonon_cutoffs,
            export_if_missing=True,
            overwrite_elph_nqs=not args.reuse_existing,
            elph_nqs_train_epochs=args.train_epochs,
            elph_nqs_lr=args.lr,
            elph_nqs_seed=args.seed,
            elph_nqs_hidden_size=_parse_hidden_size(args.hidden_size),
            elph_phonon_encoders=phonon_encoders,
            elph_nqs_qubit_phonons=True,
            elph_nqs_backend="vmc",
            elph_vmc_n_samples=sampling["samples"],
            elph_vmc_n_samples_max=sampling["samples_max"],
            elph_vmc_n_unq_samples_min=sampling["unique_min"],
            elph_vmc_n_unq_samples_max=sampling["unique_max"],
            elph_vmc_output_freq=args.output_freq,
            elph_vmc_max_export_dimension=args.max_export_dim,
            elph_vmc_phonon_parameterization=phonon_parameterization,
            elph_vmc_exact_init_epochs=0,
            elph_vmc_optimizer=optimizer,
            elph_vmc_irl_krylov_dim=args.irl_krylov_dim,
            elph_vmc_irl_krylov_every=args.irl_krylov_every,
            elph_vmc_irl_overlap_eps=args.irl_overlap_eps,
            elph_vmc_irl_distill_steps=args.irl_distill_steps,
            elph_vmc_irl_distill_lr=args.irl_distill_lr,
            elph_vmc_irl_distill_grad_clip=args.irl_distill_grad_clip,
            elph_vmc_artifact_label=label,
            elph_vmc_training_device=args.training_device,
            elph_vmc_compute_exact_diagnostics=args.compute_exact_diagnostics,
            elph_vmc_export_frame_policy=args.export_frame_policy,
            reorthogonalize=args.mkct_reorthogonalize,
            reorthogonalization_chunk_size=args.mkct_reorthogonalization_chunk_size,
            reorthogonalization_memory_fraction=(
                args.mkct_reorthogonalization_memory_fraction
            ),
            return_info=True,
        )
        artifact_variant = info["elph_nqs_artifact_variant"]
        export_summary = info
    else:
        energy, intensity, info = MKCT_AS(
            data_name,
            N_cutoff=args.n_cutoff,
            XLIM=args.xlim,
            SAVE=False,
            path_root=args.path_root,
            n_points=args.n_points,
            use_nqs=True,
            electron_phonon_coupling=True,
            elph_nqs_artifact_variant=artifact_variant,
            cutoff_tolerance=args.cutoff_tolerance,
            reorthogonalize=args.mkct_reorthogonalize,
            reorthogonalization_chunk_size=args.mkct_reorthogonalization_chunk_size,
            reorthogonalization_memory_fraction=(
                args.mkct_reorthogonalization_memory_fraction
            ),
            return_info=True,
        )
        export_summary.update(info)

    spectrum_csv = result_dir / f"{data_name}_{artifact_variant}_spectrum.csv"
    _write_spectrum_csv(spectrum_csv, energy, intensity)
    spectrum_png = None
    if not args.no_plot:
        spectrum_png = result_dir / f"{data_name}_{artifact_variant}_spectrum.png"
        _plot_spectrum(
            spectrum_png,
            energy,
            intensity,
            (
                f"{data_name} {method} {sampling_profile} "
                f"{phonon_variant} MKCT-NQS-ELPH"
            ),
        )

    total_elapsed_s = time.perf_counter() - started
    export_elapsed_s = float(info.get("elph_nqs_export_elapsed_s", np.nan))
    training_elapsed_s = export_summary.get("elph_nqs_training_elapsed_s")
    if training_elapsed_s is None:
        training_elapsed_s = export_summary.get("training_elapsed_s")
    training_elapsed_s = np.nan if training_elapsed_s is None else float(training_elapsed_s)
    mkct_elapsed_s = float(info.get("mkct_elapsed_s", np.nan))
    mkct_selected_elapsed_s = float(info.get("mkct_selected_elapsed_s", np.nan))
    spectrum_elapsed_s = (
        np.nan
        if not np.isfinite(export_elapsed_s)
        else max(0.0, total_elapsed_s - export_elapsed_s)
    )
    svd_elapsed_s = (
        np.nan
        if encoder_result is None
        else float(encoder_result.get("total_elapsed_s", np.nan))
    )
    svd_macroiterations = (
        0 if encoder_result is None else int(encoder_result.get("n_macroiterations", 0))
    )
    svd_mean_macro_elapsed_s = (
        np.nan
        if svd_macroiterations <= 0 or not np.isfinite(svd_elapsed_s)
        else svd_elapsed_s / svd_macroiterations
    )
    cfmkct_history = list(info.get("history", []) or [])
    log_dir = result_dir / data_name
    molecular_log_json = log_dir / f"{data_name}_{artifact_variant}_molecular_log.json"
    cfmkct_history_csv = log_dir / f"{data_name}_{artifact_variant}_cfmkct_history.csv"
    _write_cfmkct_history_csv(cfmkct_history_csv, cfmkct_history)
    sampling_payload = (
        export_summary.get("elph_nqs_sampling")
        or export_summary.get("sampling")
        or {}
    )
    export_frame_nested = sampling_payload.get("export_frame", {})
    sampling_payload = (
        export_summary.get("elph_nqs_sampling")
        or export_summary.get("sampling")
        or {}
    )
    export_frame_nested = sampling_payload.get("export_frame", {})
    print(
        f"{data_name} {method} {sampling_profile} {phonon_variant} timing: "
        f"SVD={svd_elapsed_s:.3f} s "
        f"({svd_macroiterations} macro, mean={svd_mean_macro_elapsed_s:.3f} s), "
        f"NQS_training={training_elapsed_s:.3f} s, "
        f"NQS_export={export_elapsed_s:.3f} s, "
        f"CF_MKCT_selected={mkct_selected_elapsed_s:.3f} s, "
        f"CF_MKCT_scan={mkct_elapsed_s:.3f} s, "
        f"total={total_elapsed_s:.3f} s.",
        flush=True,
    )
    row = {
        "data_name": data_name,
        "method": method,
        "sampling_profile": sampling_profile,
        "phonon_variant": phonon_variant,
        "status": "ok",
        "generated_molecular_data": bool(generated_molecular_data),
        "artifact_variant": artifact_variant,
        "encoder_cache": "" if encoder_cache_path is None else str(encoder_cache_path),
        "encoder_converged": "" if encoder_result is None else bool(encoder_result.get("converged", False)),
        "encoder_macroiterations": "" if encoder_result is None else svd_macroiterations,
        "svd_elapsed_s": svd_elapsed_s,
        "svd_mean_macro_elapsed_s": svd_mean_macro_elapsed_s,
        "energy": export_summary.get("energy"),
        "dimension": export_summary.get("dimension"),
        "N_cutoff": info.get("N_cutoff"),
        "mkct_reorthogonalize": info.get("reorthogonalize", args.mkct_reorthogonalize),
        "mkct_reorthogonalization_chunk_size": info.get(
            "reorthogonalization_chunk_size",
            args.mkct_reorthogonalization_chunk_size,
        ),
        "mkct_reorthogonalization_memory_fraction": info.get(
            "reorthogonalization_memory_fraction",
            args.mkct_reorthogonalization_memory_fraction,
        ),
        "cfmkct_recurrences_used": info.get("N_cutoff"),
        "cfmkct_reoccurence_used": info.get("N_cutoff"),
        "cfmkct_history_csv": str(cfmkct_history_csv),
        "molecular_log_json": str(molecular_log_json),
        "samples": sampling["samples"],
        "samples_max": sampling["samples_max"],
        "unique_min": sampling["unique_min"],
        "unique_max": sampling["unique_max"],
        "hr_selection_enabled": bool(hr_info.get("enabled", False)),
        "hr_relative_cutoff": hr_info.get("cutoff", ""),
        "hr_selected_modes": " ".join(str(index) for index in hr_info.get("selected", ())),
        "hr_discarded_modes": " ".join(str(index) for index in hr_info.get("discarded", ())),
        "hr_s_max": hr_info.get("s_max", ""),
        "n_selected_phonon_modes": _coupling_n_modes(couplings),
        "phonon_parameterization": phonon_parameterization,
        "vmc_optimizer": optimizer,
        "export_elapsed_s": export_elapsed_s,
        "training_elapsed_s": training_elapsed_s,
        "mkct_elapsed_s": mkct_elapsed_s,
        "mkct_selected_elapsed_s": mkct_selected_elapsed_s,
        "spectrum_elapsed_s": spectrum_elapsed_s,
        "total_elapsed_s": total_elapsed_s,
        "spectrum_csv": str(spectrum_csv),
        "spectrum_png": "" if spectrum_png is None else str(spectrum_png),
        "training_history": export_summary.get("elph_nqs_training_history")
        or export_summary.get("training_history"),
        "diagnostics": export_summary.get("elph_nqs_diagnostics")
        or export_summary.get("diagnostics"),
        "export_frame": sampling_payload,
        "export_frame_policy": sampling_payload.get("export_frame_policy")
        or export_frame_nested.get("policy", ""),
        "export_frame_source": sampling_payload.get("export_frame_source")
        or export_frame_nested.get("source", ""),
        "export_frame_step": sampling_payload.get("export_frame_step")
        or export_frame_nested.get("step", ""),
        "export_frame_sampled_E_loc": sampling_payload.get("export_frame_sampled_E_loc")
        or export_frame_nested.get("sampled_E_loc", ""),
        "export_frame_E": sampling_payload.get("export_frame_exact_E")
        or export_frame_nested.get("export_E", ""),
    }
    _write_molecular_log(
        molecular_log_json,
        {
            "data_name": data_name,
            "method": method,
            "sampling_profile": sampling_profile,
            "phonon_variant": phonon_variant,
            "artifact_variant": artifact_variant,
            "status": "ok",
            "timing": {
                "svd_elapsed_s": svd_elapsed_s,
                "svd_macroiterations": svd_macroiterations,
                "svd_mean_macro_elapsed_s": svd_mean_macro_elapsed_s,
                "training_elapsed_s": training_elapsed_s,
                "export_elapsed_s": export_elapsed_s,
                "mkct_selected_elapsed_s": mkct_selected_elapsed_s,
                "mkct_elapsed_s": mkct_elapsed_s,
                "spectrum_elapsed_s": spectrum_elapsed_s,
                "total_elapsed_s": total_elapsed_s,
            },
            "cfmkct": {
                "N_cutoff": info.get("N_cutoff"),
                "recurrences_used": info.get("N_cutoff"),
                "reoccurence_used": info.get("N_cutoff"),
                "reorthogonalize": info.get(
                    "reorthogonalize", args.mkct_reorthogonalize
                ),
                "reorthogonalization_chunk_size": info.get(
                    "reorthogonalization_chunk_size",
                    args.mkct_reorthogonalization_chunk_size,
                ),
                "reorthogonalization_memory_fraction": info.get(
                    "reorthogonalization_memory_fraction",
                    args.mkct_reorthogonalization_memory_fraction,
                ),
                "cutoff_tolerance": info.get("cutoff_tolerance"),
                "history": cfmkct_history,
                "history_csv": str(cfmkct_history_csv),
            },
            "elph_vmc": {
                "training_history": row["training_history"],
                "diagnostics": row["diagnostics"],
                "sampling": row["export_frame"],
            },
            "paths": {
                "spectrum_csv": str(spectrum_csv),
                "spectrum_png": "" if spectrum_png is None else str(spectrum_png),
                "molecular_log_json": str(molecular_log_json),
            },
            "row": row,
        },
    )
    del energy, intensity, info, export_summary
    del sampling, spectrum_csv, spectrum_png
    cache_info = _clear_accelerator_caches(
        f"{data_name} {method} {sampling_profile} {phonon_variant}"
    )
    row.update(cache_info)
    return row


def _run_cached_h2_qubit_variant(
    data_name,
    args,
    result_dir,
    generated_molecular_data,
    *,
    method,
    sampling_profile,
):
    started = time.perf_counter()
    sampling = _resolve_variant_sampling(args, sampling_profile)
    artifact_variant = _variant_for_args(args, data_name, method, sampling_profile)
    export_summary = _cached_qphonon_h2_export(
        data_name, args, artifact_variant, sampling
    )
    energy, intensity, info = MKCT_AS(
        data_name,
        N_cutoff=args.n_cutoff,
        XLIM=args.xlim,
        SAVE=False,
        path_root=args.path_root,
        n_points=args.n_points,
        use_nqs=True,
        electron_phonon_coupling=True,
        elph_nqs_artifact_variant=artifact_variant,
        cutoff_tolerance=args.cutoff_tolerance,
        reorthogonalize=args.mkct_reorthogonalize,
        reorthogonalization_chunk_size=args.mkct_reorthogonalization_chunk_size,
        reorthogonalization_memory_fraction=(
            args.mkct_reorthogonalization_memory_fraction
        ),
        return_info=True,
    )
    export_summary.update(info)

    spectrum_csv = result_dir / f"{data_name}_{artifact_variant}_spectrum.csv"
    _write_spectrum_csv(spectrum_csv, energy, intensity)
    spectrum_png = None
    if not args.no_plot:
        spectrum_png = result_dir / f"{data_name}_{artifact_variant}_spectrum.png"
        _plot_spectrum(
            spectrum_png,
            energy,
            intensity,
            f"{data_name} {method} {sampling_profile} qubit MKCT-NQS-ELPH",
        )
    total_elapsed_s = time.perf_counter() - started
    training_elapsed_s = export_summary.get("elph_nqs_training_elapsed_s")
    if training_elapsed_s is None:
        training_elapsed_s = export_summary.get("training_elapsed_s")
    training_elapsed_s = np.nan if training_elapsed_s is None else float(training_elapsed_s)
    mkct_elapsed_s = float(info.get("mkct_elapsed_s", np.nan))
    mkct_selected_elapsed_s = float(info.get("mkct_selected_elapsed_s", np.nan))
    spectrum_elapsed_s = max(0.0, total_elapsed_s - training_elapsed_s)
    cfmkct_history = list(info.get("history", []) or [])
    log_dir = result_dir / data_name
    molecular_log_json = log_dir / f"{data_name}_{artifact_variant}_molecular_log.json"
    cfmkct_history_csv = log_dir / f"{data_name}_{artifact_variant}_cfmkct_history.csv"
    _write_cfmkct_history_csv(cfmkct_history_csv, cfmkct_history)
    print(
        f"{data_name} {method} {sampling_profile} qubit fallback timing: "
        f"NQS_training={training_elapsed_s:.3f} s, "
        f"CF_MKCT_selected={mkct_selected_elapsed_s:.3f} s, "
        f"CF_MKCT_scan={mkct_elapsed_s:.3f} s, "
        f"total={total_elapsed_s:.3f} s.",
        flush=True,
    )
    row = {
        "data_name": data_name,
        "method": method,
        "sampling_profile": sampling_profile,
        "phonon_variant": "qubit",
        "status": "ok",
        "generated_molecular_data": bool(generated_molecular_data),
        "artifact_variant": artifact_variant,
        "encoder_cache": "",
        "encoder_converged": "",
        "encoder_macroiterations": "",
        "energy": export_summary.get("energy"),
        "dimension": export_summary.get("dimension"),
        "N_cutoff": info.get("N_cutoff"),
        "mkct_reorthogonalize": info.get("reorthogonalize", args.mkct_reorthogonalize),
        "mkct_reorthogonalization_chunk_size": info.get(
            "reorthogonalization_chunk_size",
            args.mkct_reorthogonalization_chunk_size,
        ),
        "mkct_reorthogonalization_memory_fraction": info.get(
            "reorthogonalization_memory_fraction",
            args.mkct_reorthogonalization_memory_fraction,
        ),
        "cfmkct_recurrences_used": info.get("N_cutoff"),
        "cfmkct_reoccurence_used": info.get("N_cutoff"),
        "cfmkct_history_csv": str(cfmkct_history_csv),
        "molecular_log_json": str(molecular_log_json),
        "samples": sampling["samples"],
        "samples_max": sampling["samples_max"],
        "unique_min": sampling["unique_min"],
        "unique_max": sampling["unique_max"],
        "phonon_parameterization": "qubit",
        "vmc_optimizer": "hybrid-irl",
        "export_elapsed_s": training_elapsed_s,
        "training_elapsed_s": training_elapsed_s,
        "mkct_elapsed_s": mkct_elapsed_s,
        "mkct_selected_elapsed_s": mkct_selected_elapsed_s,
        "spectrum_elapsed_s": spectrum_elapsed_s,
        "total_elapsed_s": total_elapsed_s,
        "spectrum_csv": str(spectrum_csv),
        "spectrum_png": "" if spectrum_png is None else str(spectrum_png),
        "training_history": export_summary.get("elph_nqs_training_history")
        or export_summary.get("training_history"),
        "diagnostics": export_summary.get("elph_nqs_diagnostics")
        or export_summary.get("diagnostics"),
        "export_frame": sampling_payload,
        "export_frame_policy": sampling_payload.get("export_frame_policy")
        or export_frame_nested.get("policy", ""),
        "export_frame_source": sampling_payload.get("export_frame_source")
        or export_frame_nested.get("source", ""),
        "export_frame_step": sampling_payload.get("export_frame_step")
        or export_frame_nested.get("step", ""),
        "export_frame_sampled_E_loc": sampling_payload.get("export_frame_sampled_E_loc")
        or export_frame_nested.get("sampled_E_loc", ""),
        "export_frame_E": sampling_payload.get("export_frame_exact_E")
        or export_frame_nested.get("export_E", ""),
        "used_cached_h2_fallback": True,
    }
    _write_molecular_log(
        molecular_log_json,
        {
            "data_name": data_name,
            "method": method,
            "sampling_profile": sampling_profile,
            "phonon_variant": "qubit",
            "artifact_variant": artifact_variant,
            "status": "ok",
            "timing": {
                "training_elapsed_s": training_elapsed_s,
                "export_elapsed_s": training_elapsed_s,
                "mkct_selected_elapsed_s": mkct_selected_elapsed_s,
                "mkct_elapsed_s": mkct_elapsed_s,
                "spectrum_elapsed_s": spectrum_elapsed_s,
                "total_elapsed_s": total_elapsed_s,
            },
            "cfmkct": {
                "N_cutoff": info.get("N_cutoff"),
                "recurrences_used": info.get("N_cutoff"),
                "reoccurence_used": info.get("N_cutoff"),
                "reorthogonalize": info.get(
                    "reorthogonalize", args.mkct_reorthogonalize
                ),
                "reorthogonalization_chunk_size": info.get(
                    "reorthogonalization_chunk_size",
                    args.mkct_reorthogonalization_chunk_size,
                ),
                "reorthogonalization_memory_fraction": info.get(
                    "reorthogonalization_memory_fraction",
                    args.mkct_reorthogonalization_memory_fraction,
                ),
                "cutoff_tolerance": info.get("cutoff_tolerance"),
                "history": cfmkct_history,
                "history_csv": str(cfmkct_history_csv),
            },
            "elph_vmc": {
                "training_history": row["training_history"],
                "diagnostics": row["diagnostics"],
                "sampling": row["export_frame"],
            },
            "paths": {
                "spectrum_csv": str(spectrum_csv),
                "spectrum_png": "" if spectrum_png is None else str(spectrum_png),
                "molecular_log_json": str(molecular_log_json),
            },
            "row": row,
        },
    )
    del energy, intensity, info, export_summary
    del sampling, spectrum_csv, spectrum_png
    cache_info = _clear_accelerator_caches(
        f"{data_name} {method} {sampling_profile} qubit fallback"
    )
    row.update(cache_info)
    return row


def _run_dataset(data_name, args):
    data_name, generated_molecular_data = _ensure_molecular_data(data_name, args)
    result_dir = Path(args.result_root) / data_name
    result_dir.mkdir(parents=True, exist_ok=True)

    try:
        couplings, frequencies = _resolve_couplings(data_name, args)
        couplings, frequencies, phonon_cutoffs, hr_info = (
            _filter_couplings_by_relative_huang_rhys(
                data_name, args, couplings, frequencies
            )
        )
    except Exception as exc:
        if data_name.startswith("H2_1") and args.h2_cached_qphonon_fallback:
            if args.phonon_variants != ["qubit"] or args.methods != ["irl"]:
                print(
                    f"{data_name}: coupling resolution failed; cached H2 fallback "
                    "can only run IRL with the plain qubit variant.",
                    flush=True,
                )
                raise
            print(f"{data_name}: coupling resolution failed; using cached H2 fallback ({exc}).")
            rows = []
            for sampling_profile in args.sampling_profiles:
                rows.append(
                    _run_cached_h2_qubit_variant(
                        data_name,
                        args,
                        result_dir,
                        generated_molecular_data,
                        method="irl",
                        sampling_profile=sampling_profile,
                    )
                )
            return rows
        raise

    rows = []
    encoded = None
    if "svd-qubit" in args.phonon_variants:
        encoded = _prepare_svd_phonon_encoders(
            data_name,
            args,
            result_dir,
            couplings,
            frequencies,
            phonon_cutoffs,
            hr_info=hr_info,
        )
    for method in args.methods:
        for sampling_profile in args.sampling_profiles:
            if "qubit" in args.phonon_variants:
                rows.append(
                    _run_variant(
                        data_name,
                        args,
                        result_dir,
                        generated_molecular_data,
                        couplings,
                        frequencies,
                        method=method,
                        sampling_profile=sampling_profile,
                        phonon_variant="qubit",
                        phonon_cutoffs=phonon_cutoffs,
                        hr_info=hr_info,
                    )
                )
            if encoded is not None:
                encoders, encoder_cache_path, encoder_result = encoded
                rows.append(
                    _run_variant(
                        data_name,
                        args,
                        result_dir,
                        generated_molecular_data,
                        couplings,
                        frequencies,
                        method=method,
                        sampling_profile=sampling_profile,
                        phonon_variant="svd-qubit",
                        phonon_cutoffs=phonon_cutoffs,
                        hr_info=hr_info,
                        phonon_encoders=encoders,
                        encoder_cache_path=encoder_cache_path,
                        encoder_result=encoder_result,
                    )
                )
    del couplings, frequencies
    if encoded is not None:
        del encoded
    return rows


def _write_manifest(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _read_spectrum_csv(path):
    energy = []
    intensity = []
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            energy.append(float(row["energy_eV"]))
            intensity.append(float(row["intensity"]))
    return np.asarray(energy, dtype=float), np.asarray(intensity, dtype=float)


def _plot_method_overlay(path, spectra, title):
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(7.2, 4.4))
    labels = {
        "irl": "IRL VMC",
        "old-naqs-vmc": "old NAQS VMC",
    }
    for method in ("irl", "old-naqs-vmc"):
        if method not in spectra:
            continue
        energy, intensity = spectra[method]
        axis.plot(energy, intensity, lw=1.5, label=labels.get(method, method))
    axis.set_xlabel("Energy (eV)")
    axis.set_ylabel("Normalized intensity")
    axis.set_title(title)
    axis.set_ylim(bottom=0.0)
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _write_method_overlays(rows, result_root, no_plot=False):
    if no_plot:
        return []
    groups = {}
    for row in rows:
        if row.get("status") != "ok" or not row.get("spectrum_csv"):
            continue
        key = (
            row.get("data_name", ""),
            row.get("sampling_profile", ""),
            row.get("phonon_variant", ""),
        )
        groups.setdefault(key, {})[row.get("method", "")] = row

    overlays = []
    for (data_name, sampling_profile, phonon_variant), by_method in sorted(groups.items()):
        if not {"irl", "old-naqs-vmc"}.issubset(by_method):
            continue
        spectra = {
            method: _read_spectrum_csv(row["spectrum_csv"])
            for method, row in by_method.items()
            if method in {"irl", "old-naqs-vmc"}
        }
        if len(spectra) < 2:
            continue
        overlay_path = (
            Path(result_root)
            / data_name
            / (
                f"{data_name}_{_safe_label(sampling_profile)}_"
                f"{_safe_label(phonon_variant)}_vmc_irl_overlay.png"
            )
        )
        _plot_method_overlay(
            overlay_path,
            spectra,
            f"{data_name} {sampling_profile} {phonon_variant}: VMC vs IRL",
        )
        del spectra
        overlays.append(
            {
                "data_name": data_name,
                "sampling_profile": sampling_profile,
                "phonon_variant": phonon_variant,
                "overlay_png": str(overlay_path),
            }
        )
    return overlays


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Produce VMC MKCT-NQS-ELPH spectra for H2_1, H2_2, H2O, "
            "H2S, NH3, N2, O2, C2, and C6H6."
        )
    )
    parser.add_argument("positional_data_names", nargs="*")
    parser.add_argument(
        "--data-names",
        nargs="+",
        default=None,
        help="Explicit dataset names. Prefer this option in shell launchers.",
    )
    parser.add_argument("--path-root", default="./molecules")
    parser.add_argument("--result-root", default="result/irl_mkct_nqs_elph_spectra")
    parser.add_argument("--artifact-label", default="vmc_benchmark")
    parser.add_argument(
        "--brief-artifact-names",
        action="store_true",
        help=(
            "Use compact artifact variants and VMC labels for generated files; "
            "useful for long ELPH training-history filenames."
        ),
    )
    parser.add_argument(
        "--generate-missing-mol-data",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Generate molecule data with generate_mol_data when required artifacts are missing.",
    )
    parser.add_argument("--elph-coupling-model", choices=("diagonal", "full-one-body"), default="diagonal")
    parser.add_argument("--couplings-npz-dir", default=None, help="Optional directory of <data_name>.npz files with couplings and frequencies arrays.")
    parser.add_argument("--phonon-cutoffs", default="1")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("irl", "old-naqs-vmc"),
        default=("irl",),
        help=(
            "VMC method families to benchmark. 'irl' uses qubit-label VMC with "
            "the hybrid-IRL optimizer. 'old-naqs-vmc' uses the older modewise "
            "NAQS VMC parameterization with Adam, not the joint-correction model."
        ),
    )
    parser.add_argument(
        "--sampling-profiles",
        nargs="+",
        choices=("molecule-aware", "old"),
        default=("molecule-aware",),
        help=(
            "Sampling policies. molecule-aware uses bounded benchmark defaults; "
            "old uses the historical large-sample defaults from main_total.py "
            "when explicitly requested."
        ),
    )
    parser.add_argument(
        "--phonon-variants",
        nargs="+",
        choices=("qubit", "svd-qubit"),
        default=("svd-qubit",),
        help=(
            "Benchmark phonon parameterizations. 'qubit' uses the physical "
            "truncated phonon basis as qubit labels; 'svd-qubit' first builds "
            "SVD molecular phonon encoders, then maps retained levels to qubits."
        ),
    )
    parser.add_argument("--svd-full-phonon-levels", type=int, default=8)
    parser.add_argument("--svd-encoded-phonon-levels", type=int, default=4)
    parser.add_argument("--svd-macroiterations", type=int, default=10)
    parser.add_argument("--svd-energy-tol", type=float, default=1e-8)
    parser.add_argument("--svd-c-tol", type=float, default=1e-8)
    parser.add_argument("--svd-projector-tol", type=float, default=1e-4)
    parser.add_argument("--svd-discarded-weight-tol", type=float, default=1e-6)
    parser.add_argument("--svd-force-macroiterations", action="store_true")
    parser.add_argument("--svd-backend", choices=("scipy", "cupy", "auto"), default="scipy")
    parser.add_argument(
        "--hr-relative-cutoff",
        type=float,
        default=0.1,
        help="Keep modes with Huang-Rhys S/S_max at or above this cutoff.",
    )
    parser.add_argument(
        "--no-hr-selection",
        action="store_true",
        help="Disable Huang-Rhys relative mode selection.",
    )
    parser.add_argument("--train-epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden-size", default="16")
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--samples-max", type=int, default=None)
    parser.add_argument("--unique-min", type=int, default=None)
    parser.add_argument("--unique-max", type=int, default=None)
    parser.add_argument("--output-freq", type=int, default=50)
    parser.add_argument("--max-export-dim", type=int, default=1000000000)
    parser.add_argument("--training-device", choices=("auto", "cuda", "cpu", "torch_cpu"), default="auto")
    parser.add_argument("--irl-krylov-dim", type=int, default=6)
    parser.add_argument("--irl-krylov-every", type=int, default=10)
    parser.add_argument("--irl-overlap-eps", type=float, default=1e-7)
    parser.add_argument("--irl-distill-steps", type=int, default=30)
    parser.add_argument("--irl-distill-lr", type=float, default=5e-4)
    parser.add_argument("--irl-distill-grad-clip", type=float, default=10.0)
    parser.add_argument(
        "--compute-exact-diagnostics",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable exact diagonalization diagnostics for exported ELPH VMC states.",
    )
    parser.add_argument(
        "--export-frame-policy",
        choices=("final", "best_sampled_local_energy_last_1000"),
        default="best_sampled_local_energy_last_1000",
        help="Choose which optimized ELPH VMC frame is exported for spectra.",
    )
    parser.add_argument("--n-cutoff", type=int, default=None)
    parser.add_argument(
        "--mkct-reorthogonalize",
        type=int,
        default=1,
        help=(
            "Lanczos steps per full CF-MKCT reorthogonalization. "
            "The default 1 applies strict full reorthogonalization."
        ),
    )
    parser.add_argument(
        "--mkct-reorthogonalization-chunk-size",
        type=int,
        default=64,
        help=(
            "Maximum number of Krylov vectors per CF-MKCT full-"
            "reorthogonalization projection chunk."
        ),
    )
    parser.add_argument(
        "--mkct-reorthogonalization-memory-fraction",
        type=float,
        default=0.20,
        help=(
            "Maximum fraction of currently free GPU memory used for one "
            "CF-MKCT reorthogonalization projection chunk."
        ),
    )
    parser.add_argument(
        "--cutoff-tolerance",
        type=float,
        default=1e-3,
        help="Mean absolute spectral-change tolerance for automatic CF-MKCT cutoff selection.",
    )
    parser.add_argument("--xlim", type=float, default=50.0)
    parser.add_argument("--n-points", type=int, default=1000)
    parser.add_argument(
        "--reuse-existing",
        "--reuse-existing-models",
        "--no-force-retrain",
        action="store_true",
        dest="reuse_existing",
        help=(
            "Reuse matching SVD and ELPH-NQS artifacts when available; "
            "train/export only missing artifacts."
        ),
    )
    parser.add_argument("--keep-going", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--h2-cached-qphonon-fallback", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument(
        "--no-overlay",
        action="store_true",
        help="Skip VMC-vs-IRL overlay PNGs.",
    )
    args = parser.parse_args(argv)
    if args.data_names is None:
        args.data_names = (
            list(args.positional_data_names)
            if args.positional_data_names
            else list(DEFAULT_DATASETS)
        )
    del args.positional_data_names

    print(
        "Benchmark runtime: "
        f"python={sys.executable}; root={ROOT}; "
        f"aurora_mkct={Path(aurora_mkct.__file__).resolve()}",
        flush=True,
    )

    rows = []
    for data_name in args.data_names:
        try:
            print(f"=== {data_name}: VMC MKCT-NQS-ELPH benchmark ===", flush=True)
            rows.extend(_run_dataset(data_name, args))
        except Exception as exc:
            cache_info = _clear_accelerator_caches(f"{data_name} failure")
            traceback.print_exc()
            if not args.keep_going:
                raise
            rows.append(
                {
                    "data_name": data_name,
                    "phonon_variant": ",".join(args.phonon_variants),
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    **cache_info,
                }
            )
            print(f"{data_name}: failed ({type(exc).__name__}: {exc})", flush=True)

    result_root = Path(args.result_root)
    manifest = result_root / "irl_mkct_nqs_elph_spectra_manifest.csv"
    summary = result_root / "irl_mkct_nqs_elph_spectra_summary.json"
    _write_manifest(manifest, rows)
    overlays = _write_method_overlays(
        rows, result_root, no_plot=bool(args.no_plot or args.no_overlay)
    )
    summary.write_text(
        json.dumps(
            {"config": vars(args), "rows": rows, "overlays": overlays},
            indent=2,
            sort_keys=True,
            default=str,
        )
        + "\n"
    )
    print(f"Manifest: {manifest}")
    print(f"Summary: {summary}")
    if overlays:
        print(f"Overlay PNGs: {len(overlays)}")
    if any(row.get("status") != "ok" for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
