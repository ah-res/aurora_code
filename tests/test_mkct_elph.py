import json
import pickle

import numpy as np
import scipy.sparse as sp

from snqs_kpm.mkct import (
    CFMKCT,
    MKCT_AS,
    MKCT_NQS_ELPH_AS,
    export_mkct_elph_nqs_artifacts,
    load_mkct_elph_data,
)
from snqs_kpm.elph import (
    export_elph_nqs_artifacts,
)
from snqs_kpm.filenames import elph_nqs_artifact_name, nqs_artifact_name


def _write_mkct_dataset(tmp_path, data_name):
    dataset_dir = tmp_path / data_name
    dataset_dir.mkdir()
    hamiltonian = sp.diags([0.0, 1.0, 2.0, 3.0], format="csr")
    dipole = sp.csr_matrix(
        [
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    with (dataset_dir / f"{data_name}_ham_sp.pkl").open("wb") as handle:
        pickle.dump(hamiltonian, handle)
    with (dataset_dir / f"{data_name}_dip_sp_XYZ.pkl").open("wb") as handle:
        pickle.dump([dipole], handle)
    metadata = {
        "active_orbitals": [0, 1],
        "n_alpha": 1,
        "n_beta": 1,
        "sector_dimension": 4,
        "electronic_structure_backend": "pyscf",
        "operator_hf_energy": 0.0,
    }
    with (dataset_dir / f"{data_name}_active_space.json").open("w") as handle:
        json.dump(metadata, handle)


def test_load_mkct_elph_data_extends_hamiltonian_and_dipoles(tmp_path):
    data_name = "toy"
    _write_mkct_dataset(tmp_path, data_name)
    couplings = np.full((4, 1), 0.1)

    hamiltonian, dipoles, ground_state, ground_energy = load_mkct_elph_data(
        data_name,
        path_root=tmp_path,
        couplings=couplings,
        phonon_frequencies=[0.25],
        phonon_cutoffs=[1],
    )

    assert hamiltonian.shape == (8, 8)
    assert dipoles[0].shape == (8, 8)
    assert ground_state.shape == (8,)
    assert np.isfinite(ground_energy)


def test_mkct_elph_hamiltonian_includes_pure_phonon_term(tmp_path):
    data_name = "toy"
    _write_mkct_dataset(tmp_path, data_name)
    couplings = np.zeros((4, 1))

    hamiltonian, _, _, _ = load_mkct_elph_data(
        data_name,
        path_root=tmp_path,
        couplings=couplings,
        phonon_frequencies=[0.25],
        phonon_cutoffs=[1],
    )

    np.testing.assert_allclose(
        np.diag(hamiltonian.toarray()),
        np.array([0.0, 0.25, 1.0, 1.25, 2.0, 2.25, 3.0, 3.25]),
        atol=1e-12,
    )


def test_mkct_elph_and_nqs_export_use_same_hamiltonian(tmp_path):
    data_name = "toy"
    _write_mkct_dataset(tmp_path, data_name)
    couplings = np.zeros((4, 1))

    direct_hamiltonian, _, _, _ = load_mkct_elph_data(
        data_name,
        path_root=tmp_path,
        couplings=couplings,
        phonon_frequencies=[0.25],
        phonon_cutoffs=[1],
    )
    export_mkct_elph_nqs_artifacts(
        data_name,
        path_root=tmp_path,
        couplings=couplings,
        phonon_frequencies=[0.25],
        phonon_cutoffs=[1],
        train_epochs=0,
    )
    cached_path = tmp_path / data_name / elph_nqs_artifact_name(
        data_name, "ham_sp.pkl"
    )
    with cached_path.open("rb") as handle:
        cached_hamiltonian = sp.csr_matrix(pickle.load(handle))

    np.testing.assert_allclose(
        cached_hamiltonian.toarray(),
        direct_hamiltonian.toarray(),
        atol=1e-12,
    )


def test_mkct_as_uses_elph_path_when_requested(tmp_path):
    data_name = "toy"
    _write_mkct_dataset(tmp_path, data_name)
    couplings = np.full((4, 1), 0.1)

    energy, intensity, info = MKCT_AS(
        data_name,
        N_cutoff=2,
        XLIM=50,
        SAVE=False,
        path_root=tmp_path,
        broadening_eV=0,
        n_points=50,
        electron_phonon_coupling=True,
        electron_phonon_couplings=couplings,
        electron_phonon_frequencies=[0.25],
        phonon_cutoffs=[1],
        elph_eigsh_tol=1e-5,
        elph_eigsh_maxiter=123,
        return_info=True,
    )

    assert energy.shape == intensity.shape == (50,)
    assert np.isfinite(intensity).all()
    assert info["electron_phonon_coupling"] is True
    assert info["broadening_eV"] is None
    assert info["elph_eigsh_tol"] == 1e-5
    assert info["elph_eigsh_maxiter"] == 123


def test_mkct_moment_alpha_matches_direct_lanczos_coefficients():
    hamiltonian = sp.csr_matrix(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.2 + 0.05j, 0.0],
            [0.0, 0.2 - 0.05j, 2.0, 0.3],
            [0.0, 0.0, 0.3, 3.0],
        ],
        dtype=np.complex128,
    )
    dipole = sp.csr_matrix(
        [
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.complex128,
    )
    ground_state = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    direct = CFMKCT(
        hamiltonian,
        [dipole],
        N_cutoff=3,
        psi0=ground_state,
        E0=0.0,
        reorthogonalize=1,
    )
    moment_alpha = CFMKCT(
        hamiltonian,
        [dipole],
        N_cutoff=3,
        psi0=ground_state,
        E0=0.0,
        reorthogonalize=1,
        moment_alpha=True,
    )

    direct_alphas, direct_betas = direct.build_jacobi()
    moment_alphas, moment_betas = moment_alpha.build_jacobi()

    np.testing.assert_allclose(moment_alphas[0], direct_alphas[0], atol=1e-12)
    np.testing.assert_allclose(moment_betas[0], direct_betas[0], atol=1e-12)


def test_mkct_scaled_lanczos_matches_direct_coefficients():
    hamiltonian = sp.csr_matrix(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.2 + 0.05j, 0.0],
            [0.0, 0.2 - 0.05j, 2.0, 0.3],
            [0.0, 0.0, 0.3, 3.0],
        ],
        dtype=np.complex128,
    )
    dipole = sp.csr_matrix(
        [
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.complex128,
    )
    ground_state = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    direct = CFMKCT(hamiltonian, [dipole], 3, ground_state, 0.0)
    scaled = CFMKCT(
        hamiltonian,
        [dipole],
        3,
        ground_state,
        0.0,
        lanczos_scaling=True,
    )

    direct_alphas, direct_betas = direct.build_jacobi()
    scaled_alphas, scaled_betas = scaled.build_jacobi()

    np.testing.assert_allclose(scaled_alphas[0], direct_alphas[0], atol=1e-12)
    np.testing.assert_allclose(scaled_betas[0], direct_betas[0], atol=1e-12)
    assert scaled.lanczos_scale > 0


def test_mkct_scaled_moment_alpha_bases_match_direct_coefficients():
    hamiltonian = sp.csr_matrix(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.2 + 0.05j, 0.0],
            [0.0, 0.2 - 0.05j, 2.0, 0.3],
            [0.0, 0.0, 0.3, 3.0],
        ],
        dtype=np.complex128,
    )
    dipole = sp.csr_matrix(
        [
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.complex128,
    )
    ground_state = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    direct = CFMKCT(hamiltonian, [dipole], 3, ground_state, 0.0)
    direct_alphas, direct_betas = direct.build_jacobi()
    for basis in ("scaled_power", "chebyshev"):
        moment_model = CFMKCT(
            hamiltonian,
            [dipole],
            3,
            ground_state,
            0.0,
            moment_alpha=True,
            moment_alpha_basis=basis,
        )
        moment_alphas, moment_betas = moment_model.build_jacobi()

        np.testing.assert_allclose(
            moment_alphas[0], direct_alphas[0], atol=1e-12
        )
        np.testing.assert_allclose(moment_betas[0], direct_betas[0], atol=1e-12)


def test_mkct_as_reports_moment_alpha_option(tmp_path):
    data_name = "toy"
    _write_mkct_dataset(tmp_path, data_name)

    _, _, info = MKCT_AS(
        data_name,
        N_cutoff=1,
        SAVE=False,
        path_root=tmp_path,
        n_points=20,
        return_info=True,
        moment_alpha=True,
        moment_alpha_basis="chebyshev",
    )

    assert info["moment_alpha"] is True
    assert info["moment_alpha_basis"] == "chebyshev"
    assert info["lanczos_scaling"] is False
    assert info["lanczos_scale"] > 0


def test_mkct_as_uses_exported_elph_nqs_artifacts(tmp_path):
    data_name = "toy"
    _write_mkct_dataset(tmp_path, data_name)
    hamiltonian = sp.diags([0.0, 1.0, 2.0, 3.0], format="csr")
    dipole = sp.csr_matrix(
        [
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
        ]
    )
    export_elph_nqs_artifacts(
        data_name,
        hamiltonian,
        [dipole],
        path_root=tmp_path,
    )
    dataset_dir = tmp_path / data_name
    assert (dataset_dir / elph_nqs_artifact_name(data_name, "ham_sp.pkl")).is_file()

    energy, intensity, info = MKCT_AS(
        data_name,
        N_cutoff=1,
        SAVE=False,
        path_root=tmp_path,
        electron_phonon_coupling=True,
        electron_phonon_couplings=np.zeros((4, 1)),
        electron_phonon_frequencies=[0.0],
        phonon_cutoffs=[1],
        use_nqs=True,
        return_info=True,
    )

    assert energy.shape == intensity.shape
    assert np.isfinite(intensity).all()
    assert info["electron_phonon_coupling"] is True


def test_mkct_nqs_elph_wrapper_exports_and_loads_artifacts(tmp_path):
    data_name = "toy"
    _write_mkct_dataset(tmp_path, data_name)
    couplings = np.zeros((4, 1))

    energy, intensity, info = MKCT_NQS_ELPH_AS(
        data_name,
        N_cutoff=1,
        SAVE=False,
        path_root=tmp_path,
        electron_phonon_couplings=couplings,
        electron_phonon_frequencies=[0.0],
        phonon_cutoffs=[0],
        export_if_missing=True,
        elph_nqs_train_epochs=1,
        return_info=True,
        n_points=20,
    )
    dataset_dir = tmp_path / data_name

    assert (dataset_dir / elph_nqs_artifact_name(data_name, "ham_sp.pkl")).is_file()
    assert (dataset_dir / elph_nqs_artifact_name(data_name, "psi0.npy")).is_file()
    assert energy.shape == intensity.shape == (20,)
    assert np.isfinite(intensity).all()
    assert info["workflow"] == "mkct_NQS_elph"
    assert info["use_nqs"] is True
    assert info["electron_phonon_coupling"] is True


def test_mkct_nqs_elph_ignores_fully_electronic_nqs_cache(tmp_path):
    data_name = "toy"
    _write_mkct_dataset(tmp_path, data_name)
    dataset_dir = tmp_path / data_name
    couplings = np.zeros((4, 1))
    electronic_hamiltonian = sp.diags([0.0, 1.0, 2.0, 3.0], format="csr")
    electronic_dipole = sp.identity(4, dtype=np.complex128, format="csr")

    with (dataset_dir / nqs_artifact_name(data_name, "ham_sp.pkl")).open("wb") as handle:
        pickle.dump(electronic_hamiltonian, handle)
    with (dataset_dir / nqs_artifact_name(data_name, "dip_sp_XYZ.pkl")).open(
        "wb"
    ) as handle:
        pickle.dump([electronic_dipole], handle)
    np.save(dataset_dir / nqs_artifact_name(data_name, "psi0.npy"), np.eye(4)[0])
    np.save(
        dataset_dir / nqs_artifact_name(data_name, "e_gs_HSC_NOM.npy"),
        np.asarray([0.0]),
    )

    _, _, info = MKCT_NQS_ELPH_AS(
        data_name,
        N_cutoff=1,
        SAVE=False,
        path_root=tmp_path,
        electron_phonon_couplings=couplings,
        electron_phonon_frequencies=[0.25],
        phonon_cutoffs=[1],
        export_if_missing=True,
        n_points=20,
        return_info=True,
    )
    with (dataset_dir / elph_nqs_artifact_name(data_name, "ham_sp.pkl")).open(
        "rb"
    ) as handle:
        elph_hamiltonian = pickle.load(handle)

    assert elph_hamiltonian.shape == (8, 8)
    assert info["workflow"] == "mkct_NQS_elph"


def test_mkct_nqs_elph_mixed_flag_with_zero_epochs_exports_exact(tmp_path):
    data_name = "toy"
    _write_mkct_dataset(tmp_path, data_name)
    couplings = np.zeros((4, 1))

    _, _, info = MKCT_NQS_ELPH_AS(
        data_name,
        N_cutoff=1,
        SAVE=False,
        path_root=tmp_path,
        electron_phonon_couplings=couplings,
        electron_phonon_frequencies=[0.0],
        phonon_cutoffs=[0],
        export_if_missing=True,
        elph_nqs_train_epochs=0,
        elph_nqs_mixed=True,
        return_info=True,
        n_points=20,
    )

    assert info["workflow"] == "mkct_NQS_elph"


def test_mkct_nqs_elph_rebuilds_invalid_existing_cache(tmp_path):
    data_name = "toy"
    _write_mkct_dataset(tmp_path, data_name)
    dataset_dir = tmp_path / data_name
    couplings = np.zeros((4, 1))
    bad_path = dataset_dir / elph_nqs_artifact_name(data_name, "ham_sp.pkl")
    bad_path.write_text("version https://invalid-cache-placeholder\n")
    (dataset_dir / elph_nqs_artifact_name(data_name, "dip_sp_XYZ.pkl")).write_text(
        "version https://invalid-cache-placeholder\n"
    )
    np.save(dataset_dir / elph_nqs_artifact_name(data_name, "psi0.npy"), np.ones(4))
    np.save(
        dataset_dir / elph_nqs_artifact_name(data_name, "e_gs_HSC_NOM.npy"),
        np.asarray([0.0]),
    )

    _, _, info = MKCT_NQS_ELPH_AS(
        data_name,
        N_cutoff=1,
        SAVE=False,
        path_root=tmp_path,
        electron_phonon_couplings=couplings,
        electron_phonon_frequencies=[0.0],
        phonon_cutoffs=[0],
        export_if_missing=True,
        n_points=20,
        return_info=True,
    )

    with bad_path.open("rb") as handle:
        assert pickle.load(handle).shape == (4, 4)
    assert info["workflow"] == "mkct_NQS_elph"


def test_mkct_nqs_elph_save_tag_is_distinct(tmp_path):
    data_name = "toy"
    _write_mkct_dataset(tmp_path, data_name)
    couplings = np.zeros((4, 1))
    export_mkct_elph_nqs_artifacts(
        data_name,
        path_root=tmp_path,
        couplings=couplings,
        phonon_frequencies=[0.0],
        phonon_cutoffs=[0],
    )

    MKCT_NQS_ELPH_AS(
        data_name,
        N_cutoff=1,
        SAVE=True,
        path_root=tmp_path,
        electron_phonon_couplings=couplings,
        electron_phonon_frequencies=[0.0],
        phonon_cutoffs=[0],
        n_points=20,
    )
    dataset_dir = tmp_path / data_name

    assert (dataset_dir / f"{data_name}_energy_mkct_NQS_elph.npy").is_file()
    assert (dataset_dir / f"{data_name}_intensity_mkct_NQS_elph.npy").is_file()
    assert not (dataset_dir / f"{data_name}_energy_mkct_elph.npy").is_file()
