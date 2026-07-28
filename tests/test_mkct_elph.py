import json
import pickle

import numpy as np
import scipy.sparse as sp

from snqs_kpm.mkct import CFMKCT, MKCT_AS, load_mkct_elph_data
from snqs_kpm.elph import export_paper_elph_nqs_artifacts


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
        phonon_cutoffs=[1],
    )

    assert hamiltonian.shape == (8, 8)
    assert dipoles[0].shape == (8, 8)
    assert ground_state.shape == (8,)
    assert np.isfinite(ground_energy)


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
    export_paper_elph_nqs_artifacts(
        data_name,
        hamiltonian,
        [dipole],
        path_root=tmp_path,
    )

    energy, intensity, info = MKCT_AS(
        data_name,
        N_cutoff=1,
        SAVE=False,
        path_root=tmp_path,
        electron_phonon_coupling=True,
        electron_phonon_couplings=np.zeros((4, 1)),
        phonon_cutoffs=[1],
        use_nqs=True,
        return_info=True,
    )

    assert energy.shape == intensity.shape
    assert np.isfinite(intensity).all()
    assert info["electron_phonon_coupling"] is True
