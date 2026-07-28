import numpy as np
import scipy.sparse as sp

from snqs_kpm.elph import (
    build_encoded_paper_elph_hamiltonian,
    build_half_encoded_paper_elph_hamiltonian,
    build_paper_elph_hamiltonian,
    build_spinless_holstein_electronic_hamiltonian,
    build_spinless_holstein_hamiltonian,
    encoder_orthonormality_error,
    exact_ground_state,
    export_paper_elph_nqs_artifacts,
    phonon_number,
    run_variational_encoder_macroiterations,
    spinless_electron_basis,
    train_full_product_nqs,
)
from snqs_kpm.filenames import nqs_artifact_name
from snqs_kpm.mkct import MKCT_AS


def test_paper_elph_hamiltonian_includes_harmonic_energy():
    electronic = sp.csr_matrix([[0.0]])
    electron_states = np.array([[1]], dtype=np.int8)
    hamiltonian = build_paper_elph_hamiltonian(
        electronic,
        electron_states,
        couplings=np.array([[0.0]]),
        phonon_frequencies=np.array([0.7]),
        phonon_cutoffs=[2],
    )

    np.testing.assert_allclose(
        hamiltonian.toarray(),
        0.7 * phonon_number(2).toarray(),
    )


def test_spinless_holstein_matches_two_site_reference_shape():
    hamiltonian, basis = build_spinless_holstein_hamiltonian(
        n_sites=2,
        phonon_cutoff=1,
        n_electrons=1,
        hopping=1.0,
        omega=1.0,
        coupling=0.5,
        periodic=False,
    )

    assert basis.electron_states.shape == (2, 2)
    assert basis.phonon_states.shape == (4, 2)
    assert hamiltonian.shape == (8, 8)
    assert np.max(np.abs((hamiltonian - hamiltonian.getH()).data), initial=0.0) == 0.0


def test_full_product_nqs_training_approaches_exact_ground_state():
    hamiltonian, _ = build_spinless_holstein_hamiltonian(
        n_sites=2,
        phonon_cutoff=1,
        n_electrons=1,
        hopping=1.0,
        omega=1.0,
        coupling=0.2,
        periodic=False,
    )
    exact_energy, _ = exact_ground_state(hamiltonian)

    _, _, trained_energy, history = train_full_product_nqs(
        hamiltonian,
        n_epochs=600,
        lr=0.08,
        seed=7,
    )

    assert history[-1] < history[0]
    assert trained_energy < exact_energy + 5e-3


def test_export_paper_elph_nqs_artifacts(tmp_path):
    data_name = "paper_toy"
    hamiltonian = sp.diags([0.0, 1.0], format="csr")
    dipole = sp.csr_matrix([[0.0, 1.0], [1.0, 0.0]])
    summary = export_paper_elph_nqs_artifacts(
        data_name,
        hamiltonian,
        [dipole],
        path_root=tmp_path,
    )

    dataset_dir = tmp_path / data_name
    assert summary["dimension"] == 2
    assert (dataset_dir / nqs_artifact_name(data_name, "ham_sp.pkl")).is_file()
    assert (dataset_dir / nqs_artifact_name(data_name, "dip_sp_XYZ.pkl")).is_file()
    assert (dataset_dir / nqs_artifact_name(data_name, "psi0.npy")).is_file()
    assert (dataset_dir / nqs_artifact_name(data_name, "e_gs_HSC_NOM.npy")).is_file()


def test_spinless_electron_basis_fixed_particle_count():
    states = spinless_electron_basis(4, n_electrons=2)

    assert states.shape == (6, 4)
    np.testing.assert_array_equal(states.sum(axis=1), np.full(6, 2))


def test_encoded_hamiltonian_matches_full_when_c_is_identity():
    electronic, electron_states = build_spinless_holstein_electronic_hamiltonian(
        n_sites=2,
        n_electrons=1,
        hopping=1.0,
        periodic=False,
    )
    couplings = np.eye(2) * 0.3
    frequencies = np.ones(2)
    full_hamiltonian = build_paper_elph_hamiltonian(
        electronic,
        electron_states,
        couplings,
        frequencies,
        phonon_cutoffs=[1, 1],
    )
    encoders = [np.eye(2), np.eye(2)]
    encoded_hamiltonian, _ = build_encoded_paper_elph_hamiltonian(
        electronic,
        electron_states,
        couplings,
        frequencies,
        encoders,
    )

    np.testing.assert_allclose(
        encoded_hamiltonian.toarray(),
        full_hamiltonian.toarray(),
        atol=1e-12,
    )


def test_half_encoded_hamiltonian_matches_full_for_identity_non_target_encoder():
    electronic, electron_states = build_spinless_holstein_electronic_hamiltonian(
        n_sites=2,
        n_electrons=1,
        hopping=1.0,
        periodic=False,
    )
    couplings = np.eye(2) * 0.3
    frequencies = np.ones(2)
    full_hamiltonian = build_paper_elph_hamiltonian(
        electronic,
        electron_states,
        couplings,
        frequencies,
        phonon_cutoffs=[1, 1],
    )
    half_encoded_hamiltonian, half_basis = build_half_encoded_paper_elph_hamiltonian(
        electronic,
        electron_states,
        couplings,
        frequencies,
        encoders=[np.eye(2), np.eye(2)],
        target_mode=1,
    )

    assert half_basis.phonon_states.shape == (4, 2)
    np.testing.assert_allclose(
        half_encoded_hamiltonian.toarray(),
        full_hamiltonian.toarray(),
        atol=1e-12,
    )


def test_variational_encoder_macroiteration_exports_mkct_artifacts(tmp_path):
    result = run_variational_encoder_macroiterations(
        n_sites=2,
        full_phonon_levels=3,
        encoded_phonon_levels=2,
        n_electrons=1,
        hopping=1.0,
        omega=1.0,
        coupling=0.4,
        periodic=False,
        macroiterations=3,
    )
    initial_energy = result["history"][0]["energy"]

    assert result["energy"] <= initial_energy + 1e-10
    assert result["history"][0]["eq13_residual_after"] <= (
        result["history"][0]["eq13_residual_before"] + 1e-8
    )
    assert result["hamiltonian"].shape == (8, 8)
    assert result["psi0"].shape == (8,)
    for encoder in result["encoders"]:
        assert encoder.shape == (3, 2)
        assert encoder_orthonormality_error(encoder) < 1e-12

    data_name = "variational_encoder_toy"
    export_paper_elph_nqs_artifacts(
        data_name,
        result["hamiltonian"],
        result["dipoles"],
        path_root=tmp_path,
        psi0=result["psi0"],
        energy=result["energy"],
    )
    energy, intensity, info = MKCT_AS(
        data_name,
        path_root=tmp_path,
        electron_phonon_coupling=True,
        use_nqs=True,
        N_cutoff=1,
        SAVE=False,
        n_points=20,
        return_info=True,
    )

    assert energy.shape == intensity.shape == (20,)
    assert np.isfinite(intensity).all()
    assert info["electron_phonon_coupling"] is True


def test_variational_encoder_dfsane_smoke():
    result = run_variational_encoder_macroiterations(
        n_sites=1,
        full_phonon_levels=2,
        encoded_phonon_levels=1,
        n_electrons=1,
        hopping=0.0,
        omega=1.0,
        coupling=0.1,
        periodic=False,
        macroiterations=1,
    )

    assert np.isfinite(result["energy"])
    assert result["hamiltonian"].shape == (1, 1)
    assert np.isfinite(result["history"][0]["eq13_residual_after"])
    assert encoder_orthonormality_error(result["encoders"][0]) < 1e-12
