import numpy as np
import pytest
import scipy.sparse as sp
import torch

from aurora_mkct.elph import (
    MixedRadixAutoregressiveNQS,
    build_encoded_elph_hamiltonian,
    build_half_encoded_elph_hamiltonian,
    build_elph_hamiltonian,
    build_spinless_holstein_electronic_hamiltonian,
    build_spinless_holstein_hamiltonian,
    electron_count_mask,
    encoder_orthonormality_error,
    exact_ground_state,
    export_elph_nqs_artifacts,
    lift_electronic_state_to_elph,
    mixed_radix_specs_for_basis,
    mixed_radix_state_table,
    phonon_number,
    qubit_phonon_specs_for_basis,
    qubit_phonon_state_table,
    run_variational_encoder_macroiterations,
    spinless_electron_basis,
    train_full_product_nqs,
    train_mixed_radix_elph_nqs,
    train_qubit_phonon_elph_nqs,
)
from aurora_mkct.elph.elph_nqs import _torch_sparse_from_scipy
import aurora_mkct.elph.elph_nqs as elph_nqs_module
from aurora_mkct.filenames import elph_nqs_artifact_name
from aurora_mkct.mkct import MKCT_AS


def test_elph_hamiltonian_includes_harmonic_energy():
    electronic = sp.csr_matrix([[0.0]])
    electron_states = np.array([[1]], dtype=np.int8)
    hamiltonian = build_elph_hamiltonian(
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


def test_exact_ground_state_auto_falls_back_when_cupy_unavailable(monkeypatch):
    hamiltonian = sp.diags([2.0, -1.0, 0.5], format="csr")

    def fail_cupy(*args, **kwargs):
        raise RuntimeError("no cuda backend")

    monkeypatch.setattr(elph_nqs_module, "_cupy_ground_state", fail_cupy)
    with pytest.warns(RuntimeWarning, match="falling back to SciPy"):
        energy, psi = exact_ground_state(hamiltonian, backend="auto")

    np.testing.assert_allclose(energy, -1.0)
    np.testing.assert_allclose(abs(psi[1]), 1.0)


def test_exact_ground_state_rejects_unknown_backend():
    with pytest.raises(ValueError, match="backend"):
        exact_ground_state(sp.identity(2, format="csr"), backend="unknown")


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


def test_mixed_radix_basis_matches_product_ordering():
    _, basis = build_spinless_holstein_hamiltonian(
        n_sites=2,
        phonon_cutoff=1,
        n_electrons=1,
        hopping=1.0,
        omega=1.0,
        coupling=0.2,
        periodic=False,
    )

    specs = mixed_radix_specs_for_basis(basis)
    labels = mixed_radix_state_table(basis)

    assert [variable.radix for variable in specs] == [2, 2, 2, 2]
    assert [variable.kind for variable in specs] == [
        "electron_site",
        "electron_site",
        "phonon",
        "phonon",
    ]
    assert labels.shape == (8, 4)
    np.testing.assert_array_equal(labels, basis.product_states())
    assert electron_count_mask(labels, n_electron_variables=2, n_electrons=1).all()


def test_mixed_radix_nqs_returns_normalized_finite_state():
    _, basis = build_spinless_holstein_hamiltonian(
        n_sites=2,
        phonon_cutoff=1,
        n_electrons=1,
        hopping=1.0,
        omega=1.0,
        coupling=0.2,
        periodic=False,
    )
    labels = mixed_radix_state_table(basis)
    model = MixedRadixAutoregressiveNQS(
        mixed_radix_specs_for_basis(basis),
        hidden_size=(4,),
        seed=3,
    ).double()

    psi = model.psi(labels, normalize=True).detach().cpu().numpy()

    assert psi.shape == (8,)
    assert np.isfinite(psi).all()
    np.testing.assert_allclose(np.linalg.norm(psi), 1.0, atol=1e-12)


def test_mixed_radix_nqs_allows_single_level_phonon_variable():
    _, basis = build_spinless_holstein_hamiltonian(
        n_sites=1,
        phonon_cutoff=0,
        n_electrons=1,
        hopping=0.0,
        omega=1.0,
        coupling=0.0,
        periodic=False,
    )
    labels = mixed_radix_state_table(basis)
    model = MixedRadixAutoregressiveNQS(
        mixed_radix_specs_for_basis(basis),
        hidden_size=(4,),
        seed=13,
    ).double()

    psi = model.psi(labels, normalize=True).detach().cpu().numpy()

    assert [variable.radix for variable in mixed_radix_specs_for_basis(basis)] == [2, 1]
    np.testing.assert_allclose(np.linalg.norm(psi), 1.0, atol=1e-12)


def test_mixed_radix_nqs_training_improves_energy():
    hamiltonian, basis = build_spinless_holstein_hamiltonian(
        n_sites=2,
        phonon_cutoff=1,
        n_electrons=1,
        hopping=1.0,
        omega=1.0,
        coupling=0.2,
        periodic=False,
    )
    exact_energy, _ = exact_ground_state(hamiltonian)

    _, psi, trained_energy, history = train_mixed_radix_elph_nqs(
        hamiltonian,
        basis,
        n_epochs=300,
        lr=0.05,
        hidden_size=(8,),
        seed=5,
    )

    assert history[-1] < history[0]
    assert trained_energy < exact_energy + 5e-2
    np.testing.assert_allclose(np.linalg.norm(psi), 1.0, atol=1e-12)


def test_qubit_phonon_labels_encode_non_power_of_two_levels_with_warning():
    hamiltonian, basis = build_spinless_holstein_hamiltonian(
        n_sites=1,
        phonon_cutoff=2,
        n_electrons=1,
        hopping=0.0,
        omega=1.0,
        coupling=0.0,
        periodic=False,
    )

    with pytest.warns(UserWarning, match="unused bitstrings"):
        specs = qubit_phonon_specs_for_basis(basis)
    labels = qubit_phonon_state_table(basis)

    assert hamiltonian.shape == (3, 3)
    assert [variable.radix for variable in specs] == [2, 2, 2]
    assert [variable.kind for variable in specs] == [
        "electron_site",
        "phonon_qubit",
        "phonon_qubit",
    ]
    np.testing.assert_array_equal(
        labels,
        np.array(
            [
                [1, 0, 0],
                [1, 0, 1],
                [1, 1, 0],
            ],
            dtype=np.int64,
        ),
    )


def test_qubit_phonon_nqs_training_improves_energy():
    hamiltonian, basis = build_spinless_holstein_hamiltonian(
        n_sites=2,
        phonon_cutoff=1,
        n_electrons=1,
        hopping=1.0,
        omega=1.0,
        coupling=0.2,
        periodic=False,
    )
    exact_energy, _ = exact_ground_state(hamiltonian)

    _, psi, trained_energy, history = train_qubit_phonon_elph_nqs(
        hamiltonian,
        basis,
        n_epochs=300,
        lr=0.05,
        hidden_size=(8,),
        seed=5,
    )

    assert history[-1] < history[0]
    assert trained_energy < exact_energy + 5e-2
    np.testing.assert_allclose(np.linalg.norm(psi), 1.0, atol=1e-12)


def test_qubit_phonon_nqs_can_start_from_lifted_state():
    hamiltonian, basis = build_spinless_holstein_hamiltonian(
        n_sites=2,
        phonon_cutoff=1,
        n_electrons=1,
        hopping=1.0,
        omega=1.0,
        coupling=0.2,
        periodic=False,
    )
    initial_state = lift_electronic_state_to_elph(np.array([1.0, 0.0]), basis)

    _, psi, _, _ = train_qubit_phonon_elph_nqs(
        hamiltonian,
        basis,
        n_epochs=0,
        initial_state=initial_state,
        init_epochs=1,
        hidden_size=(8,),
    )

    assert abs(np.vdot(initial_state, psi)) > 0.1
    np.testing.assert_allclose(np.linalg.norm(psi), 1.0, atol=1e-12)


def test_mixed_radix_nqs_training_refuses_large_enumerated_basis():
    hamiltonian, basis = build_spinless_holstein_hamiltonian(
        n_sites=2,
        phonon_cutoff=1,
        n_electrons=1,
        hopping=1.0,
        omega=1.0,
        coupling=0.2,
        periodic=False,
    )

    try:
        train_mixed_radix_elph_nqs(
            hamiltonian,
            basis,
            n_epochs=1,
            hidden_size=(4,),
            max_dense_dimension=4,
        )
    except ValueError as error:
        assert "enumerates every coupled basis state" in str(error)
        assert "train_epochs=0" in str(error)
    else:
        raise AssertionError("large enumerated mixed-radix training did not fail")


def test_lift_electronic_state_to_elph_uses_phonon_vacuum():
    _, basis = build_spinless_holstein_hamiltonian(
        n_sites=2,
        phonon_cutoff=1,
        n_electrons=1,
        hopping=1.0,
        omega=1.0,
        coupling=0.2,
        periodic=False,
    )
    electronic_state = np.array([0.6 + 0.2j, 0.3 - 0.1j], dtype=np.complex128)

    lifted = lift_electronic_state_to_elph(electronic_state, basis)

    expected = np.zeros(8, dtype=np.complex128)
    expected[0] = electronic_state[0]
    expected[4] = electronic_state[1]
    expected = expected / np.linalg.norm(expected)
    np.testing.assert_allclose(lifted, expected)
    np.testing.assert_allclose(np.linalg.norm(lifted), 1.0, atol=1e-12)


def test_full_product_nqs_can_start_from_lifted_state():
    hamiltonian, basis = build_spinless_holstein_hamiltonian(
        n_sites=2,
        phonon_cutoff=1,
        n_electrons=1,
        hopping=1.0,
        omega=1.0,
        coupling=0.2,
        periodic=False,
    )
    initial_state = lift_electronic_state_to_elph(np.array([1.0, 0.0]), basis)

    _, psi, _, _ = train_full_product_nqs(
        hamiltonian,
        n_epochs=0,
        initial_state=initial_state,
    )

    overlap = abs(np.vdot(initial_state, psi))
    assert overlap > 0.999999


def test_torch_sparse_energy_matches_dense_reference():
    hamiltonian = sp.csr_matrix(
        [
            [1.0, 0.2 + 0.1j, 0.0],
            [0.2 - 0.1j, 2.0, 0.3],
            [0.0, 0.3, 3.0],
        ],
        dtype=np.complex128,
    )
    psi = torch.as_tensor(
        np.array([0.3 + 0.1j, 0.4 - 0.2j, 0.5 + 0.0j], dtype=np.complex128)
    )
    psi = psi / torch.linalg.vector_norm(psi)
    sparse_h = _torch_sparse_from_scipy(hamiltonian)
    dense_h = torch.as_tensor(hamiltonian.toarray(), dtype=torch.complex128)

    sparse_energy = torch.real(
        torch.vdot(psi, torch.sparse.mm(sparse_h, psi[:, None]).squeeze(1))
    )
    dense_energy = torch.real(torch.vdot(psi, dense_h @ psi))

    np.testing.assert_allclose(
        sparse_energy.detach().numpy(),
        dense_energy.detach().numpy(),
        atol=1e-12,
    )


def test_export_elph_nqs_artifacts(tmp_path):
    data_name = "elph_toy"
    hamiltonian = sp.diags([0.0, 1.0], format="csr")
    dipole = sp.csr_matrix([[0.0, 1.0], [1.0, 0.0]])
    summary = export_elph_nqs_artifacts(
        data_name,
        hamiltonian,
        [dipole],
        path_root=tmp_path,
        train_epochs=0,
    )

    dataset_dir = tmp_path / data_name
    assert summary["dimension"] == 2
    assert (dataset_dir / elph_nqs_artifact_name(data_name, "ham_sp.pkl")).is_file()
    assert (
        dataset_dir / elph_nqs_artifact_name(data_name, "dip_sp_XYZ.pkl")
    ).is_file()
    assert (dataset_dir / elph_nqs_artifact_name(data_name, "psi0.npy")).is_file()
    assert (
        dataset_dir / elph_nqs_artifact_name(data_name, "e_gs_HSC_NOM.npy")
    ).is_file()
    assert "training_history" not in summary


def test_export_mixed_radix_elph_nqs_artifacts_loads_mkct(tmp_path):
    data_name = "mixed_radix_elph_toy"
    hamiltonian, basis = build_spinless_holstein_hamiltonian(
        n_sites=2,
        phonon_cutoff=1,
        n_electrons=1,
        hopping=1.0,
        omega=1.0,
        coupling=0.2,
        periodic=False,
    )
    dipole = sp.diags(np.arange(hamiltonian.shape[0]), dtype=np.complex128, format="csr")

    summary = export_elph_nqs_artifacts(
        data_name,
        hamiltonian,
        [dipole],
        path_root=tmp_path,
        basis=basis,
        use_mixed_nqs=True,
        nqs_hidden_size=(8,),
        train_epochs=120,
        lr=0.05,
        seed=11,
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

    assert summary["dimension"] == hamiltonian.shape[0]
    dataset_dir = tmp_path / data_name
    assert (dataset_dir / elph_nqs_artifact_name(data_name, "training_history.csv")).is_file()
    assert (dataset_dir / elph_nqs_artifact_name(data_name, "training_curve.png")).is_file()
    assert (dataset_dir / elph_nqs_artifact_name(data_name, "training_curve.pdf")).is_file()
    assert energy.shape == intensity.shape == (20,)
    assert np.isfinite(intensity).all()
    assert info["electron_phonon_coupling"] is True


def test_export_qubit_phonon_elph_nqs_artifacts_loads_mkct(tmp_path):
    data_name = "qubit_phonon_elph_toy"
    hamiltonian, basis = build_spinless_holstein_hamiltonian(
        n_sites=1,
        phonon_cutoff=2,
        n_electrons=1,
        hopping=0.0,
        omega=1.0,
        coupling=0.0,
        periodic=False,
    )
    dipole = sp.csr_matrix(
        [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        dtype=np.complex128,
    )

    with pytest.warns(UserWarning, match="unused bitstrings"):
        summary = export_elph_nqs_artifacts(
            data_name,
            hamiltonian,
            [dipole],
            path_root=tmp_path,
            basis=basis,
            use_qubit_phonon_nqs=True,
            train_epochs=1,
            lr=0.05,
            seed=11,
        )
    energy, intensity, info = MKCT_AS(
        data_name,
        path_root=tmp_path,
        electron_phonon_coupling=True,
        use_nqs=True,
        elph_nqs_artifact_variant="qphonon",
        N_cutoff=1,
        SAVE=False,
        n_points=20,
        return_info=True,
    )

    assert summary["dimension"] == hamiltonian.shape[0]
    assert (
        tmp_path
        / data_name
        / elph_nqs_artifact_name(
            data_name, "training_history.csv", variant="qphonon"
        )
    ).is_file()
    assert (
        tmp_path
        / data_name
        / elph_nqs_artifact_name(
            data_name, "training_curve.png", variant="qphonon"
        )
    ).is_file()
    assert (
        tmp_path
        / data_name
        / elph_nqs_artifact_name(
            data_name, "training_curve.pdf", variant="qphonon"
        )
    ).is_file()
    assert energy.shape == intensity.shape == (20,)
    assert np.isfinite(intensity).all()
    assert info["electron_phonon_coupling"] is True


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
    full_hamiltonian = build_elph_hamiltonian(
        electronic,
        electron_states,
        couplings,
        frequencies,
        phonon_cutoffs=[1, 1],
    )
    encoders = [np.eye(2), np.eye(2)]
    encoded_hamiltonian, _ = build_encoded_elph_hamiltonian(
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
    full_hamiltonian = build_elph_hamiltonian(
        electronic,
        electron_states,
        couplings,
        frequencies,
        phonon_cutoffs=[1, 1],
    )
    half_encoded_hamiltonian, half_basis = build_half_encoded_elph_hamiltonian(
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
    assert result["history"][0]["encoder_residual_after"] <= (
        result["history"][0]["encoder_residual_before"] + 1e-8
    )
    assert result["hamiltonian"].shape == (8, 8)
    assert result["psi0"].shape == (8,)
    for encoder in result["encoders"]:
        assert encoder.shape == (3, 2)
        assert encoder_orthonormality_error(encoder) < 1e-12

    data_name = "variational_encoder_toy"
    export_elph_nqs_artifacts(
        data_name,
        result["hamiltonian"],
        result["dipoles"],
        path_root=tmp_path,
        psi0=result["psi0"],
        energy=result["energy"],
        artifact_variant="enc_f3_r2",
    )
    energy, intensity, info = MKCT_AS(
        data_name,
        path_root=tmp_path,
        electron_phonon_coupling=True,
        use_nqs=True,
        elph_nqs_artifact_variant="enc_f3_r2",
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
    assert np.isfinite(result["history"][0]["encoder_residual_after"])
    assert encoder_orthonormality_error(result["encoders"][0]) < 1e-12
