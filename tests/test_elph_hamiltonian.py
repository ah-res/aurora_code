import json
import pickle

import h5py
import numpy as np
import scipy.sparse as sp

from aurora_mkct.elph.hamiltonian import _active_space_states_and_indices
from aurora_mkct.elph import (
    build_conventional_electron_phonon_hamiltonian,
    build_electron_phonon_hamiltonian,
    calculate_pyscf_eph_couplings,
    calculate_pyscf_eph_couplings_and_frequencies,
    load_active_space_states,
    load_electronic_hamiltonian,
    load_vibrational_modes,
    parse_phonon_cutoffs,
    phonon_displacement,
    select_huang_rhys_modes_for_couplings,
    select_modes_huang_rhys,
)
from aurora_mkct.ops import PauliStrings, QubitOperator


def _write_dataset(
    tmp_path,
    data_name,
    hamiltonian,
    vibrational_data,
    *,
    write_sparse_hamiltonian=True,
    qubit_hamiltonian=None,
):
    dataset_dir = tmp_path / data_name
    dataset_dir.mkdir()
    if write_sparse_hamiltonian:
        with (dataset_dir / f"{data_name}_ham_sp.pkl").open("wb") as handle:
            pickle.dump(hamiltonian, handle)
    if qubit_hamiltonian is not None:
        with (dataset_dir / f"{data_name}_qubit_hamiltonian.pkl").open("wb") as handle:
            pickle.dump(qubit_hamiltonian, handle)
    with h5py.File(dataset_dir / f"{data_name}.hdf5", "w") as handle:
        geometry = handle.create_group("geometry")
        geometry.create_dataset(
            "atoms",
            data=[np.bytes_("H"), np.bytes_("H")],
        )
        geometry.create_dataset(
            "positions",
            data=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.7414]]),
        )
        handle.create_dataset("basis", data=np.bytes_("sto-3g"))
        handle.create_dataset("charge", data=0)
        handle.create_dataset("multiplicity", data=1)
        handle.create_dataset("canonical_orbitals", data=np.eye(2))
        handle.create_dataset("orbital_energies", data=np.array([-0.5, 0.2]))
        handle.create_dataset(
            "vibrational_data",
            data=np.bytes_(json.dumps(vibrational_data)),
        )
    active_space_metadata = {
        "active_orbitals": [0, 1],
        "n_alpha": 1,
        "n_beta": 1,
        "sector_dimension": hamiltonian.shape[0],
        "electronic_structure_backend": "pyscf",
        "operator_hf_energy": -1.0,
    }
    with (dataset_dir / f"{data_name}_active_space.json").open("w") as handle:
        json.dump(active_space_metadata, handle)
    return dataset_dir


def test_load_electronic_hamiltonian_and_vibrational_modes(tmp_path):
    data_name = "toy"
    hamiltonian = sp.csr_matrix([[0.0, 0.1], [0.1, 1.0]])
    vibrational_data = {
        "frequencies_cm1": [1000.0],
        "normal_modes": [[[1.0, 0.0, 0.0]]],
    }
    _write_dataset(tmp_path, data_name, hamiltonian, vibrational_data)

    loaded_hamiltonian = load_electronic_hamiltonian(
        data_name, path_root=tmp_path
    )
    loaded_modes = load_vibrational_modes(data_name, path_root=tmp_path)

    np.testing.assert_allclose(loaded_hamiltonian.toarray(), hamiltonian.toarray())
    assert loaded_modes == vibrational_data


def test_load_electronic_hamiltonian_reconstructs_from_qubit_without_saving(tmp_path):
    data_name = "toy"
    hamiltonian = sp.identity(4, format="csr", dtype=np.complex128)
    vibrational_data = {
        "frequencies_cm1": [1000.0],
        "normal_modes": [[[1.0, 0.0, 0.0]]],
    }
    dataset_dir = _write_dataset(
        tmp_path,
        data_name,
        hamiltonian,
        vibrational_data,
        write_sparse_hamiltonian=False,
        qubit_hamiltonian=QubitOperator((), 2.5),
    )

    loaded_hamiltonian = load_electronic_hamiltonian(
        data_name, path_root=tmp_path
    )

    np.testing.assert_allclose(loaded_hamiltonian.toarray(), 2.5 * np.eye(4))
    assert not (dataset_dir / f"{data_name}_ham_sp.pkl").exists()


def test_qubit_reconstruction_matches_generic_sparse_on_active_sector(tmp_path):
    data_name = "toy"
    hamiltonian = sp.identity(4, format="csr", dtype=np.complex128)
    vibrational_data = {
        "frequencies_cm1": [1000.0],
        "normal_modes": [[[1.0, 0.0, 0.0]]],
    }
    qubit_hamiltonian = (
        QubitOperator((), 1.25)
        + QubitOperator(((0, "Z"),), 0.5)
        + QubitOperator(((0, "X"), (2, "X")), 0.25)
        + QubitOperator(((1, "Y"), (3, "Y")), -0.75)
    )
    _write_dataset(
        tmp_path,
        data_name,
        hamiltonian,
        vibrational_data,
        write_sparse_hamiltonian=False,
        qubit_hamiltonian=qubit_hamiltonian,
    )
    metadata = {
        "active_orbitals": [0, 1],
        "n_alpha": 1,
        "n_beta": 1,
        "sector_dimension": hamiltonian.shape[0],
    }
    hilbert, _, sector_indices = _active_space_states_and_indices(metadata)

    loaded_hamiltonian = load_electronic_hamiltonian(data_name, path_root=tmp_path)
    full_reference = PauliStrings.from_aurora_mkct(
        hilbert, qubit_hamiltonian
    ).to_sparse()
    reference = full_reference[sector_indices][:, sector_indices]

    np.testing.assert_allclose(
        loaded_hamiltonian.toarray(), reference.toarray()
    )


def test_active_space_indices_match_netket_numbering_without_jax_buffer():
    metadata = {
        "active_orbitals": [0, 1],
        "n_alpha": 1,
        "n_beta": 1,
        "sector_dimension": 4,
    }

    hilbert, sector_states, sector_indices = _active_space_states_and_indices(
        metadata
    )

    expected = np.asarray(hilbert.states_to_numbers(sector_states), dtype=np.intp)
    np.testing.assert_array_equal(sector_indices, expected)


def test_build_conventional_electron_phonon_hamiltonian_matches_dense_reference():
    electron_energies = np.array([0.0, 5.0])
    electronic_hamiltonian = sp.diags(electron_energies, format="csr")
    states = np.array([[1, 0], [0, 1]])
    couplings = np.array([[0.3], [1.2]])
    cutoff = 2
    frequency = 0.7

    hamiltonian = build_conventional_electron_phonon_hamiltonian(
        electronic_hamiltonian,
        states,
        couplings,
        [cutoff],
        phonon_frequencies=[frequency],
    )

    displacement = phonon_displacement(cutoff).toarray()
    number = np.diag(np.arange(cutoff + 1, dtype=float))
    expected = sp.block_diag(
        [
            sp.csr_matrix(
                electron_energies[0] * np.eye(cutoff + 1)
                + frequency * number
                + couplings[0, 0] * displacement
            ),
            sp.csr_matrix(
                electron_energies[1] * np.eye(cutoff + 1)
                + frequency * number
                + couplings[1, 0] * displacement
            ),
        ],
        format="csr",
    ).toarray()

    np.testing.assert_allclose(hamiltonian.toarray(), expected)


def test_multimode_dimensions_and_cutoff_parsing():
    hamiltonian = sp.identity(2, format="csr")
    states = np.array([[1, 0], [0, 1]])
    couplings = np.array([[0.1, 0.2], [0.3, 0.4]])

    elph_hamiltonian = build_conventional_electron_phonon_hamiltonian(
        hamiltonian,
        states,
        couplings,
        parse_phonon_cutoffs("1,2", n_modes=2),
        phonon_frequencies=[0.5, 0.7],
    )

    assert parse_phonon_cutoffs("1", n_modes=2) == (1, 1)
    assert elph_hamiltonian.shape == (12, 12)


def test_dataset_builder_loads_hamiltonian_and_active_space_states(tmp_path):
    data_name = "toy"
    hamiltonian = sp.identity(4, format="csr")
    _write_dataset(
        tmp_path,
        data_name,
        hamiltonian,
        {"frequencies_cm1": [1000.0]},
    )

    states = load_active_space_states(data_name, path_root=tmp_path)
    couplings = np.zeros((states.shape[1], 1))
    elph_hamiltonian = build_electron_phonon_hamiltonian(
        data_name,
        couplings,
        [1],
        path_root=tmp_path,
        phonon_frequencies=[0.01],
    )

    assert states.shape == (4, 4)
    assert np.all(states[:, 0::2].sum(axis=1) == 1)
    assert np.all(states[:, 1::2].sum(axis=1) == 1)
    assert elph_hamiltonian.shape == (8, 8)
    np.testing.assert_allclose(
        np.diag(elph_hamiltonian.toarray()),
        np.array([1.0, 1.01, 1.0, 1.01, 1.0, 1.01, 1.0, 1.01]),
    )


def test_dataset_builder_calculates_pyscf_eph_couplings_when_none(
    monkeypatch, tmp_path
):
    import pyscf.eph

    class FakeEPH:
        def __init__(self, mf):
            self.mf = mf

        def kernel(self, mo_rep=False):
            assert mo_rep is True
            matrix = np.array(
                [
                    [[0.1, 9.0], [9.0, 0.2]],
                    [[0.3, 8.0], [8.0, 0.4]],
                ]
            )
            return matrix, np.array([0.01, 0.02])

    monkeypatch.setattr(pyscf.eph, "EPH", FakeEPH)

    data_name = "toy"
    _write_dataset(
        tmp_path,
        data_name,
        sp.identity(4, format="csr"),
        {"frequencies_cm1": [1000.0]},
    )

    couplings = calculate_pyscf_eph_couplings(data_name, path_root=tmp_path)
    couplings_with_freq, frequencies = calculate_pyscf_eph_couplings_and_frequencies(
        data_name, path_root=tmp_path
    )
    hamiltonian = build_electron_phonon_hamiltonian(
        data_name,
        phonon_cutoffs=[1, 1],
        path_root=tmp_path,
    )

    np.testing.assert_allclose(
        couplings,
        np.array(
            [
                [0.1, 0.3],
                [0.1, 0.3],
                [0.2, 0.4],
                [0.2, 0.4],
            ]
        ),
    )
    np.testing.assert_allclose(couplings_with_freq, couplings)
    np.testing.assert_allclose(frequencies, np.array([0.01, 0.02]))
    assert hamiltonian.shape == (16, 16)
    np.testing.assert_allclose(
        np.diag(hamiltonian.toarray())[:4],
        np.array([1.0, 1.02, 1.01, 1.03]),
    )


def test_select_modes_huang_rhys_keeps_cumulative_weight(capsys):
    omega = np.array([0.1, 0.2, 0.4])
    g = np.array([0.1, 0.1, 0.1])

    selected, omega_selected, g_selected, s_all = select_modes_huang_rhys(
        omega, g, cutoff=0.01
    )

    np.testing.assert_array_equal(selected, np.array([0, 1, 2]))
    np.testing.assert_allclose(omega_selected, omega)
    np.testing.assert_allclose(g_selected, g)
    np.testing.assert_allclose(s_all, g ** 2 / (2.0 * omega ** 3))
    assert "KEPT" in capsys.readouterr().out


def test_select_huang_rhys_modes_for_couplings_filters_columns():
    couplings = np.array(
        [
            [0.3, 0.01, 0.01],
            [0.3, 0.01, 0.01],
        ]
    )
    frequencies = np.array([0.1, 0.2, 0.4])

    filtered, cutoffs, selected, mode_g, s_all = (
        select_huang_rhys_modes_for_couplings(
            couplings,
            frequencies,
            phonon_cutoffs="1",
            cutoff=0.01,
        )
    )

    np.testing.assert_allclose(filtered, couplings[:, :1])
    assert cutoffs == (1,)
    np.testing.assert_array_equal(selected, np.array([0]))
    np.testing.assert_allclose(mode_g, np.sqrt(np.mean(couplings ** 2, axis=0)))
    assert s_all[0] > 0.99 * np.sum(s_all)


def test_psi4_dataset_is_rejected(tmp_path):
    data_name = "toy"
    _write_dataset(
        tmp_path,
        data_name,
        sp.identity(4, format="csr"),
        {"frequencies_cm1": [1000.0], "backend": "pyscf"},
    )
    metadata_path = tmp_path / data_name / f"{data_name}_active_space.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["electronic_structure_backend"] = "psi4"
    metadata_path.write_text(json.dumps(metadata))

    for loader in (
        load_electronic_hamiltonian,
        load_vibrational_modes,
        load_active_space_states,
        calculate_pyscf_eph_couplings,
    ):
        try:
            loader(data_name, path_root=tmp_path)
        except ValueError as error:
            assert "backend='pyscf'" in str(error)
        else:
            raise AssertionError("Psi4 dataset should be rejected")


def test_psi4_vibrational_modes_are_rejected(tmp_path):
    data_name = "toy"
    _write_dataset(
        tmp_path,
        data_name,
        sp.identity(4, format="csr"),
        {"frequencies_cm1": [1000.0], "backend": "psi4"},
    )

    for loader in (load_vibrational_modes, calculate_pyscf_eph_couplings):
        try:
            loader(data_name, path_root=tmp_path)
        except ValueError as error:
            assert "Psi4-generated vibrational inputs" in str(error)
        else:
            raise AssertionError("Psi4 vibrational data should be rejected")


def test_nqs_true_raises_not_implemented(tmp_path):
    data_name = "toy"
    _write_dataset(
        tmp_path,
        data_name,
        sp.identity(1, format="csr"),
        {"frequencies_cm1": [1000.0]},
    )

    for loader in (load_electronic_hamiltonian, load_vibrational_modes):
        try:
            loader(data_name, path_root=tmp_path, nqs=True)
        except NotImplementedError:
            pass
        else:
            raise AssertionError("nqs=True should raise NotImplementedError")

    try:
        build_electron_phonon_hamiltonian(
            data_name,
            np.array([[0.1]]),
            [1],
            path_root=tmp_path,
            nqs=True,
        )
    except NotImplementedError:
        pass
    else:
        raise AssertionError("nqs=True should raise NotImplementedError")

    try:
        build_conventional_electron_phonon_hamiltonian(
            sp.identity(1, format="csr"),
            np.array([[1]]),
            np.array([[0.1]]),
            [1],
            nqs=True,
        )
    except NotImplementedError:
        pass
    else:
        raise AssertionError("nqs=True should raise NotImplementedError")
