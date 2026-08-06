import json
import pickle
from types import SimpleNamespace
import warnings

import numpy as np
import scipy.sparse as sp

from aurora_mkct.mkct import (
    CFMKCT,
    MKCT_AS,
    MKCT_NQS_ELPH_AS,
    export_mkct_elph_nqs_artifacts,
    load_mkct_elph_data,
)
from aurora_mkct.elph import (
    ElphQubitHilbert,
    ElphQubitWavefunction,
    build_elph_vmc_qubit_hamiltonian,
    build_conventional_electron_phonon_hamiltonian,
    build_encoded_conventional_electron_phonon_hamiltonian,
    build_half_encoded_conventional_electron_phonon_hamiltonian,
    clear_encoder_cuda_cache,
    export_elph_nqs_artifacts,
    identity_phonon_encoders,
    load_active_space_states,
    optimize_molecular_phonon_encoders,
    save_molecular_phonon_encoder_result,
    svd_molecular_phonon_encoders,
)
from aurora_mkct.elph.elph_nqs import _encoder_stationarity_residual_matrix
from aurora_mkct.elph.elph_vmc import (
    _dimension_based_elph_vmc_sampling,
    _resolve_elph_vmc_sampling_after_warm_start,
)
from aurora_mkct.filenames import elph_nqs_artifact_name, nqs_artifact_name
from aurora_mkct.nqs.optimizer.hamiltonian import PauliHamiltonian
from aurora_mkct.ops import QubitOperator
from py_scripts.main_total import (
    resolve_elph_vmc_hyperparameters,
    torch_nqs_subprocess_env,
)
from aurora_mkct import _xla_preallocate_default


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


def test_mixed_gpu_workflow_disables_xla_preallocation_without_disabling_jax_cuda(monkeypatch):
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    monkeypatch.delenv("XLA_PYTHON_CLIENT_PREALLOCATE", raising=False)
    monkeypatch.delenv("XLA_PYTHON_CLIENT_MEM_FRACTION", raising=False)
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)

    env = torch_nqs_subprocess_env()

    assert _xla_preallocate_default() == "false"
    assert env["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    assert env["XLA_PYTHON_CLIENT_MEM_FRACTION"] == "0.90"
    assert env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert "JAX_PLATFORMS" not in env


class _DummyWarmStartWavefunction:
    def __init__(self, n_unique):
        self.n_unique = int(n_unique)

    def sample(self, n_samps):
        del n_samps
        states = np.arange(self.n_unique)
        counts = np.ones(self.n_unique)
        probs = np.ones(self.n_unique) / max(1, self.n_unique)
        log_psi = np.zeros((self.n_unique, 2))
        return states, counts, probs, log_psi


def test_main_total_passes_elph_vmc_sampling_auto_to_warm_start_resolver():
    args = SimpleNamespace(
        elph_vmc_n_samples=None,
        elph_vmc_n_samples_max=None,
        elph_vmc_n_unq_samples_min=None,
        elph_vmc_n_unq_samples_max=None,
        elph_vmc_output_freq=50,
        elph_vmc_max_export_dim=200000,
    )

    resolved = resolve_elph_vmc_hyperparameters(
        args,
        coupled_dimension=25600,
        resolver=lambda dimension, **kwargs: {
            "n_samps": 50 * dimension,
            "n_samps_max": 500 * dimension,
        },
    )

    assert resolved["n_samples"] is None
    assert resolved["n_samples_max"] is None
    assert resolved["n_unq_samples_min"] is None
    assert resolved["n_unq_samples_max"] is None


def test_elph_vmc_sampling_resolves_from_h2_warm_start_unique_count():
    resolved = _resolve_elph_vmc_sampling_after_warm_start(
        _DummyWarmStartWavefunction(66),
        coupled_dimension=2304,
        use_warm_start_probe=True,
    )

    assert resolved["n_samples"] == 2400
    assert resolved["n_samples_max"] == 24000
    assert resolved["n_unq_samples_min"] == 49
    assert resolved["n_unq_samples_max"] == 132
    assert resolved["probe_n_samples"] == 2400
    assert resolved["probe_unique"] == 66
    assert resolved["physical_unique_limit"] == 2304
    assert resolved["dimension_unique_floor"] == 48
    assert not resolved["debug_sample_cap"]


def test_elph_vmc_sampling_resolves_from_h2_3_warm_start_unique_count():
    resolved = _resolve_elph_vmc_sampling_after_warm_start(
        _DummyWarmStartWavefunction(208),
        coupled_dimension=25600,
        use_warm_start_probe=True,
    )

    assert resolved["n_samples"] == 8000
    assert resolved["n_samples_max"] == 80000
    assert resolved["n_unq_samples_min"] == 160
    assert resolved["n_unq_samples_max"] == 416
    assert resolved["probe_n_samples"] == 8000
    assert resolved["probe_unique"] == 208


def test_elph_vmc_sampling_does_not_accept_collapsed_h2_3_warm_start_support():
    resolved = _resolve_elph_vmc_sampling_after_warm_start(
        _DummyWarmStartWavefunction(3),
        coupled_dimension=25600,
        use_warm_start_probe=True,
    )

    assert resolved["n_samples"] == 8000
    assert resolved["n_samples_max"] == 80000
    assert resolved["n_unq_samples_min"] == 160
    assert resolved["n_unq_samples_max"] == 320
    assert resolved["probe_unique"] == 3
    assert resolved["dimension_unique_floor"] == 160


def test_elph_vmc_sampling_defaults_are_capped_by_unique_target_budget():
    resolved = _resolve_elph_vmc_sampling_after_warm_start(
        _DummyWarmStartWavefunction(100),
        coupled_dimension=100000000,
        use_warm_start_probe=False,
    )

    assert resolved["n_samples"] == 20000
    assert resolved["n_samples_max"] == 200000
    assert resolved["n_unq_samples_min"] == 5000
    assert resolved["n_unq_samples_max"] == 5000


def test_elph_vmc_unique_sample_window_is_capped_by_physical_limit():
    fallback = _dimension_based_elph_vmc_sampling(4)

    assert fallback["n_unq_samples_min"] == 4
    assert fallback["n_unq_samples_max"] == 4
    assert fallback["physical_unique_limit"] == 4

    resolved = _resolve_elph_vmc_sampling_after_warm_start(
        _DummyWarmStartWavefunction(10),
        coupled_dimension=4,
        n_unq_samples_min=123,
        n_unq_samples_max=456,
        use_warm_start_probe=True,
    )

    assert resolved["n_unq_samples_min"] == 4
    assert resolved["n_unq_samples_max"] == 4


def test_elph_vmc_small_physical_space_caps_total_sample_max():
    resolved = _resolve_elph_vmc_sampling_after_warm_start(
        _DummyWarmStartWavefunction(16),
        coupled_dimension=64,
        use_warm_start_probe=True,
    )

    assert resolved["n_samples"] == 400
    assert resolved["n_samples_max"] == 1280
    assert resolved["n_unq_samples_min"] == 12
    assert resolved["n_unq_samples_max"] == 32


def test_elph_vmc_user_sample_max_below_auto_initial_samples_marks_debug_cap():
    resolved = _resolve_elph_vmc_sampling_after_warm_start(
        _DummyWarmStartWavefunction(208),
        coupled_dimension=25600,
        n_samples_max=5000,
        use_warm_start_probe=True,
    )

    assert resolved["n_samples"] == 5000
    assert resolved["n_samples_max"] == 5000
    assert resolved["n_unq_samples_min"] == 160
    assert resolved["n_unq_samples_max"] == 416
    assert resolved["debug_sample_cap"]


def test_elph_vmc_sampling_preserves_possible_overrides():
    args = SimpleNamespace(
        elph_vmc_n_samples=1234,
        elph_vmc_n_samples_max=5678,
        elph_vmc_n_unq_samples_min=123,
        elph_vmc_n_unq_samples_max=456,
        elph_vmc_output_freq=50,
        elph_vmc_max_export_dim=200000,
    )

    resolved = resolve_elph_vmc_hyperparameters(
        args,
        coupled_dimension=25600,
        resolver=lambda dimension, **kwargs: {
            "n_samps": 50 * dimension,
            "n_samps_max": 500 * dimension,
        },
    )

    assert resolved["n_samples"] == 1234
    assert resolved["n_samples_max"] == 5678
    assert resolved["n_unq_samples_min"] == 123
    assert resolved["n_unq_samples_max"] == 456


def _write_elph_vmc_qubit_artifacts(tmp_path, data_name):
    dataset_dir = tmp_path / data_name
    with (dataset_dir / f"{data_name}_qubit_hamiltonian.pkl").open("wb") as handle:
        pickle.dump(QubitOperator((), 0.0), handle)
    with (dataset_dir / f"{data_name}_qubit_dipole_series.pkl").open("wb") as handle:
        pickle.dump([QubitOperator((), 1.0)], handle)


def _qubit_operator_matrix(operator, n_qubits):
    paulis = {
        "I": np.eye(2, dtype=np.complex128),
        "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
    }
    matrix = np.zeros((2**n_qubits, 2**n_qubits), dtype=np.complex128)
    for term, coefficient in operator.terms.items():
        labels = ["I"] * n_qubits
        for index, pauli in term:
            labels[index] = pauli
        term_matrix = np.array([[1.0]], dtype=np.complex128)
        for label in labels:
            term_matrix = np.kron(term_matrix, paulis[label])
        matrix += coefficient * term_matrix
    return matrix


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


def test_encoded_molecular_elph_hamiltonian_matches_identity_projection(tmp_path):
    data_name = "toy"
    _write_mkct_dataset(tmp_path, data_name)
    states = load_active_space_states(data_name, path_root=tmp_path)
    electronic_hamiltonian = sp.diags([0.0, 1.0, 2.0, 3.0], format="csr")
    couplings = np.array([[0.1], [0.2], [0.3], [0.4]])

    direct = build_conventional_electron_phonon_hamiltonian(
        electronic_hamiltonian,
        states,
        couplings,
        phonon_cutoffs=[1],
        phonon_frequencies=[0.25],
    )
    encoded = build_encoded_conventional_electron_phonon_hamiltonian(
        electronic_hamiltonian,
        states,
        couplings,
        phonon_frequencies=[0.25],
        encoders=identity_phonon_encoders(n_modes=1, full_levels=2, encoded_levels=2),
    )

    np.testing.assert_allclose(encoded.toarray(), direct.toarray(), atol=1e-12)


def test_half_encoded_molecular_hamiltonian_matches_full_when_identity(tmp_path):
    data_name = "toy"
    _write_mkct_dataset(tmp_path, data_name)
    states = load_active_space_states(data_name, path_root=tmp_path)
    electronic_hamiltonian = sp.diags([0.0, 1.0, 2.0, 3.0], format="csr")
    couplings = np.array([[0.1], [0.2], [0.3], [0.4]])

    direct = build_conventional_electron_phonon_hamiltonian(
        electronic_hamiltonian,
        states,
        couplings,
        phonon_cutoffs=[1],
        phonon_frequencies=[0.25],
    )
    half = build_half_encoded_conventional_electron_phonon_hamiltonian(
        electronic_hamiltonian,
        states,
        couplings,
        phonon_frequencies=[0.25],
        encoders=identity_phonon_encoders(n_modes=1, full_levels=2, encoded_levels=2),
        target_mode=0,
    )

    np.testing.assert_allclose(half.toarray(), direct.toarray(), atol=1e-12)


def test_molecular_encoder_optimizer_returns_orthonormal_encoders(tmp_path):
    data_name = "toy"
    _write_mkct_dataset(tmp_path, data_name)
    states = load_active_space_states(data_name, path_root=tmp_path)
    electronic_hamiltonian = sp.diags([0.0, 1.0, 2.0, 3.0], format="csr")

    result = optimize_molecular_phonon_encoders(
        electronic_hamiltonian,
        states,
        couplings=np.array([[0.1], [0.2], [0.3], [0.4]]),
        phonon_frequencies=[0.25],
        full_phonon_levels=2,
        encoded_phonon_levels=1,
        macroiterations=1,
        dfsane_maxfev=5,
        seed=11,
        verbose=False,
        backend="scipy",
    )

    assert len(result["encoders"]) == 1
    encoder = result["encoders"][0]
    assert encoder.shape == (2, 1)
    np.testing.assert_allclose(encoder.T @ encoder, np.eye(1), atol=1e-12)
    assert result["history"][0]["macroiteration"] == 0
    assert np.isfinite(result["energy"])
    assert result["n_macroiterations"] == 1
    assert result["max_macroiterations"] == 1
    assert "final_energy_change" in result
    assert "final_c_change" in result
    assert "final_residual" in result
    assert result["backend"] == "scipy"


def test_molecular_svd_encoder_returns_orthonormal_encoders(tmp_path):
    data_name = "toy"
    _write_mkct_dataset(tmp_path, data_name)
    states = load_active_space_states(data_name, path_root=tmp_path)
    electronic_hamiltonian = sp.diags([0.0, 1.0, 2.0, 3.0], format="csr")

    result = svd_molecular_phonon_encoders(
        electronic_hamiltonian,
        states,
        couplings=np.array([[0.1], [0.2], [0.3], [0.4]]),
        phonon_frequencies=[0.25],
        full_phonon_levels=3,
        encoded_phonon_levels=2,
        macroiterations=1,
        verbose=False,
        backend="scipy",
    )

    assert len(result["encoders"]) == 1
    encoder = result["encoders"][0]
    assert encoder.shape == (3, 2)
    np.testing.assert_allclose(encoder.T @ encoder, np.eye(2), atol=1e-12)
    assert result["encoder_strategy"] == "svd"
    assert result["history"][0]["encoder_strategy"] == "svd"
    assert 0.0 <= result["history"][0]["svd_discarded_weight_max"] <= 1.0
    assert np.isfinite(result["energy"])


def test_full_rank_svd_encoder_preserves_molecular_hamiltonian_spectrum(tmp_path):
    data_name = "toy"
    _write_mkct_dataset(tmp_path, data_name)
    states = load_active_space_states(data_name, path_root=tmp_path)
    electronic_hamiltonian = sp.diags([0.0, 1.0, 2.0, 3.0], format="csr")
    couplings = np.array([[0.1], [0.2], [0.3], [0.4]])

    direct = build_conventional_electron_phonon_hamiltonian(
        electronic_hamiltonian,
        states,
        couplings,
        phonon_cutoffs=[1],
        phonon_frequencies=[0.25],
    )
    result = svd_molecular_phonon_encoders(
        electronic_hamiltonian,
        states,
        couplings=couplings,
        phonon_frequencies=[0.25],
        full_phonon_levels=2,
        encoded_phonon_levels=2,
        macroiterations=1,
        verbose=False,
        backend="scipy",
    )
    encoded = build_encoded_conventional_electron_phonon_hamiltonian(
        electronic_hamiltonian,
        states,
        couplings,
        phonon_frequencies=[0.25],
        encoders=result["encoders"],
    )

    np.testing.assert_allclose(
        np.linalg.eigvalsh(encoded.toarray()),
        np.linalg.eigvalsh(direct.toarray()),
        atol=1e-12,
    )


def test_molecular_encoder_saver_writes_history_and_plot(tmp_path):
    result = {
        "encoders": (np.array([[1.0], [0.0]]),),
        "history": [
            {
                "macroiteration": 0,
                "energy": -1.0,
                "energy_change": np.inf,
                "c_change": 1.0e-2,
                "orthonormality_error": 0.0,
                "encoder_residual_before": 1.0e-1,
                "encoder_residual_after": 1.0e-2,
            },
            {
                "macroiteration": 1,
                "energy": -1.1,
                "energy_change": 1.0e-1,
                "c_change": 1.0e-4,
                "orthonormality_error": 0.0,
                "encoder_residual_before": 1.0e-2,
                "encoder_residual_after": 1.0e-4,
            },
        ],
        "converged": True,
        "n_macroiterations": 2,
        "max_macroiterations": 50,
        "final_energy_change": 1.0e-1,
        "final_c_change": 1.0e-4,
        "final_residual": 1.0e-4,
        "backend": "cupy",
        "encoder_strategy": "svd",
        "final_svd_retained_weight_min": 0.99,
        "final_svd_discarded_weight_max": 0.01,
    }

    encoder_path, history_path, plot_path = save_molecular_phonon_encoder_result(
        tmp_path / "encoders.npz", result
    )

    assert encoder_path.is_file()
    assert history_path.is_file()
    assert plot_path.is_file()
    assert plot_path.stat().st_size > 0
    with np.load(encoder_path) as archive:
        assert bool(archive["converged"])
        assert int(archive["n_macroiterations"]) == 2
        assert str(archive["backend"]) == "cupy"
        assert str(archive["encoder_strategy"]) == "svd"
        assert float(archive["final_svd_discarded_weight_max"]) == 0.01


def test_clear_encoder_cuda_cache_releases_cupy_and_torch_pools(capsys):
    calls = []

    class FakePool:
        def __init__(self, name):
            self.name = name

        def free_all_blocks(self):
            calls.append(f"{self.name}.free_all_blocks")

    class FakeStream:
        class null:
            @staticmethod
            def synchronize():
                calls.append("cupy.synchronize")

    class FakeCupy:
        class cuda:
            Stream = FakeStream

        @staticmethod
        def get_default_memory_pool():
            return FakePool("default")

        @staticmethod
        def get_default_pinned_memory_pool():
            return FakePool("pinned")

    class FakeTorchCuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def synchronize():
            calls.append("torch.synchronize")

        @staticmethod
        def empty_cache():
            calls.append("torch.empty_cache")

    class FakeTorch:
        cuda = FakeTorchCuda

    cleared = clear_encoder_cuda_cache(
        verbose=True,
        cupy_module=FakeCupy,
        torch_module=FakeTorch,
    )

    assert cleared == ("CuPy", "Torch")
    assert calls == [
        "cupy.synchronize",
        "default.free_all_blocks",
        "pinned.free_all_blocks",
        "cupy.synchronize",
        "torch.synchronize",
        "torch.empty_cache",
    ]
    assert "Cleared CuPy/Torch CUDA memory pools" in capsys.readouterr().out


def test_clear_encoder_cuda_cache_warns_but_continues_on_cupy_failure():
    class BrokenCupy:
        class cuda:
            class Stream:
                class null:
                    @staticmethod
                    def synchronize():
                        raise RuntimeError("bad cuda context")

    class FakeTorchCuda:
        @staticmethod
        def is_available():
            return False

    class FakeTorch:
        cuda = FakeTorchCuda

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cleared = clear_encoder_cuda_cache(
            verbose=False,
            cupy_module=BrokenCupy,
            torch_module=FakeTorch,
        )

    assert cleared == ()
    assert any("Unable to clear CuPy CUDA memory pools" in str(w.message) for w in caught)


def test_encoder_residual_discards_small_imaginary_noise():
    encoded_state = np.array(
        [0.7 + 1.0e-5j, 0.2 - 2.0e-5j, 0.6 + 3.0e-5j, 0.3 - 1.0e-5j],
        dtype=np.complex128,
    )
    encoded_state /= np.linalg.norm(encoded_state)
    encoders = [
        np.array([[1.0], [0.0]]),
        np.eye(2),
    ]
    hamiltonian = sp.lil_matrix((8, 8), dtype=np.complex128)
    for electronic_index in range(2):
        for second_mode_index in range(2):
            col = np.ravel_multi_index(
                (electronic_index, 0, second_mode_index), (2, 2, 2)
            )
            row = np.ravel_multi_index(
                (electronic_index, 1, second_mode_index), (2, 2, 2)
            )
            hamiltonian[row, col] = 0.2 + 1.0e-5j
    hamiltonian = hamiltonian.tocsr()

    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        residual = _encoder_stationarity_residual_matrix(
            encoded_state,
            n_electron_states=2,
            encoders=encoders,
            mode_index=0,
            half_encoded_hamiltonian=hamiltonian,
        )

    assert residual.dtype == np.float64
    assert any("Discarding small imaginary" in str(record.message) for record in records)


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


def test_mkct_elph_nqs_export_accepts_encoded_phonon_basis(tmp_path):
    data_name = "toy"
    _write_mkct_dataset(tmp_path, data_name)
    couplings = np.zeros((4, 1))

    export_mkct_elph_nqs_artifacts(
        data_name,
        path_root=tmp_path,
        couplings=couplings,
        phonon_frequencies=[0.25],
        phonon_cutoffs=[1],
        phonon_encoders=identity_phonon_encoders(
            n_modes=1, full_levels=3, encoded_levels=2
        ),
        train_epochs=0,
    )
    cached_path = tmp_path / data_name / elph_nqs_artifact_name(
        data_name, "ham_sp.pkl", variant="enc_f3_r2"
    )
    with cached_path.open("rb") as handle:
        cached_hamiltonian = sp.csr_matrix(pickle.load(handle))

    assert cached_hamiltonian.shape == (8, 8)
    np.testing.assert_allclose(
        np.diag(cached_hamiltonian.toarray()),
        np.array([0.0, 0.25, 1.0, 1.25, 2.0, 2.25, 3.0, 3.25]),
        atol=1e-12,
    )


def test_mkct_elph_nqs_export_accepts_qubit_phonon_training(tmp_path):
    data_name = "toy"
    _write_mkct_dataset(tmp_path, data_name)
    couplings = np.zeros((4, 1))

    export_mkct_elph_nqs_artifacts(
        data_name,
        path_root=tmp_path,
        couplings=couplings,
        phonon_frequencies=[0.25],
        phonon_cutoffs=[1],
        train_epochs=1,
        nqs_hidden_size=(4,),
        use_qubit_phonon_nqs=True,
    )
    psi0 = np.load(
        tmp_path
        / data_name
        / elph_nqs_artifact_name(data_name, "psi0.npy", variant="qphonon")
    )

    assert psi0.shape == (8,)
    np.testing.assert_allclose(np.linalg.norm(psi0), 1.0, atol=1e-12)


def test_mkct_elph_nqs_export_can_warm_start_from_electronic_state(tmp_path):
    data_name = "toy"
    _write_mkct_dataset(tmp_path, data_name)
    couplings = np.zeros((4, 1))

    export_mkct_elph_nqs_artifacts(
        data_name,
        path_root=tmp_path,
        couplings=couplings,
        phonon_frequencies=[0.25],
        phonon_cutoffs=[1],
        train_epochs=1,
        lr=0.0,
        electronic_initial_state=np.array([0.0, 1.0, 0.0, 0.0]),
    )
    psi0 = np.load(
        tmp_path / data_name / elph_nqs_artifact_name(data_name, "psi0.npy")
    )

    expected = np.zeros(8, dtype=np.complex128)
    expected[2] = 1.0
    np.testing.assert_allclose(psi0, expected, atol=1e-6)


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
        train_epochs=0,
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
    assert info["elph_nqs_artifact_variant"] is None
    assert info["elph_nqs_exported"] is True
    assert info["elph_nqs_encoding_elapsed_s"] == 0.0
    assert info["elph_nqs_export_elapsed_s"] >= info["elph_nqs_training_elapsed_s"]
    assert info["elph_nqs_training_elapsed_s"] >= 0.0
    assert info["use_nqs"] is True
    assert info["electron_phonon_coupling"] is True


def test_mkct_nqs_elph_wrapper_uses_encoded_artifact_variant(tmp_path):
    data_name = "toy"
    _write_mkct_dataset(tmp_path, data_name)
    couplings = np.zeros((4, 1))
    encoders = identity_phonon_encoders(n_modes=1, full_levels=3, encoded_levels=2)

    energy, intensity, info = MKCT_NQS_ELPH_AS(
        data_name,
        N_cutoff=1,
        SAVE=False,
        path_root=tmp_path,
        electron_phonon_couplings=couplings,
        electron_phonon_frequencies=[0.0],
        phonon_cutoffs=[1],
        elph_phonon_encoders=encoders,
        export_if_missing=True,
        elph_nqs_train_epochs=0,
        return_info=True,
        n_points=20,
    )
    dataset_dir = tmp_path / data_name

    assert (
        dataset_dir
        / elph_nqs_artifact_name(data_name, "ham_sp.pkl", variant="enc_f3_r2")
    ).is_file()
    assert not (dataset_dir / elph_nqs_artifact_name(data_name, "ham_sp.pkl")).exists()
    assert energy.shape == intensity.shape == (20,)
    assert info["elph_nqs_artifact_variant"] == "enc_f3_r2"
    assert info["elph_nqs_encoding_elapsed_s"] >= 0.0


def test_mkct_nqs_elph_wrapper_exports_vmc_qubit_phonon_artifacts(tmp_path):
    data_name = "toy"
    _write_mkct_dataset(tmp_path, data_name)
    _write_elph_vmc_qubit_artifacts(tmp_path, data_name)
    couplings = np.zeros((4, 1))

    energy, intensity, info = MKCT_NQS_ELPH_AS(
        data_name,
        N_cutoff=1,
        SAVE=False,
        path_root=tmp_path,
        electron_phonon_couplings=couplings,
        electron_phonon_frequencies=[0.25],
        phonon_cutoffs=[1],
        export_if_missing=True,
        elph_nqs_train_epochs=1,
        elph_nqs_backend="vmc",
        elph_nqs_qubit_phonons=True,
        elph_vmc_n_samples=10,
        elph_vmc_n_unq_samples_min=1,
        elph_vmc_n_unq_samples_max=100,
        elph_vmc_output_freq=1,
        return_info=True,
        n_points=20,
    )
    dataset_dir = tmp_path / data_name

    assert (
        dataset_dir
        / elph_nqs_artifact_name(data_name, "ham_sp.pkl", variant="qphonon_vmc")
    ).is_file()
    history_path = dataset_dir / elph_nqs_artifact_name(
        data_name, "training_history.csv", variant="qphonon_vmc"
    )
    png_path = dataset_dir / elph_nqs_artifact_name(
        data_name, "training_curve.png", variant="qphonon_vmc"
    )
    pdf_path = dataset_dir / elph_nqs_artifact_name(
        data_name, "training_curve.pdf", variant="qphonon_vmc"
    )
    assert history_path.is_file()
    assert png_path.is_file()
    assert pdf_path.is_file()
    assert energy.shape == intensity.shape == (20,)
    assert np.isfinite(intensity).all()
    assert info["elph_nqs_backend"] == "vmc"
    assert info["elph_nqs_artifact_variant"] == "qphonon_vmc"
    assert info["elph_nqs_training_history"] == str(history_path)
    assert info["elph_nqs_training_curve_png"] == str(png_path)
    assert info["elph_nqs_training_curve_pdf"] == str(pdf_path)


def test_mkct_nqs_elph_vmc_warm_starts_from_electronic_state(tmp_path):
    data_name = "toy"
    _write_mkct_dataset(tmp_path, data_name)
    _write_elph_vmc_qubit_artifacts(tmp_path, data_name)
    couplings = np.zeros((4, 1))
    electronic_initial_state = np.array([1.0, 0.0, 0.0, 0.0])

    energy, intensity, info = MKCT_NQS_ELPH_AS(
        data_name,
        N_cutoff=1,
        SAVE=False,
        path_root=tmp_path,
        electron_phonon_couplings=couplings,
        electron_phonon_frequencies=[0.25],
        phonon_cutoffs=[1],
        export_if_missing=True,
        elph_nqs_train_epochs=0,
        elph_nqs_initial_state=electronic_initial_state,
        elph_nqs_init_epochs=1,
        elph_nqs_backend="vmc",
        elph_nqs_qubit_phonons=True,
        elph_vmc_n_samples=10,
        elph_vmc_n_unq_samples_min=1,
        elph_vmc_n_unq_samples_max=100,
        elph_vmc_output_freq=1,
        return_info=True,
        n_points=20,
    )

    assert energy.shape == intensity.shape == (20,)
    assert np.isfinite(intensity).all()
    assert info["elph_nqs_backend"] == "vmc"
    assert info["elph_nqs_artifact_variant"] == "qphonon_vmc"


def test_elph_qubit_hilbert_returns_full_indices_for_pauli_update():
    electronic_states = np.array(
        [
            [1, 1, 0, 0],
            [1, 0, 1, 0],
        ],
        dtype=np.int8,
    )
    hilbert = ElphQubitHilbert(electronic_states, n_phonon_qubits=1)

    states, full_idxs = hilbert.get_subspace(
        ret_states=True,
        ret_idxs=True,
        use_restricted_idxs=False,
    )
    restricted_idxs = hilbert.get_subspace(
        ret_states=False,
        ret_idxs=True,
        use_restricted_idxs=True,
    )

    np.testing.assert_array_equal(
        full_idxs.numpy(),
        hilbert.restricted2full_basis_idxs,
    )
    np.testing.assert_array_equal(restricted_idxs.numpy(), np.arange(hilbert.size))
    assert not np.array_equal(full_idxs.numpy(), np.arange(hilbert.size))

    qubit_hamiltonian, _ = build_elph_vmc_qubit_hamiltonian(
        QubitOperator((), 0.0),
        couplings=np.zeros((hilbert.n_electronic_qubits, 1)),
        phonon_frequencies=[0.25],
        phonon_cutoffs=[1],
        n_electronic_qubits=hilbert.n_electronic_qubits,
    )
    hamiltonian = PauliHamiltonian.get(
        hilbert,
        qubit_hamiltonian,
        [],
        restricted_idxs=full_idxs,
    )
    hamiltonian.update_H(full_idxs, check_unseen=True, assume_unique=True)

    dense = hamiltonian.get_restricted_H().toarray()
    assert dense.shape == (len(states), len(states))
    np.testing.assert_allclose(np.diag(dense), [0.0, 0.0, 0.25, 0.25])


def test_elph_vmc_normalized_psi_uses_shifted_log_amplitudes():
    electronic_states = np.array([[1, 0], [0, 1]], dtype=np.int8)
    hilbert = ElphQubitHilbert(electronic_states, n_phonon_qubits=1)
    wavefunction = ElphQubitWavefunction(hilbert, hidden_size=(4,), seed=19)
    states = hilbert.get_subspace(ret_states=True, ret_idxs=False)
    raw_log_psi = wavefunction.log_psi

    def shifted_log_psi(input_states, ret_complex=False):
        values = raw_log_psi(input_states, ret_complex=ret_complex)
        if ret_complex:
            return values - 1000.0
        values = values.clone()
        values[:, 0] -= 1000.0
        return values

    wavefunction.log_psi = shifted_log_psi

    psi0 = wavefunction.normalized_psi(states)

    assert np.isfinite(psi0).all()
    np.testing.assert_allclose(np.linalg.norm(psi0), 1.0, atol=1e-12)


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
        elph_nqs_train_epochs=0,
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
        elph_nqs_train_epochs=0,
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
        train_epochs=0,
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
