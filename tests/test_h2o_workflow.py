import json
import os
import pickle
import subprocess
import sys
from math import comb
from pathlib import Path

import numpy as np
import pytest

from aurora_mkct import FCI_AS, generate_mol_data, get_spe


pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        os.environ.get("RUN_H2O_WORKFLOW") != "1",
        reason="set RUN_H2O_WORKFLOW=1 to run the H2O integration workflow",
    ),
]


def _run_module(repo_root, module, arguments):
    """Run a project entry point with the same interpreter as pytest."""
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(repo_root), environment.get("PYTHONPATH")])
    )
    subprocess.run(
        [sys.executable, "-u", "-m", module, *arguments],
        check=True,
        env=environment,
    )


def test_h2o_end_to_end_workflow(tmp_path, monkeypatch):
    """Exercise molecular generation, NQS training, moments, KPM, and FCI."""
    repo_root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)

    # Frozen-core STO-3G H2O retains four alpha and four beta electrons in six
    # spatial orbitals, giving a small but nontrivial 225-state Hilbert sector.
    active_electrons = 8
    active_orbitals = 6
    data_name = generate_mol_data(
        "H2O",
        path_root="./molecules",
        basis="sto-3g",
        active_electrons=active_electrons,
        active_orbitals=active_orbitals,
        run_ccsd=False,
        run_ccsd_t=False,
        run_fci=True,
        use_cache=False,
    )

    molecule_dir = tmp_path / "molecules" / data_name
    output_dir = tmp_path / "data" / data_name
    with (molecule_dir / f"{data_name}_active_space.json").open() as stream:
        metadata = json.load(stream)
    assert metadata["sector_dimension"] == comb(6, 4) ** 2 == 225
    assert np.isfinite(metadata["active_fci_energy"])

    common_arguments = [
        "-m", str(molecule_dir),
        "-o", str(output_dir),
        "-single_phase",
        "-n", "1",
        "-n_layer", "1",
        "-n_hid", "16",
        "-n_layer_phase", "1",
        "-n_hid_phase", "16",
        "-lr", "0.001",
        "-s", "111",
        "-n_train", "100",
        "-output_freq", "100",
        "-save_freq", "-1",
    ]
    _run_module(repo_root, "aurora_mkct.nqs.run", common_arguments)

    checkpoint = output_dir / "energy_optimizer_sto3g_8_6.pth"
    assert checkpoint.is_file()

    # A reduced moment count makes this an integration check rather than a
    # publication-resolution spectrum calculation.
    _run_module(
        repo_root,
        "aurora_mkct.nqs.run_moments",
        ["-c", "-NOM", "1000", *common_arguments],
    )

    with (molecule_dir / f"{data_name}_NN_ham_sp.pkl").open("rb") as stream:
        hamiltonian = pickle.load(stream)
    with (molecule_dir / f"{data_name}_NN_moments_XYZ.pkl").open("rb") as stream:
        moments = pickle.load(stream)
    ground_energy, hamiltonian_scale, moment_count = np.load(
        molecule_dir / f"{data_name}_NN_e_gs_HSC_NOM.npy"
    )

    assert hamiltonian.shape == (225, 225)
    assert moments.shape == (3, 1000)
    assert np.all(np.isfinite(moments))
    assert int(moment_count.real) == 1000

    kpm_energy, kpm_intensity = get_spe(
        data_name,
        hamiltonian,
        moments,
        ground_energy.real,
        hamiltonian_scale.real,
        int(moment_count.real),
        XLIM=50,
        SAVE=False,
    )
    fci_energy, fci_intensity = FCI_AS(
        data_name,
        k=225,
        XLIM=50,
        SAVE=False,
        path_root=str(tmp_path / "molecules"),
    )

    for energy, intensity in (
        (kpm_energy, kpm_intensity),
        (fci_energy, fci_intensity),
    ):
        assert energy.shape == intensity.shape == (1000,)
        assert np.all(np.isfinite(intensity))
        assert np.all(intensity >= 0)
        assert np.max(intensity) == pytest.approx(1.0)
