import pytest
import json
import numpy as np

from aurora_mkct import (
    FCI_AS,
    MKCT_AS,
    count_basis_spatial_orbitals,
    generate_mol_data,
    molecule_basis_name,
    resolve_active_space_convention,
    spatial_orbitals_for_shell,
)
import aurora_mkct.chem.utils_geometry as utils_geometry
from aurora_mkct.chem._run_pyscf import _active_space_frozen_orbitals


@pytest.mark.parametrize(
    ("shell", "count"),
    [
        ("S", 1),
        ("P", 3),
        ("D", 5),
        ("F", 7),
        ("G", 9),
        ("H", 11),
        ("I", 13),
        ("SP", 4),
        ("SPD", 9),
    ],
)
def test_spatial_orbitals_for_defined_shells(shell, count):
    assert spatial_orbitals_for_shell(shell) == count


def test_count_basis_spatial_orbitals_for_supported_package_bases():
    assert count_basis_spatial_orbitals(["O", "H", "H"], "sto-3g") == 7
    assert count_basis_spatial_orbitals(["O", "H", "H"], "6-31g") == 13
    assert count_basis_spatial_orbitals(["N", "H", "H", "H"], "sto-3g") == 8
    assert count_basis_spatial_orbitals(["N", "H", "H", "H"], "6-31g") == 15


def test_count_basis_spatial_orbitals_falls_back_for_sulfur():
    from pyscf import gto

    symbols = ["S", "H", "H"]
    geometry = [
        (symbol, [index * 2.0, 0.0, 0.0])
        for index, symbol in enumerate(symbols)
    ]
    expected = gto.M(atom=geometry, basis="sto-3g", verbose=0).nao_nr()
    assert count_basis_spatial_orbitals(symbols, "sto-3g") == expected


def test_get_geometry_uses_optimized_xyz_datasource(monkeypatch, tmp_path):
    opt_dir = tmp_path / "gpu4pyscf_opt_freq" / "C10H8_init"
    opt_dir.mkdir(parents=True)
    (opt_dir / "optimized.xyz").write_text(
        "\n".join(
            [
                "3",
                "HF/sto-3g E=-1.0 Eh",
                "C 0.0 0.1 0.2",
                "H 1.0 1.1 1.2",
                "H 2.0 2.1 2.2",
                "",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        utils_geometry,
        "OPTIMIZED_XYZ_GEOMETRY_ROOT",
        str(tmp_path / "gpu4pyscf_opt_freq"),
    )

    geometry = utils_geometry.get_geometry("C10H8", verbose=False)

    assert geometry == [
        ("C", [0.0, 0.1, 0.2]),
        ("H", [1.0, 1.1, 1.2]),
        ("H", [2.0, 2.1, 2.2]),
    ]


def test_generate_mol_data_resolves_optimized_xyz_active_space(
    monkeypatch, tmp_path
):
    opt_dir = tmp_path / "gpu4pyscf_opt_freq" / "C10H8_init"
    opt_dir.mkdir(parents=True)
    (opt_dir / "optimized.xyz").write_text(
        "\n".join(
            [
                "3",
                "HF/sto-3g E=-1.0 Eh",
                "C 0.0 0.0 0.0",
                "H 0.0 0.0 1.0",
                "H 0.0 1.0 0.0",
                "",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        utils_geometry,
        "OPTIMIZED_XYZ_GEOMETRY_ROOT",
        str(tmp_path / "gpu4pyscf_opt_freq"),
    )
    monkeypatch.setattr(
        utils_geometry,
        "_compatible_molecule_cache",
        lambda *args, **kwargs: True,
    )

    data_name = generate_mol_data(
        "C10H8",
        path_root=str(tmp_path / "molecules"),
        basis="sto-3g",
        active_electrons=6,
        backend="pyscf",
        use_cache=True,
    )

    assert data_name == "C10H8_sto3g_6_6_pyscf"


def test_sto3g_equivalent_resolution_for_h2o_and_nh3():
    h2o = resolve_active_space_convention(
        "H2O", "sto-3g", active_electrons=8
    )
    assert h2o["active_orbitals"] == 6
    assert h2o["total_orbitals"] == 7
    assert h2o["reference_total_orbitals"] == 7
    assert h2o["core_orbitals"] == 1
    assert h2o["virtual_truncated"] is False

    nh3_631g = resolve_active_space_convention(
        "NH3", "6-31g", active_electrons=8
    )
    assert nh3_631g["active_orbitals"] == 14
    assert nh3_631g["total_orbitals"] == 15
    assert nh3_631g["reference_total_orbitals"] == 8
    assert nh3_631g["core_orbitals"] == 1
    assert nh3_631g["virtual_truncated"] is False

    nh3_631g_from_7o_label = resolve_active_space_convention(
        "NH3", "6-31g", active_electrons=8, reference_active_orbitals=7
    )
    assert nh3_631g_from_7o_label["active_orbitals"] == 14
    assert nh3_631g_from_7o_label["reference_active_orbitals"] == 7


@pytest.mark.parametrize("basis", ["sto-3g", "6-31g", "6-311g", "cc-pvdz"])
def test_nh3_sto3g_equivalent_resolution_for_package_bases(basis):
    resolved = resolve_active_space_convention(
        "NH3", basis, active_electrons=8
    )
    assert resolved["active_electrons"] == 8
    assert resolved["active_orbitals"] == resolved["total_orbitals"] - 1
    assert resolved["total_orbitals"] >= 8


def test_sto3g_equivalent_resolution_uses_basis_parser_for_h2s_ccpvdz():
    resolved = resolve_active_space_convention(
        "H2S", "cc-pvdz", active_electrons=8
    )
    assert resolved["active_electrons"] == 8
    assert resolved["reference_total_orbitals"] == 11
    assert resolved["active_orbitals"] == resolved["total_orbitals"] - 5
    assert resolved["total_orbitals"] > resolved["reference_total_orbitals"]
    assert resolved["virtual_truncated"] is False


def test_generate_mol_data_resolves_default_active_orbital_convention(
    monkeypatch, tmp_path
):
    captured = {}

    def fake_cache(
        path, data_name, basis, backend, requested_calculations, dft_request=None,
        pbc_request=None,
    ):
        captured["path"] = path
        captured["data_name"] = data_name
        captured["basis"] = basis
        captured["backend"] = backend
        captured["requested_calculations"] = requested_calculations
        return True

    monkeypatch.setattr(
        utils_geometry,
        "_compatible_molecule_cache",
        fake_cache,
    )

    data_name = generate_mol_data(
        "NH3",
        path_root=str(tmp_path),
        basis="6-31g",
        active_electrons=8,
        backend="pyscf",
        use_cache=True,
    )

    assert data_name == "NH3_631g_8_14_pyscf"
    assert captured["data_name"] == "NH3_631g_8_14_pyscf"
    assert captured["basis"] == "6-31g"
    assert captured["backend"] == "pyscf"

    explicit_reference_name = generate_mol_data(
        "NH3",
        path_root=str(tmp_path),
        basis="6-31g",
        active_electrons=8,
        active_orbitals=7,
        backend="pyscf",
        use_cache=True,
    )
    assert explicit_reference_name == "NH3_631g_8_14_pyscf"

    full_basis_name = generate_mol_data(
        "NH3",
        path_root=str(tmp_path),
        basis="6-31g",
        active_electrons=8,
        active_orbitals=None,
        backend="pyscf",
        use_cache=True,
    )
    assert full_basis_name == "NH3_631g_8_all_pyscf"


def test_molecule_basis_name_marks_periodic_cells():
    data_name = molecule_basis_name(
        "H2",
        "sto-3g",
        active_electrons=2,
        active_orbitals=2,
        backend="pyscf",
        periodic_boundary=True,
        pbc_label="test cell",
    )
    assert data_name == "H2_sto3g_2_2_pyscf_pbc_testcell"


def test_generate_pbc_data_feeds_fci_and_mkct(tmp_path):
    lattice = np.eye(3) * 8.0
    geometry = [
        ("Li", [0.0, 0.0, 0.0]),
        ("H", [0.0, 0.0, 1.6]),
    ]
    data_name = generate_mol_data(
        "H2_1",
        path_root=str(tmp_path),
        basis="sto-3g",
        active_electrons=2,
        active_orbitals=2,
        backend="pyscf",
        run_ccsd=False,
        run_ccsd_t=False,
        run_fci=True,
        use_cache=False,
        periodic_boundary=True,
        pbc_lattice=lattice,
        pbc_geometry=geometry,
        pbc_label="testcell",
    )
    assert data_name == "testcell_sto3g_2_2_pyscf_pbc"
    dataset_path = tmp_path / data_name
    with open(dataset_path / f"{data_name}_active_space.json") as metadata_file:
        metadata = json.load(metadata_file)
    assert metadata["periodic_boundary"] is True
    assert metadata["structure_name"] == "testcell"
    assert metadata["molecular_geometry_name"] == "H2_1"
    assert metadata["pbc_gamma_point"] is True
    assert np.allclose(metadata["pbc_lattice"], lattice)

    fci_energy, fci_intensity = FCI_AS(
        data_name,
        path_root=str(tmp_path),
        SAVE=False,
        k=4,
        XLIM=10,
    )
    mkct_energy, mkct_intensity, mkct_info = MKCT_AS(
        data_name,
        path_root=str(tmp_path),
        SAVE=False,
        N_cutoff=1,
        XLIM=10,
        return_info=True,
    )
    assert np.isfinite(fci_energy).all()
    assert np.isfinite(fci_intensity).all()
    assert np.isfinite(mkct_energy).all()
    assert np.isfinite(mkct_intensity).all()
    assert mkct_info["N_cutoff"] == 1


def test_nh3_631g_cc_frozen_orbitals_match_converted_window():
    frozen = _active_space_frozen_orbitals(
        total_electrons=10,
        total_orbitals=15,
        active_electrons=8,
        active_orbitals=14,
    )
    assert frozen == [0]
