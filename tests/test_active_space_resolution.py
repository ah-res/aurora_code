import pytest

from snqs_kpm import (
    count_basis_spatial_orbitals,
    generate_mol_data,
    resolve_active_space_convention,
    spatial_orbitals_for_shell,
)
import snqs_kpm.chem.utils_geometry as utils_geometry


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
    assert nh3_631g["active_orbitals"] == 7
    assert nh3_631g["total_orbitals"] == 15
    assert nh3_631g["reference_total_orbitals"] == 8
    assert nh3_631g["core_orbitals"] == 1
    assert nh3_631g["virtual_truncated"] is True


def test_generate_mol_data_resolves_active_orbital_convention(monkeypatch, tmp_path):
    captured = {}

    def fake_cache(path, data_name, basis, backend, requested_calculations):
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
        active_orbitals="sto3g_equivalent",
        backend="pyscf",
        use_cache=True,
    )

    assert data_name == "NH3_631g_8_7_pyscf"
    assert captured["data_name"] == "NH3_631g_8_7_pyscf"
    assert captured["basis"] == "6-31g"
    assert captured["backend"] == "pyscf"
