import re


def basis_tag(basis):
    """Return the filesystem tag used to distinguish basis-set artifacts."""
    tag = re.sub(r"[^A-Za-z0-9]+", "", str(basis)).lower()
    if not tag:
        raise ValueError("The basis set name must contain a letter or digit.")
    return tag


def active_space_tag(active_electrons, active_orbitals):
    """Return the filename tag for an explicit or full active space."""
    electrons = "all" if active_electrons is None else str(int(active_electrons))
    orbitals = "all" if active_orbitals is None else str(int(active_orbitals))
    return f"{electrons}_{orbitals}"


def molecule_basis_name(molecule_name, basis, active_electrons=None,
                        active_orbitals=None, backend="pyscf"):
    """Build the molecule, basis, active-space, and optional backend stem."""
    backend = str(backend).lower()
    if backend not in {"psi4", "pyscf"}:
        raise ValueError("backend must be either 'psi4' or 'pyscf'.")
    name = (
        f"{molecule_name}_{basis_tag(basis)}_"
        f"{active_space_tag(active_electrons, active_orbitals)}"
    )
    # Preserve all historical Psi4 paths; qualify alternative backends so both
    # datasets can coexist and cannot be silently interchanged by the cache.
    return name if backend == "psi4" else f"{name}_{backend}"
