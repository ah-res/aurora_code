import re


def basis_tag(basis):
    """Return the filesystem tag used to distinguish basis-set artifacts."""
    tag = re.sub(r"[^A-Za-z0-9]+", "", str(basis)).lower()
    if not tag:
        raise ValueError("The basis set name must contain a letter or digit.")
    return tag


def structure_tag(label):
    """Return a filesystem tag for an optional structure descriptor."""
    tag = re.sub(r"[^A-Za-z0-9]+", "", str(label)).lower()
    if not tag:
        raise ValueError("The structure label must contain a letter or digit.")
    return tag


def active_space_tag(active_electrons, active_orbitals):
    """Return the filename tag for an explicit or full active space."""
    electrons = "all" if active_electrons is None else str(int(active_electrons))
    orbitals = "all" if active_orbitals is None else str(int(active_orbitals))
    return f"{electrons}_{orbitals}"


def molecule_basis_name(molecule_name, basis, active_electrons=None,
                        active_orbitals=None, backend="pyscf",
                        dft_functional=None, reoptimise_geometry=False,
                        generate_vibrational_data=False,
                        dft_backend="psi4",
                        periodic_boundary=False,
                        pbc_label=None):
    """Build the molecule, basis, active-space, and backend-qualified stem."""
    backend = str(backend).lower()
    if backend not in {"psi4", "pyscf"}:
        raise ValueError("backend must be either 'psi4' or 'pyscf'.")
    if periodic_boundary and backend != "pyscf":
        raise ValueError("periodic_boundary currently requires backend='pyscf'.")
    stem = (
        f"{molecule_name}_{basis_tag(basis)}_"
        f"{active_space_tag(active_electrons, active_orbitals)}_{backend}"
    )
    if periodic_boundary:
        stem += "_pbc"
        if pbc_label is not None:
            stem += f"_{structure_tag(pbc_label)}"
    if dft_functional is not None:
        dft_backend = str(dft_backend).lower()
        if dft_backend not in {"psi4", "pyscf"}:
            raise ValueError("dft_backend must be either 'psi4' or 'pyscf'.")
        operation = "optvib" if reoptimise_geometry and generate_vibrational_data else (
            "opt" if reoptimise_geometry else "vib"
        )
        stem += f"_{operation}{dft_backend}{basis_tag(dft_functional)}"
    return stem


def nqs_artifact_name(data_name, suffix, variant=None):
    """Return the standard NQS-qualified artifact basename."""
    if variant is not None:
        variant = re.sub(r"[^A-Za-z0-9]+", "_", str(variant)).strip("_").lower()
        if not variant:
            raise ValueError("The NQS variant must contain a letter or digit.")
        return f"{data_name}_NQS_{variant}_{suffix}"
    return f"{data_name}_NQS_{suffix}"


def elph_nqs_artifact_name(data_name, suffix, variant=None):
    """Return the ELPH-tagged NQS artifact basename."""
    if variant is None:
        return f"{data_name}_elph_NQS_{suffix}"
    variant = re.sub(r"[^A-Za-z0-9]+", "_", str(variant)).strip("_").lower()
    if not variant:
        raise ValueError("The ELPH-NQS variant must contain a letter or digit.")
    return f"{data_name}_elph_NQS_{variant}_{suffix}"


def nqs_tagged_stem(stem):
    """Return a filename stem tagged as produced by an NQS workflow."""
    stem = str(stem)
    return stem if stem.endswith("_NQS") else f"{stem}_NQS"
