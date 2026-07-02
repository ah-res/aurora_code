import re


def basis_tag(basis):
    """Return the filesystem tag used to distinguish basis-set artifacts."""
    tag = re.sub(r"[^A-Za-z0-9]+", "", str(basis)).lower()
    if not tag:
        raise ValueError("The basis set name must contain a letter or digit.")
    return tag


def molecule_basis_name(molecule_name, basis):
    """Build the common molecule/basis stem used by every persisted artifact."""
    return f"{molecule_name}_{basis_tag(basis)}"
