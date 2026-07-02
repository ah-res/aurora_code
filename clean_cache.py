#!/usr/bin/env python3
"""Preview or remove generated KPNQS cache files."""

import argparse
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def python_cache_paths():
    """Yield interpreter, notebook, test, and build cache paths."""
    directory_names = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints", "build"}
    for path in ROOT.rglob("*"):
        if path.is_dir() and path.name in directory_names:
            yield path
        elif path.is_file() and path.suffix in {".pyc", ".pyo"}:
            yield path


def calculation_cache_paths():
    """Yield basis/active-space molecular and NQS result directories."""
    molecule_root = ROOT / "molecules"
    if molecule_root.is_dir():
        for metadata in molecule_root.glob("*/*_active_space.json"):
            yield metadata.parent

    data_root = ROOT / "data"
    if data_root.is_dir():
        for directory in data_root.iterdir():
            # Basis-qualified runs contain at least molecule, basis, electrons,
            # and orbitals, for example H2O_sto3g_8_6.
            if directory.is_dir() and len(directory.name.rsplit("_", 3)) == 4:
                yield directory


def collapse_paths(paths):
    """Remove duplicates and children of directories already selected."""
    selected = []
    for path in sorted(set(paths), key=lambda item: (len(item.parts), str(item))):
        if not any(parent == path or parent in path.parents for parent in selected):
            selected.append(path)
    return selected


def remove_path(path):
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--include-calculations",
        action="store_true",
        help="also remove cached molecular calculations and NQS results",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="perform deletion; without this flag only print a preview",
    )
    args = parser.parse_args()

    paths = list(python_cache_paths())
    if args.include_calculations:
        paths.extend(calculation_cache_paths())
    paths = collapse_paths(paths)

    action = "Removing" if args.yes else "Would remove"
    for path in paths:
        print(f"{action}: {path.relative_to(ROOT)}")
        if args.yes:
            remove_path(path)

    if not paths:
        print("No matching caches found.")
    elif not args.yes:
        print("Dry run only; add --yes to delete the listed paths.")


if __name__ == "__main__":
    main()
