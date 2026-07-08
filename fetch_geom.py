import pprint
import pubchempy

MOLECULES = ["H2O", "NH3", "N2", "O2", "H2S", "Li2CO3", "C6H8"]

def geometry_from_pubchem(name, record_type="3d"):
    compounds = pubchempy.get_compounds(name, "name", record_type=record_type)
    if not compounds:
        raise RuntimeError(f"No {record_type} PubChem structure found for {name}")
    atoms = compounds[0].to_dict(properties=["atoms"])["atoms"]
    return [
        (atom["element"], [atom["x"], atom["y"], atom.get("z", 0)])
        for atom in atoms
    ]

for molecule in MOLECULES:
    print(f"{molecule} = ")
    pprint.pp(geometry_from_pubchem(molecule), width=100)
    print()

