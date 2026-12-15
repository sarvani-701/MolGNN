
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_smiles(smiles):
    """
    Check whether a SMILES string represents
    a chemically valid molecule.
    """

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return None

    return mol


def generate_modifications(smiles, max_weight=500, max_alternatives=20):
    """
    Generate simple molecular modifications.

    Initial operations:
    1. Add a methyl group.
    2. Add a hydroxyl group.
    3. Add a fluorine atom.

    Only chemically valid, unique molecules are returned.
    """

    original_mol = validate_smiles(smiles)

    if original_mol is None:
        raise ValueError("Invalid input SMILES.")

    modifications = []

    # Add a methyl group to suitable atoms
    for atom in original_mol.GetAtoms():

        if atom.GetSymbol() not in ["C", "N", "O"]:
            continue

        editable = Chem.RWMol(original_mol)

        new_atom = Chem.Atom("C")
        new_index = editable.AddAtom(new_atom)

        editable.AddBond(
            atom.GetIdx(),
            new_index,
            Chem.BondType.SINGLE
        )

        modified_mol = editable.GetMol()

        try:
            Chem.SanitizeMol(modified_mol)
            modifications.append(modified_mol)
        except Exception:
            continue

    # Add a hydroxyl group
    for atom in original_mol.GetAtoms():

        if atom.GetSymbol() != "C":
            continue

        editable = Chem.RWMol(original_mol)

        oxygen_index = editable.AddAtom(Chem.Atom("O"))

        editable.AddBond(
            atom.GetIdx(),
            oxygen_index,
            Chem.BondType.SINGLE
        )

        modified_mol = editable.GetMol()

        try:
            Chem.SanitizeMol(modified_mol)
            modifications.append(modified_mol)
        except Exception:
            continue

    # Add a fluorine atom
    for atom in original_mol.GetAtoms():

        if atom.GetSymbol() != "C":
            continue

        editable = Chem.RWMol(original_mol)

        fluorine_index = editable.AddAtom(Chem.Atom("F"))

        editable.AddBond(
            atom.GetIdx(),
            fluorine_index,
            Chem.BondType.SINGLE
        )

        modified_mol = editable.GetMol()

        try:
            Chem.SanitizeMol(modified_mol)
            modifications.append(modified_mol)
        except Exception:
            continue

    # Convert to canonical SMILES and filter candidates
    original_smiles = Chem.MolToSmiles(original_mol)
    original_weight = Descriptors.MolWt(original_mol)

    unique_smiles = set()

    for mol in modifications:

        try:
            Chem.SanitizeMol(mol)

            modified_smiles = Chem.MolToSmiles(mol)

            # Exclude original molecule
            if modified_smiles == original_smiles:
                continue

            # Filter by molecular weight
            
            modified_weight = Descriptors.MolWt(mol)

            if modified_weight > max_weight:
                continue

            # Limit molecular weight increase
            if modified_weight - original_weight > 50:
                continue

            unique_smiles.add(modified_smiles)

        except Exception:
            continue

    # Limit number of alternatives
    return sorted(unique_smiles)[:max_alternatives]



if __name__ == "__main__":

    test_smiles = "CCO"

    alternatives = generate_modifications(test_smiles)

    print("Original molecule:", test_smiles)

    print("\nGenerated alternatives:")

    for i, alternative in enumerate(alternatives, start=1):
        print(f"{i}. {alternative}")

    print("\nTotal alternatives:", len(alternatives))
