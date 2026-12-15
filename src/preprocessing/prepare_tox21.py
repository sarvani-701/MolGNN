
from rdkit import Chem
import pandas as pd

# Input and output paths
input_file = "data/tox21_10k_data_all.sdf/tox21_10k_data_all.sdf"
output_file = "data/tox21_processed.csv"

# The 12 Tox21 assay endpoints
assays = [
    "NR-AR",
    "NR-AR-LBD",
    "NR-AhR",
    "NR-ER",
    "NR-ER-LBD",
    "NR-Aromatase",
    "NR-PPAR-gamma",
    "SR-ARE",
    "SR-ATAD5",
    "SR-HSE",
    "SR-MMP",
    "SR-p53"
]

supplier = Chem.SDMolSupplier(input_file)

records = []
invalid_count = 0

for mol in supplier:

    if mol is None:
        invalid_count += 1
        continue

    smiles = Chem.MolToSmiles(mol)

    record = {
        "SMILES": smiles,
        "DSSTox_CID": mol.GetProp("DSSTox_CID")
        if mol.HasProp("DSSTox_CID") else None
    }

    for assay in assays:
        if mol.HasProp(assay):
            value = mol.GetProp(assay).strip()

            try:
                record[assay] = float(value)
            except ValueError:
                record[assay] = None
        else:
            record[assay] = None

    records.append(record)

# Create DataFrame
df = pd.DataFrame(records)

# Save processed dataset
df.to_csv(output_file, index=False)

print("Tox21 preprocessing completed!")
print("Valid molecules:", len(df))
print("Invalid molecules:", invalid_count)
print("Total columns:", len(df.columns))

print("\nMissing labels per assay:")
print(df[assays].isna().sum())

print("\nSaved dataset:", output_file)
