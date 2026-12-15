
import pandas as pd

df = pd.read_csv("data/tox21_processed.csv")

assays = [
    "NR-AR", "NR-AR-LBD", "NR-AhR",
    "NR-ER", "NR-ER-LBD", "NR-Aromatase",
    "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5",
    "SR-HSE", "SR-MMP", "SR-p53"
]

# Find repeated SMILES
duplicate_rows = df[df.duplicated("SMILES", keep=False)]

print("Total rows:", len(df))
print("Rows belonging to duplicate groups:", len(duplicate_rows))
print("Unique duplicate SMILES:", duplicate_rows["SMILES"].nunique())

# Check whether duplicate molecules have conflicting labels
print("\nChecking conflicting labels:")

for assay in assays:
    conflicts = 0

    for smiles, group in duplicate_rows.groupby("SMILES"):
        values = group[assay].dropna().unique()

        if len(values) > 1:
            conflicts += 1

    print(f"{assay}: {conflicts} conflicting duplicate groups")
