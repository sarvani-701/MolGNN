import pandas as pd

df = pd.read_csv("data/tox21_processed.csv")

smiles = "Br.CN1[C@@H]2C[C@@H](OC(=O)[C@H](CO)c3ccccc3)C[C@H]1[C@@H]1O[C@@H]12.O.O.O"

group = df[df["SMILES"] == smiles]

print("Records for this molecule:")
print(group.to_string(index=False))

print("\nConflicting assays:")

assays = [
    col for col in df.columns
    if col not in ["SMILES", "DSSTox_CID"]
]

for assay in assays:
    values = group[assay].dropna().unique()

    if len(values) > 1:
        print(assay, ":", values)