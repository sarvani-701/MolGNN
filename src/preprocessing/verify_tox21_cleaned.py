import pandas as pd

df = pd.read_csv("data/tox21_cleaned.csv")

assays = [
    col for col in df.columns
    if col not in ["SMILES", "DSSTox_CID"]
]

print("Dataset shape:", df.shape)

print("\nDuplicate SMILES:", df["SMILES"].duplicated().sum())

print("\nAssay label values:")
for assay in assays:
    print(assay, ":", sorted(df[assay].dropna().unique()))

print("\nMissing labels per assay:")
print(df[assays].isna().sum())