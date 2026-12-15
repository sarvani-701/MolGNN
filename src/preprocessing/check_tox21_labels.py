
import pandas as pd

file_path = "data/tox21_processed.csv"

df = pd.read_csv(file_path)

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

print("Dataset shape:", df.shape)

print("\nLabel value counts for each assay:")

for assay in assays:
    print(f"\n{assay}:")
    print(df[assay].value_counts(dropna=False).sort_index())

print("\nDuplicate SMILES:", df["SMILES"].duplicated().sum())

