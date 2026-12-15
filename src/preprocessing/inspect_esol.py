import pandas as pd

# Load ESOL dataset
df = pd.read_csv("data/esol.csv")

print("Dataset shape:", df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

print("\nMissing values:")
print(df.isna().sum())

print("\nDuplicate SMILES:")
print(df["SMILES"].duplicated().sum())