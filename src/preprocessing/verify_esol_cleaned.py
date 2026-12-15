import pandas as pd

df = pd.read_csv("data/esol_cleaned.csv")

print("Dataset shape:", df.shape)

print("\nDuplicate SMILES:",
      df["SMILES"].duplicated().sum())

print("\nMissing values:")
print(df.isna().sum())

print("\nLogS statistics:")
print(df["LogS"].describe())

print("\nFirst 5 rows:")
print(df.head())