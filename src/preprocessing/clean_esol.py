import pandas as pd

df = pd.read_csv("data/esol.csv")

target = "measured log(solubility:mol/L)"

# Remove unnecessary whitespace
df["SMILES"] = df["SMILES"].str.strip()

clean_records = []
excluded_records = []

for smiles, group in df.groupby("SMILES"):

    values = group[target].tolist()
    difference = max(values) - min(values)

    if difference > 0.05:
        excluded_records.append({
            "SMILES": smiles,
            "Compound IDs": ", ".join(
                group["Compound ID"].astype(str)
            ),
            "Difference": difference
        })

    else:
        clean_records.append({
            "SMILES": smiles,
            "LogS": sum(values) / len(values)
        })

# Save cleaned dataset
clean_df = pd.DataFrame(clean_records)

clean_df.to_csv("data/esol_cleaned.csv", index=False)

# Save excluded records for documentation
excluded_df = pd.DataFrame(excluded_records)

excluded_df.to_csv(
    "data/esol_excluded_duplicates.csv",
    index=False
)

print("ESOL cleaning completed!")
print("Original records:", len(df))
print("Cleaned molecules:", len(clean_df))
print("Excluded groups:", len(excluded_df))
print("Excluded records:", sum(
    df["SMILES"].isin(excluded_df["SMILES"])
))
print("Remaining duplicate SMILES:",
      clean_df["SMILES"].duplicated().sum())

print("\nSaved:")
print("data/esol_cleaned.csv")
print("data/esol_excluded_duplicates.csv")