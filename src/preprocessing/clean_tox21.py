import pandas as pd

# Load original dataset
df = pd.read_csv("data/tox21_processed.csv")

# Identify assay columns
assays = [
    col for col in df.columns
    if col not in ["SMILES", "DSSTox_CID"]
]

# Group identical molecules
cleaned_rows = []
conflict_counts = {assay: 0 for assay in assays}

for smiles, group in df.groupby("SMILES"):

    row = {
        "SMILES": smiles,
        "DSSTox_CID": group["DSSTox_CID"].iloc[0]
    }

    for assay in assays:
        values = group[assay].dropna().unique()

        if len(values) > 1:
            row[assay] = None
            conflict_counts[assay] += 1

        elif len(values) == 1:
            row[assay] = values[0]

        else:
            row[assay] = None

    cleaned_rows.append(row)

# Create cleaned DataFrame
cleaned_df = pd.DataFrame(cleaned_rows)

# Save as a separate file
cleaned_df.to_csv("data/tox21_cleaned.csv", index=False)

print("Cleaning completed!")
print("Original rows:", len(df))
print("Unique molecules:", len(cleaned_df))

print("\nConflicting molecules per assay:")
for assay, count in conflict_counts.items():
    print(assay, ":", count)

print("\nSaved: data/tox21_cleaned.csv")