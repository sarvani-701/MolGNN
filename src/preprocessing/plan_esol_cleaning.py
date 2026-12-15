import pandas as pd

df = pd.read_csv("data/esol.csv")

target = "measured log(solubility:mol/L)"

clean_records = []
excluded = []

for smiles, group in df.groupby("SMILES"):

    values = group[target].tolist()
    difference = max(values) - min(values)

    if difference > 0.05:
        excluded.append({
            "SMILES": smiles,
            "Compound IDs": group["Compound ID"].tolist(),
            "Difference": difference
        })

    else:
        clean_records.append({
            "SMILES": smiles,
            "LogS": sum(values) / len(values)
        })

print("Original records:", len(df))
print("Records retained:", len(clean_records))
print("Molecule groups excluded:", len(excluded))

print("\nExcluded groups:")
for item in excluded:
    print(item)