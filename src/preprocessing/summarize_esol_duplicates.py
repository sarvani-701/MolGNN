import pandas as pd

df = pd.read_csv("data/esol.csv")

target = "measured log(solubility:mol/L)"

duplicates = df[df["SMILES"].duplicated(keep=False)]

summary = []

for smiles, group in duplicates.groupby("SMILES"):

    values = group[target].tolist()

    summary.append({
        "SMILES": smiles,
        "Compound IDs": ", ".join(group["Compound ID"].astype(str)),
        "Measurements": values,
        "Difference": max(values) - min(values)
    })

result = pd.DataFrame(summary)
result = result.sort_values("Difference", ascending=False)

print(result.to_string(index=False))