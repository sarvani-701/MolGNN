import pandas as pd

df = pd.read_csv("data/esol.csv")

target = "measured log(solubility:mol/L)"

duplicates = df[df["SMILES"].duplicated(keep=False)]

print("Rows belonging to duplicate groups:", len(duplicates))

print("\nDuplicate molecule records:")

for smiles, group in duplicates.groupby("SMILES"):
    values = group[target].unique()

    print("\nSMILES:", smiles)
    print(group[["Compound ID", target]].to_string(index=False))

    if len(values) > 1:
        print("CONFLICTING measured values:", values)
    else:
        print("Same measured value:", values[0])