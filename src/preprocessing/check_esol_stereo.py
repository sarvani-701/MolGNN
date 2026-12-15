import pandas as pd
from rdkit import Chem

df = pd.read_csv("data/esol.csv")

target = "measured log(solubility:mol/L)"

duplicates = df[df["SMILES"].duplicated(keep=False)]

for smiles, group in duplicates.groupby("SMILES"):

    values = group[target].unique()

    if len(values) > 1:

        mol = Chem.MolFromSmiles(smiles)

        print("\nCompound IDs:")
        print(group["Compound ID"].tolist())

        print("Original SMILES:")
        print(smiles)

        print("Isomeric SMILES:")
        print(Chem.MolToSmiles(mol, isomericSmiles=True))

        print("Contains stereo symbols (@, /, or \\):",
              any(symbol in smiles for symbol in ["@", "/", "\\"]))

        print("Measured LogS:", values)