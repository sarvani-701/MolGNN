
import pandas as pd
import torch

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


df = pd.read_csv("data/tox21_cleaned.csv")

train_indices = torch.load(
    "data/tox21_train_indices.pt", weights_only=False
)
val_indices = torch.load(
    "data/tox21_val_indices.pt", weights_only=False
)
test_indices = torch.load(
    "data/tox21_test_indices.pt", weights_only=False
)


def get_scaffold(smiles):
    mol = Chem.MolFromSmiles(smiles)
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    return Chem.MolToSmiles(scaffold)


df["scaffold"] = df["SMILES"].apply(get_scaffold)


train_scaffolds = {
    df.iloc[i]["scaffold"] for i in train_indices
}

val_scaffolds = {
    df.iloc[i]["scaffold"] for i in val_indices
}

test_scaffolds = {
    df.iloc[i]["scaffold"] for i in test_indices
}


print("Train-validation overlap:",
      len(train_scaffolds & val_scaffolds))

print("Train-test overlap:",
      len(train_scaffolds & test_scaffolds))

print("Validation-test overlap:",
      len(val_scaffolds & test_scaffolds))

print("\nTotal assigned molecules:",
      len(train_indices) + len(val_indices) + len(test_indices))
