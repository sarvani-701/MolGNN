
import pandas as pd
import random
import torch

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


# 1. Load dataset and molecular graphs
df = pd.read_csv("data/esol_cleaned.csv")
graphs = torch.load("data/esol_graphs.pt", weights_only=False)

assert len(df) == len(graphs), "Dataset and graph counts do not match!"


# 2. Generate scaffolds
def get_scaffold(smiles):
    mol = Chem.MolFromSmiles(smiles)
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    return Chem.MolToSmiles(scaffold)


df["scaffold"] = df["SMILES"].apply(get_scaffold)


# 3. Group indices by scaffold
scaffold_groups = {}

for index, scaffold in enumerate(df["scaffold"]):
    scaffold_groups.setdefault(scaffold, []).append(index)


# 4. Shuffle and sort groups
random.seed(42)

groups = list(scaffold_groups.values())
random.shuffle(groups)
groups.sort(key=len, reverse=True)


# 5. Assign groups to splits
total = len(graphs)

train_target = 0.8 * total
val_target = 0.1 * total

train_indices = []
val_indices = []
test_indices = []

for group in groups:
    if len(train_indices) + len(group) <= train_target:
        train_indices.extend(group)

    elif len(val_indices) + len(group) <= val_target:
        val_indices.extend(group)

    else:
        test_indices.extend(group)


# 6. Create graph datasets
train_graphs = [graphs[i] for i in train_indices]
val_graphs = [graphs[i] for i in val_indices]
test_graphs = [graphs[i] for i in test_indices]


# 7. Save datasets
torch.save(train_graphs, "data/esol_train.pt")
torch.save(val_graphs, "data/esol_val.pt")
torch.save(test_graphs, "data/esol_test.pt")

torch.save(train_indices, "data/esol_train_indices.pt")
torch.save(val_indices, "data/esol_val_indices.pt")
torch.save(test_indices, "data/esol_test_indices.pt")


# 8. Print results
print("ESOL scaffold splitting completed!")
print("Training molecules:", len(train_graphs))
print("Validation molecules:", len(val_graphs))
print("Testing molecules:", len(test_graphs))

print("Total molecules:",
      len(train_graphs) + len(val_graphs) + len(test_graphs))

print("\nAll datasets saved successfully!")
