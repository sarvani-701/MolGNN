
from rdkit import Chem
import torch
from torch_geometric.data import Data


def smiles_to_graph(smiles):
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError("Invalid SMILES string")

    # 1. Extract atom features
    atom_features = []

    for atom in mol.GetAtoms():
        features = [
            atom.GetAtomicNum(),
            atom.GetDegree(),
            atom.GetFormalCharge(),
            int(atom.GetIsAromatic()),
            atom.GetTotalNumHs()
        ]
        atom_features.append(features)

    x = torch.tensor(atom_features, dtype=torch.float)

    # 2. Extract bond features
    edge_indices = []
    edge_features = []

    bond_types = {
        Chem.BondType.SINGLE: 0,
        Chem.BondType.DOUBLE: 1,
        Chem.BondType.TRIPLE: 2,
        Chem.BondType.AROMATIC: 3
    }

    for bond in mol.GetBonds():
        start = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()

        features = [
            bond_types.get(bond.GetBondType(), 4),
            int(bond.IsInRing()),
            int(bond.GetIsConjugated())
        ]

        # Add both directions
        edge_indices.append([start, end])
        edge_indices.append([end, start])

        edge_features.append(features)
        edge_features.append(features)

    if edge_indices:
        edge_index = torch.tensor(
            edge_indices, dtype=torch.long
        ).t().contiguous()

        edge_attr = torch.tensor(
            edge_features, dtype=torch.float
        )
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 3), dtype=torch.float)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


if __name__ == "__main__":
    smiles = "c1ccccc1"

    graph = smiles_to_graph(smiles)

    print("Molecular Graph:")
    print(graph)

    print("\nAtom Features:")
    print(graph.x)

    print("\nBond Connections:")
    print(graph.edge_index)

    print("\nBond Features:")
    print(graph.edge_attr)
