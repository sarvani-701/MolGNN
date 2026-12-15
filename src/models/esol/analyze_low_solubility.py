
import torch
import numpy as np
import pandas as pd

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from torch_geometric.loader import DataLoader

from src.models.esol.gat_model import ESOLGAT


def main():
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load original cleaned dataset
    df = pd.read_csv("data/esol_cleaned.csv")

    # Load graph datasets and their original CSV row indices
    train_data = torch.load(
        "data/esol_train.pt",
        map_location="cpu",
        weights_only=False
    )

    test_data = torch.load(
        "data/esol_test.pt",
        map_location="cpu",
        weights_only=False
    )

    train_indices = torch.load(
        "data/esol_train_indices.pt",
        map_location="cpu",
        weights_only=False
    )

    test_indices = torch.load(
        "data/esol_test_indices.pt",
        map_location="cpu",
        weights_only=False
    )

    train_indices = np.array(train_indices)
    test_indices = np.array(test_indices)

    # Recover original SMILES using saved indices
    train_smiles = df.iloc[train_indices]["SMILES"].tolist()
    test_smiles = df.iloc[test_indices]["SMILES"].tolist()

    # Load trained original GAT
    model = ESOLGAT().to(device)

    model.load_state_dict(
        torch.load(
            "models/esol_gat.pth",
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    test_loader = DataLoader(
        test_data,
        batch_size=32,
        shuffle=False
    )

    actual = []
    predicted = []

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)

            output = model(batch).view(-1)

            actual.extend(batch.y.view(-1).cpu().numpy())
            predicted.extend(output.cpu().numpy())

    actual = np.array(actual)
    predicted = np.array(predicted)

    # Generate Morgan fingerprints
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2,
        fpSize=2048
    )

    train_fps = []

    for smiles in train_smiles:
        mol = Chem.MolFromSmiles(smiles)
        train_fps.append(generator.GetFingerprint(mol))

    # Analyze low-solubility test molecules
    results = []

    for i, smiles in enumerate(test_smiles):

        if actual[i] > -5:
            continue

        mol = Chem.MolFromSmiles(smiles)
        fp = generator.GetFingerprint(mol)

        similarities = DataStructs.BulkTanimotoSimilarity(
            fp,
            train_fps
        )

        max_similarity = max(similarities)

        results.append({
            "SMILES": smiles,
            "Actual_LogS": actual[i],
            "Predicted_LogS": predicted[i],
            "Absolute_Error": abs(actual[i] - predicted[i]),
            "Max_Train_Similarity": max_similarity
        })

    result_df = pd.DataFrame(results)

    result_df = result_df.sort_values(
        "Absolute_Error",
        ascending=False
    )

    print("\n===== LOW SOLUBILITY TEST MOLECULES =====")
    print(result_df.to_string(index=False))

    print("\n===== SUMMARY =====")
    print("Number of molecules:", len(result_df))
    print(
        "Average absolute error:",
        result_df["Absolute_Error"].mean()
    )
    print(
        "Average maximum similarity:",
        result_df["Max_Train_Similarity"].mean()
    )

    result_df.to_csv(
        "data/esol_low_solubility_analysis.csv",
        index=False
    )

    print("\nSaved to data/esol_low_solubility_analysis.csv")


if __name__ == "__main__":
    main()
