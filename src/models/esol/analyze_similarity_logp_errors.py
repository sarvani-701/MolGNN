
import pandas as pd
import torch

from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors


def calculate_similarity(smiles, train_fingerprints):
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return 0.0

    fp = AllChem.GetMorganFingerprintAsBitVect(
        mol, radius=2, nBits=2048
    )

    similarities = DataStructs.BulkTanimotoSimilarity(
        fp, train_fingerprints
    )

    return max(similarities) if similarities else 0.0


def main():
    predictions = pd.read_csv("data/esol_test_predictions.csv")
    esol_df = pd.read_csv("data/esol_cleaned.csv")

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

    train_df = esol_df.iloc[train_indices]
    test_df = esol_df.iloc[test_indices].reset_index(drop=True)

    if len(predictions) != len(test_df):
        raise ValueError("Prediction and test molecule counts do not match.")

    df = predictions.copy()
    df["SMILES"] = test_df["SMILES"].values

    # Generate fingerprints for training molecules
    train_fingerprints = []

    for smiles in train_df["SMILES"]:
        mol = Chem.MolFromSmiles(smiles)

        if mol is not None:
            fp = AllChem.GetMorganFingerprintAsBitVect(
                mol, radius=2, nBits=2048
            )
            train_fingerprints.append(fp)

    # Calculate descriptors and maximum training similarity
    df["LogP"] = [
        Descriptors.MolLogP(Chem.MolFromSmiles(s))
        for s in df["SMILES"]
    ]

    df["Max_Train_Similarity"] = [
        calculate_similarity(s, train_fingerprints)
        for s in df["SMILES"]
    ]

    # Group molecules by LogP
    df["LogP_Group"] = pd.cut(
        df["LogP"],
        bins=[-float("inf"), 2, 4, 6, float("inf")],
        labels=["Below 2", "2-4", "4-6", "Above 6"]
    )

    # Group molecules by structural similarity
    df["Similarity_Group"] = pd.cut(
        df["Max_Train_Similarity"],
        bins=[-0.001, 0.4, 0.7, 1.001],
        labels=["Low", "Moderate", "High"]
    )

    print("\n===== ERROR BY LOGP AND SIMILARITY =====")

    grouped = df.groupby(
        ["LogP_Group", "Similarity_Group"],
        observed=False
    )["Absolute_Error"].agg(
        ["count", "mean", "median"]
    )

    print(grouped.round(3))

    print("\n===== CORRELATIONS =====")

    print(
        df[
            ["Absolute_Error", "LogP", "Max_Train_Similarity"]
        ].corr().round(3)
    )

    df.to_csv(
        "data/esol_similarity_logp_error_analysis.csv",
        index=False
    )

    print("\nSaved to data/esol_similarity_logp_error_analysis.csv")


if __name__ == "__main__":
    main()
