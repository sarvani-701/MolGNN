
import pandas as pd
import torch

from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski


def main():
    # Load predictions and original cleaned dataset
    predictions = pd.read_csv("data/esol_test_predictions.csv")
    esol_df = pd.read_csv("data/esol_cleaned.csv")

    # Recover test molecule SMILES in the same order as predictions
    test_indices = torch.load(
        "data/esol_test_indices.pt",
        map_location="cpu",
        weights_only=False
    )

    test_df = esol_df.iloc[test_indices].reset_index(drop=True)

    # Verify row alignment
    if len(predictions) != len(test_df):
        raise ValueError(
            "Prediction count does not match the number of test molecules."
        )

    # Combine SMILES and predictions
    df = predictions.copy()
    df["SMILES"] = test_df["SMILES"].values

    results = []

    for _, row in df.iterrows():
        mol = Chem.MolFromSmiles(row["SMILES"])

        if mol is None:
            continue

        results.append({
            "SMILES": row["SMILES"],
            "Actual_LogS": row["Actual_LogS"],
            "Predicted_LogS": row["Predicted_LogS"],
            "Absolute_Error": row["Absolute_Error"],
            "Molecular_Weight": Descriptors.MolWt(mol),
            "LogP": Descriptors.MolLogP(mol),
            "TPSA": Descriptors.TPSA(mol),
            "HBD": Lipinski.NumHDonors(mol),
            "HBA": Lipinski.NumHAcceptors(mol),
            "Rotatable_Bonds": Lipinski.NumRotatableBonds(mol)
        })

    result_df = pd.DataFrame(results)

    print("\n===== DESCRIPTOR VS ABSOLUTE ERROR CORRELATION =====")

    correlations = result_df.corr(
        numeric_only=True
    )["Absolute_Error"]

    print(correlations.sort_values(ascending=False).round(3))

    print("\n===== ERROR BY MOLECULAR WEIGHT =====")

    result_df["MW_Group"] = pd.cut(
        result_df["Molecular_Weight"],
        bins=[0, 200, 300, 400, float("inf")],
        labels=["Below 200", "200-300", "300-400", "Above 400"]
    )

    print(
        result_df.groupby("MW_Group", observed=False)["Absolute_Error"]
        .agg(["count", "mean", "median"])
        .round(3)
    )

    print("\n===== ERROR BY LOGP =====")

    result_df["LogP_Group"] = pd.cut(
        result_df["LogP"],
        bins=[-float("inf"), 2, 4, 6, float("inf")],
        labels=["Below 2", "2-4", "4-6", "Above 6"]
    )

    print(
        result_df.groupby("LogP_Group", observed=False)["Absolute_Error"]
        .agg(["count", "mean", "median"])
        .round(3)
    )

    result_df.to_csv(
        "data/esol_descriptor_error_analysis.csv",
        index=False
    )

    print("\nSaved to data/esol_descriptor_error_analysis.csv")


if __name__ == "__main__":
    main()
