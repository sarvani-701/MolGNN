
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski


def calculate_properties(smiles):
    mol = Chem.MolFromSmiles(smiles)

    return {
        "Molecular_Weight": Descriptors.MolWt(mol),
        "LogP": Descriptors.MolLogP(mol),
        "TPSA": Descriptors.TPSA(mol),
        "HBD": Lipinski.NumHDonors(mol),
        "HBA": Lipinski.NumHAcceptors(mol),
        "Rotatable_Bonds": Lipinski.NumRotatableBonds(mol)
    }


def main():
    df = pd.read_csv("data/esol_cleaned.csv")

    train_indices = pd.read_csv(
        "data/esol_cleaned.csv"
    ).index

    import torch

    train_indices = torch.load(
        "data/esol_train_indices.pt",
        map_location="cpu",
        weights_only=False
    )

    train_df = df.iloc[train_indices].copy()

    low_test_df = pd.read_csv(
        "data/esol_low_solubility_properties.csv"
    )

    low_test_df = low_test_df[
        low_test_df["Actual_LogS"] <= -5
    ].copy()

    train_properties = pd.DataFrame(
        [calculate_properties(s) for s in train_df["SMILES"]]
    )

    test_properties = pd.DataFrame(
        [calculate_properties(s) for s in low_test_df["SMILES"]]
    )

    print("\n===== TRAINING VS LOW-SOLUBILITY TEST =====")

    for column in train_properties.columns:
        print(f"\n{column}")
        print(
            "Training mean:",
            round(train_properties[column].mean(), 3)
        )
        print(
            "Low-solubility test mean:",
            round(test_properties[column].mean(), 3)
        )

    print("\n===== LOGS DISTRIBUTION =====")
    print("Training LogS:")
    print(train_df["LogS"].describe().round(3))

    print("\nLow-solubility test LogS:")
    print(low_test_df["Actual_LogS"].describe().round(3))

    output = pd.concat([
        train_properties.assign(Group="Training"),
        test_properties.assign(Group="Low-solubility test")
    ])

    output.to_csv(
        "data/esol_descriptor_distribution.csv",
        index=False
    )

    print("\nSaved to data/esol_descriptor_distribution.csv")


if __name__ == "__main__":
    main()
