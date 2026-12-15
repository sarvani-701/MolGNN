
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit import DataStructs

# Create Morgan fingerprint generator
fingerprint_generator = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    fpSize=2048
)


def calculate_fingerprint(smiles):
    """Convert a SMILES string into a Morgan fingerprint."""

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    return fingerprint_generator.GetFingerprint(mol)


def calculate_max_similarity(test_smiles, train_smiles_list):
    """
    Calculate the maximum Tanimoto similarity between
    a test molecule and the training molecules.
    """

    test_fp = calculate_fingerprint(test_smiles)

    train_fps = [
        calculate_fingerprint(smiles)
        for smiles in train_smiles_list
    ]

    if not train_fps:
        raise ValueError("Training molecule list is empty.")

    similarities = DataStructs.BulkTanimotoSimilarity(
        test_fp,
        train_fps
    )

    return max(similarities)



if __name__ == "__main__":

    # Load the cleaned Tox21 dataset
    df = pd.read_csv("data/tox21_cleaned.csv")

    # Load training and test indices
    train_indices = torch.load(
        "data/tox21_train_indices.pt",
        map_location="cpu"
    )

    test_indices = torch.load(
        "data/tox21_test_indices.pt",
        map_location="cpu"
    )

    if isinstance(train_indices, torch.Tensor):
        train_indices = train_indices.tolist()

    if isinstance(test_indices, torch.Tensor):
        test_indices = test_indices.tolist()

    # Extract SMILES
    train_smiles = df.iloc[train_indices]["SMILES"].tolist()
    test_smiles = df.iloc[test_indices]["SMILES"].tolist()

    print("Training molecules:", len(train_smiles))
    print("Test molecules:", len(test_smiles))

    # Calculate training fingerprints only once
    print("\nGenerating training fingerprints...")

    train_fps = [
        calculate_fingerprint(smiles)
        for smiles in train_smiles
    ]

    # Calculate similarity for every test molecule
    results = []

    print("\nCalculating test molecule similarities...")

    for i, smiles in enumerate(test_smiles):

        test_fp = calculate_fingerprint(smiles)

        similarities = DataStructs.BulkTanimotoSimilarity(
            test_fp,
            train_fps
        )

        max_similarity = max(similarities)

        if max_similarity >= 0.70:
            familiarity = "High"
        elif max_similarity >= 0.40:
            familiarity = "Moderate"
        else:
            familiarity = "Low"

        results.append({
            "SMILES": smiles,
            "Max_Training_Similarity": max_similarity,
            "Structural_Familiarity": familiarity
        })

        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/805 molecules")

    # Save results
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        "data/tox21_test_similarity.csv",
        index=False
    )

    print("\nSimilarity calculation completed!")
    print("Total test molecules:", len(results_df))
    print("Average similarity:",
          round(results_df["Max_Training_Similarity"].mean(), 4))
    print("Minimum similarity:",
          round(results_df["Max_Training_Similarity"].min(), 4))
    print("Maximum similarity:",
          round(results_df["Max_Training_Similarity"].max(), 4))

    print("\nResults saved to data/tox21_test_similarity.csv")
    print("\nStructural Familiarity Distribution:")
    print(results_df["Structural_Familiarity"].value_counts())

    print("\nPercentage Distribution:")
    print(
        results_df["Structural_Familiarity"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )