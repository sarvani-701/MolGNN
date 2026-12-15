
import pandas as pd
import torch

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator


# Load generated alternatives
results = pd.read_csv("data/molecule_comparison_results.csv")

# Load cleaned Tox21 dataset
tox21_df = pd.read_csv("data/tox21_cleaned.csv")

# Load training indices
train_indices = torch.load(
    "data/tox21_train_indices.pt",
    map_location="cpu",
    weights_only=True
)

train_smiles = tox21_df.iloc[train_indices]["SMILES"].tolist()

# Create Morgan fingerprint generator
generator = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    fpSize=2048
)

# Precompute training fingerprints
train_fingerprints = []

for smiles in train_smiles:
    mol = Chem.MolFromSmiles(smiles)

    if mol is not None:
        train_fingerprints.append(
            generator.GetFingerprint(mol)
        )


def calculate_similarity(smiles):

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return None

    fingerprint = generator.GetFingerprint(mol)

    similarities = DataStructs.BulkTanimotoSimilarity(
        fingerprint,
        train_fingerprints
    )

    return max(similarities)


# Calculate structural familiarity
similarities = []

for smiles in results["SMILES"]:

    similarity = calculate_similarity(smiles)
    similarities.append(similarity)


results["Max_Training_Similarity"] = similarities


def classify_familiarity(similarity):

    if similarity >= 0.70:
        return "High"

    elif similarity >= 0.40:
        return "Moderate"

    else:
        return "Low"


results["Structural_Familiarity"] = (
    results["Max_Training_Similarity"]
    .apply(classify_familiarity)
)

# Save results
results.to_csv(
    "data/modification_reliability.csv",
    index=False
)

print("\nStructural Familiarity Results:")

print(
    results[
        [
            "SMILES",
            "Max_Training_Similarity",
            "Structural_Familiarity"
        ]
    ].to_string(index=False)
)

print("\nResults saved to data/modification_reliability.csv")
