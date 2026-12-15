
import torch
import pandas as pd

from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem


# Load cleaned ESOL dataset and saved split indices
df = pd.read_csv("data/esol_cleaned.csv")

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

train_smiles = df.iloc[train_indices]["SMILES"].tolist()
test_smiles = df.iloc[test_indices]["SMILES"].tolist()


# Load three-seed predictions and uncertainty
predictions = pd.read_csv(
    "data/esol_gat_three_seed_predictions.csv"
)

if len(predictions) != len(test_smiles):
    raise ValueError(
        "Prediction count does not match test molecule count."
    )


# Generate Morgan fingerprints
def get_fingerprint(smiles):
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return None

    return AllChem.GetMorganFingerprintAsBitVect(
        mol, radius=2, nBits=2048
    )


train_fingerprints = [
    get_fingerprint(s) for s in train_smiles
]

test_fingerprints = [
    get_fingerprint(s) for s in test_smiles
]


# Calculate maximum similarity to training molecules
max_similarities = []

for fingerprint in test_fingerprints:

    if fingerprint is None:
        max_similarities.append(float("nan"))
        continue

    similarities = DataStructs.BulkTanimotoSimilarity(
        fingerprint,
        train_fingerprints
    )

    max_similarities.append(max(similarities))


# Combine results
result = predictions.copy()

result["SMILES"] = test_smiles
result["Max_Train_Similarity"] = max_similarities


# Similarity categories
def classify_similarity(value):
    if pd.isna(value):
        return "Unknown"
    elif value >= 0.70:
        return "High"
    elif value >= 0.40:
        return "Moderate"
    else:
        return "Low"


# Prediction disagreement categories
def classify_uncertainty(value):
    if value <= 0.25:
        return "Low"
    elif value <= 0.75:
        return "Moderate"
    else:
        return "High"


result["Similarity_Level"] = (
    result["Max_Train_Similarity"].apply(classify_similarity)
)

result["Uncertainty_Level"] = (
    result["Prediction_Std"].apply(classify_uncertainty)
)


# Four broad reliability situations
def classify_reliability(row):

    familiar = row["Max_Train_Similarity"] >= 0.40
    agreement = row["Prediction_Std"] <= 0.75

    if familiar and agreement:
        return "Familiar + Model Agreement"
    elif familiar and not agreement:
        return "Familiar + Model Disagreement"
    elif not familiar and agreement:
        return "Unfamiliar + Model Agreement"
    else:
        return "Unfamiliar + Model Disagreement"


result["Reliability_Category"] = result.apply(
    classify_reliability, axis=1
)


# Save detailed report
result.to_csv(
    "data/esol_combined_reliability.csv",
    index=False
)


print("\n===== COMBINED RELIABILITY SUMMARY =====")

print(
    result["Reliability_Category"]
    .value_counts()
    .to_string()
)

print("\n===== SIMILARITY SUMMARY =====")
print(result["Similarity_Level"].value_counts().to_string())

print("\n===== UNCERTAINTY SUMMARY =====")
print(result["Uncertainty_Level"].value_counts().to_string())

print("\n===== SAMPLE RESULTS =====")

print(
    result[
        [
            "SMILES",
            "Max_Train_Similarity",
            "Prediction_Std",
            "Reliability_Category"
        ]
    ].head(10).to_string(index=False)
)

print("\nSaved: data/esol_combined_reliability.csv")
