
import pandas as pd

# Load structural similarity results
similarity_df = pd.read_csv(
    "data/tox21_test_similarity.csv"
)

# Load GAT model agreement results
agreement_df = pd.read_csv(
    "data/tox21_gat_agreement.csv"
)

# Combine both datasets
results = similarity_df.copy()

std_columns = [
    col for col in agreement_df.columns
    if col.endswith("_Prediction_Std")
]

# Calculate average prediction variation per molecule
results["Average_Prediction_Std"] = (
    agreement_df[std_columns].mean(axis=1)
)

# Classify structural familiarity
def classify_familiarity(score):

    if score >= 0.70:
        return "High"

    elif score >= 0.40:
        return "Moderate"

    return "Low"


# Classify model agreement
def classify_agreement(score):

    if score <= 0.05:
        return "High"

    elif score <= 0.10:
        return "Moderate"

    return "Low"


results["Structural_Familiarity"] = (
    results["Max_Training_Similarity"]
    .apply(classify_familiarity)
)

results["Model_Agreement"] = (
    results["Average_Prediction_Std"]
    .apply(classify_agreement)
)

# Save combined results
results.to_csv(
    "data/tox21_reliability_report.csv",
    index=False
)

# Display summary
print("\nReliability Report Summary")
print("--------------------------")

print("\nStructural Familiarity:")
print(results["Structural_Familiarity"].value_counts())

print("\nModel Agreement:")
print(results["Model_Agreement"].value_counts())

print("\nAverage Prediction Standard Deviation:")
print(
    round(
        results["Average_Prediction_Std"].mean(),
        4
    )
)

print("\nTotal molecules:", len(results))

print(
    "\nSaved to data/tox21_reliability_report.csv"
)
