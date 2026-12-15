
import pandas as pd

# Load the updated reliability results
df = pd.read_csv("data/modification_reliability.csv")

# Select the important columns
assays = [
    "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-ER",
    "NR-ER-LBD", "NR-Aromatase", "NR-PPAR-gamma",
    "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53"
]

columns = [
    "SMILES",
    "Predicted_LogS",
    "LogS_Change",
    "Max_Training_Similarity",
    "Structural_Familiarity",
    "Average_Prediction_Std",
    "Model_Agreement"
]

# Include all assay probabilities
for assay in assays:
    columns.append(assay)

# Keep only columns that exist
columns = [col for col in columns if col in df.columns]

final_report = df[columns].copy()

# Save final report
final_report.to_csv(
    "data/final_molecule_reliability_report.csv",
    index=False
)

print("\nFINAL MOLECULE RELIABILITY REPORT")
print("=" * 70)

print(final_report.to_string(index=False))

print("\nSTRUCTURAL FAMILIARITY SUMMARY")
print(final_report["Structural_Familiarity"].value_counts())

print("\nMODEL AGREEMENT SUMMARY")
print(final_report["Model_Agreement"].value_counts())

print("\nReport saved to:")
print("data/final_molecule_reliability_report.csv")

