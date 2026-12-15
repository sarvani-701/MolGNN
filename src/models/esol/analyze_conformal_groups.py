
import pandas as pd
import numpy as np

# Load conformal test results
df = pd.read_csv("data/esol_conformal_test_results.csv")

# Divide molecules by actual LogS
conditions = [
    df["Actual_LogS"] <= -5,
    (df["Actual_LogS"] > -5) & (df["Actual_LogS"] <= -2),
    df["Actual_LogS"] > -2
]

labels = ["Low Solubility", "Medium Solubility", "Higher Solubility"]

df["Solubility_Group"] = np.select(
    conditions,
    labels,
    default="Unknown"
)

# Calculate interval metrics
df["Absolute_Error"] = (
    df["Actual_LogS"] - df["Predicted_LogS"]
).abs()

df["Interval_Width"] = (
    df["Upper_Bound"] - df["Lower_Bound"]
)

results = df.groupby("Solubility_Group").agg(
    Molecule_Count=("Actual_LogS", "count"),
    Coverage=("Covered", "mean"),
    MAE=("Absolute_Error", "mean"),
    Average_Interval_Width=("Interval_Width", "mean")
).reset_index()

print("\n===== CONFORMAL PERFORMANCE BY SOLUBILITY GROUP =====")

for _, row in results.iterrows():
    print(f"\n{row['Solubility_Group']}")
    print(f"Molecules: {row['Molecule_Count']}")
    print(f"Coverage: {row['Coverage'] * 100:.2f}%")
    print(f"MAE: {row['MAE']:.4f}")
    print(f"Average interval width: {row['Average_Interval_Width']:.4f}")

results.to_csv(
    "data/esol_conformal_group_analysis.csv",
    index=False
)

print("\nSaved: data/esol_conformal_group_analysis.csv")
