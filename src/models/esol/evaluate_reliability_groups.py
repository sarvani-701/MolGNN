
import pandas as pd

# Load combined reliability results
df = pd.read_csv("data/esol_combined_reliability.csv")

# Calculate absolute prediction error
df["Absolute_Error"] = (
    df["Actual_LogS"] - df["Mean_Predicted_LogS"]
).abs()

# Summarize prediction accuracy by reliability group
summary = (
    df.groupby("Reliability_Category")
    .agg(
        Molecule_Count=("Absolute_Error", "count"),
        MAE=("Absolute_Error", "mean"),
        Median_Error=("Absolute_Error", "median"),
        RMSE=("Absolute_Error",
              lambda x: (x.pow(2).mean()) ** 0.5)
    )
    .reset_index()
    .sort_values("MAE")
)

print("\n===== ERROR BY RELIABILITY CATEGORY =====")
print(summary.to_string(index=False))

# Save results
summary.to_csv(
    "data/esol_reliability_group_performance.csv",
    index=False
)

print("\nSaved: data/esol_reliability_group_performance.csv")