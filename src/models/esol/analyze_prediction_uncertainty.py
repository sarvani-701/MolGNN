
import pandas as pd

# Load predictions from the three ESOL GAT models
df = pd.read_csv("data/esol_gat_three_seed_predictions.csv")

# Sort molecules by prediction disagreement
df = df.sort_values(
    by="Prediction_Std",
    ascending=False
)

# Assign exploratory uncertainty categories
def classify_uncertainty(std):
    if std <= 0.25:
        return "Low"
    elif std <= 0.75:
        return "Moderate"
    else:
        return "High"

df["Uncertainty_Level"] = df["Prediction_Std"].apply(
    classify_uncertainty
)

# Save detailed results
df.to_csv(
    "data/esol_prediction_uncertainty.csv",
    index=False
)

print("\n===== UNCERTAINTY SUMMARY =====")
print(df["Uncertainty_Level"].value_counts())

print("\n===== TOP 10 MOLECULES WITH HIGHEST DISAGREEMENT =====")
print(
    df[
        [
            "Actual_LogS",
            "Mean_Predicted_LogS",
            "Prediction_Std",
            "Uncertainty_Level"
        ]
    ].head(10).to_string(index=False)
)

print("\nSaved: data/esol_prediction_uncertainty.csv")
