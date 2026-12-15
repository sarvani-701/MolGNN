import pandas as pd
from scipy.stats import pearsonr, spearmanr

# Load combined reliability data
df = pd.read_csv("data/esol_combined_reliability.csv")

# Calculate absolute prediction error
df["Absolute_Error"] = (
    df["Actual_LogS"] - df["Mean_Predicted_LogS"]
).abs()

# Continuous reliability measures
measures = {
    "Max_Train_Similarity": "Molecular Similarity",
    "Prediction_Std": "Model Disagreement"
}

print("\n===== CONTINUOUS RELIABILITY ANALYSIS =====")
print(f"Number of molecules: {len(df)}")

for column, name in measures.items():
    pearson_r, pearson_p = pearsonr(
        df[column], df["Absolute_Error"]
    )

    spearman_r, spearman_p = spearmanr(
        df[column], df["Absolute_Error"]
    )

    print(f"\n{name}")
    print(f"Pearson correlation:  {pearson_r:.4f}")
    print(f"Pearson p-value:      {pearson_p:.4f}")
    print(f"Spearman correlation: {spearman_r:.4f}")
    print(f"Spearman p-value:     {spearman_p:.4f}")

# Combined linear regression
from sklearn.linear_model import LinearRegression

X = df[["Max_Train_Similarity", "Prediction_Std"]]
y = df["Absolute_Error"]

model = LinearRegression()
model.fit(X, y)

print("\n===== COMBINED ANALYSIS =====")
print(f"R-squared: {model.score(X, y):.4f}")
print(f"Similarity coefficient: {model.coef_[0]:.4f}")
print(f"Disagreement coefficient: {model.coef_[1]:.4f}")
print(f"Intercept: {model.intercept_:.4f}")