
import pandas as pd
import numpy as np

from sklearn.metrics import mean_absolute_error, mean_squared_error


def main():

    # Load predictions from the previous analysis
    df = pd.read_csv("data/esol_test_predictions.csv")

    # Divide molecules into solubility ranges
    def classify_range(value):

        if value <= -5:
            return "Low Solubility"

        elif value <= -2:
            return "Medium Solubility"

        else:
            return "Higher Solubility"

    df["Solubility_Range"] = (
        df["Actual_LogS"].apply(classify_range)
    )

    print("\nERROR ANALYSIS BY SOLUBILITY RANGE")
    print("=" * 60)

    results = []

    for group_name, group in df.groupby(
        "Solubility_Range",
        sort=False
    ):

        actual = group["Actual_LogS"]
        predicted = group["Predicted_LogS"]

        mae = mean_absolute_error(actual, predicted)

        rmse = np.sqrt(
            mean_squared_error(actual, predicted)
        )

        results.append({
            "Solubility_Range": group_name,
            "Molecule_Count": len(group),
            "MAE": mae,
            "RMSE": rmse,
            "Mean_Error": group["Error"].mean()
        })

    summary = pd.DataFrame(results)

    print(summary.to_string(index=False))

    # Save results
    summary.to_csv(
        "data/esol_error_by_range.csv",
        index=False
    )

    print("\nResults saved to:")
    print("data/esol_error_by_range.csv")


if __name__ == "__main__":
    main()
