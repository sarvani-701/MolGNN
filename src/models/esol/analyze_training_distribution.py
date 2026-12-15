
import pandas as pd
import torch


def classify_range(value):

    if value <= -5:
        return "Low Solubility"

    elif value <= -2:
        return "Medium Solubility"

    else:
        return "Higher Solubility"


def main():

    # Load cleaned ESOL dataset
    df = pd.read_csv("data/esol_cleaned.csv")

    # Load training indices
    train_indices = torch.load(
        "data/esol_train_indices.pt",
        map_location="cpu",
        weights_only=True
    )

    # Select only training molecules
    train_df = df.iloc[train_indices].copy()

    # Classify solubility ranges
    train_df["Solubility_Range"] = (
        train_df["LogS"].apply(classify_range)
    )

    # Count molecules in each range
    summary = (
        train_df["Solubility_Range"]
        .value_counts()
        .reindex(
            [
                "Low Solubility",
                "Medium Solubility",
                "Higher Solubility"
            ],
            fill_value=0
        )
        .reset_index()
    )

    summary.columns = ["Solubility_Range", "Molecule_Count"]

    summary["Percentage"] = (
        summary["Molecule_Count"] / len(train_df) * 100
    )

    print("\nESOL TRAINING DATA DISTRIBUTION")
    print("=" * 55)

    print(summary.to_string(index=False))

    print("\nTotal training molecules:", len(train_df))

    # Save results
    summary.to_csv(
        "data/esol_training_distribution.csv",
        index=False
    )

    print("\nResults saved to:")
    print("data/esol_training_distribution.csv")


if __name__ == "__main__":
    main()
