
import torch
import pandas as pd
import matplotlib.pyplot as plt

from torch_geometric.loader import DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.models.esol.gat_model import ESOLGAT


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Load test dataset
    test_data = torch.load(
        "data/esol_test.pt",
        map_location="cpu",
        weights_only=False
    )

    test_loader = DataLoader(
        test_data,
        batch_size=32,
        shuffle=False
    )

    # Load trained GAT model
    model = ESOLGAT().to(device)

    model.load_state_dict(
        torch.load(
            "models/esol_gat.pth",
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    actual_values = []
    predicted_values = []

    with torch.no_grad():

        for batch in test_loader:

            batch = batch.to(device)

            predictions = model(batch)

            actual_values.extend(
                batch.y.view(-1).cpu().tolist()
            )

            predicted_values.extend(
                predictions.view(-1).cpu().tolist()
            )

    # Create results dataframe
    results = pd.DataFrame({
        "Actual_LogS": actual_values,
        "Predicted_LogS": predicted_values
    })

    results["Error"] = (
        results["Predicted_LogS"] - results["Actual_LogS"]
    )

    results["Absolute_Error"] = results["Error"].abs()

    # Calculate metrics
    mae = mean_absolute_error(actual_values, predicted_values)

    rmse = mean_squared_error(
        actual_values,
        predicted_values
    ) ** 0.5

    r2 = r2_score(actual_values, predicted_values)

    print("\nESOL GAT ERROR ANALYSIS")
    print("=" * 40)

    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")

    print("\nLargest prediction errors:")

    print(
        results.sort_values(
            "Absolute_Error",
            ascending=False
        ).head(10).to_string(index=False)
    )

    # Save detailed predictions
    results.to_csv(
        "data/esol_test_predictions.csv",
        index=False
    )

    # Actual vs predicted plot
    plt.figure(figsize=(7, 6))

    plt.scatter(
        actual_values,
        predicted_values,
        alpha=0.7
    )

    min_value = min(
        min(actual_values),
        min(predicted_values)
    )

    max_value = max(
        max(actual_values),
        max(predicted_values)
    )

    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--"
    )

    plt.xlabel("Actual LogS")
    plt.ylabel("Predicted LogS")
    plt.title("ESOL GAT: Actual vs Predicted LogS")

    plt.tight_layout()
    plt.savefig(
        "data/esol_actual_vs_predicted.png",
        dpi=300
    )

    plt.show()

    print("\nFiles saved:")
    print("data/esol_test_predictions.csv")
    print("data/esol_actual_vs_predicted.png")


if __name__ == "__main__":
    main()

