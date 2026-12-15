
import torch
import numpy as np
import pandas as pd
from torch_geometric.loader import DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.models.esol.gat_model import ESOLGAT


def evaluate_model(model_path, test_loader, device):
    model = ESOLGAT().to(device)
    model.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=True)
    )
    model.eval()

    actual = []
    predicted = []

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            outputs = model(batch).view(-1)

            actual.extend(batch.y.view(-1).cpu().numpy())
            predicted.extend(outputs.cpu().numpy())

    return np.array(actual), np.array(predicted)


def calculate_metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted)
    }


def main():
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

    actual, original_pred = evaluate_model(
        "models/esol_gat.pth", test_loader, device
    )

    _, weighted_pred = evaluate_model(
        "models/esol_gat_weighted.pth", test_loader, device
    )

    results = []

    for name, predictions in [
        ("Original GAT", original_pred),
        ("Weighted GAT", weighted_pred)
    ]:
        overall = calculate_metrics(actual, predictions)
        results.append({
            "Model": name,
            "Group": "Overall",
            "Count": len(actual),
            **overall
        })

        groups = [
            ("Low (LogS <= -5)", actual <= -5),
            ("Medium (-5 to -2)", (actual > -5) & (actual <= -2)),
            ("Higher (LogS > -2)", actual > -2)
        ]

        for group_name, mask in groups:
            if mask.sum() == 0:
                continue

            metrics = calculate_metrics(
                actual[mask], predictions[mask]
            )

            results.append({
                "Model": name,
                "Group": group_name,
                "Count": int(mask.sum()),
                **metrics
            })

    results_df = pd.DataFrame(results)

    print("\n===== ORIGINAL vs WEIGHTED GAT =====")
    print(results_df.to_string(index=False))

    results_df.to_csv(
        "data/esol_weighted_gat_comparison.csv",
        index=False
    )

    print("\nResults saved to data/esol_weighted_gat_comparison.csv")


if __name__ == "__main__":
    main()
