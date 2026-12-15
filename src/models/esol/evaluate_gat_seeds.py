
import torch
import numpy as np
import pandas as pd

from torch_geometric.loader import DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.models.esol.gat_model import ESOLGAT


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

test_graphs = torch.load(
    "data/esol_test.pt", weights_only=False
)

test_loader = DataLoader(
    test_graphs, batch_size=32, shuffle=False
)

seeds = [42, 123, 2025]

all_predictions = []
results = []

targets = np.concatenate([
    batch.y.view(-1).numpy()
    for batch in test_loader
])

for seed in seeds:

    print(f"\nEvaluating seed {seed}...")

    model = ESOLGAT().to(device)

    model.load_state_dict(
        torch.load(
            f"models/esol_gat_seed_{seed}.pth",
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    predictions = []

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)

            output = model(batch)

            predictions.extend(
                output.view(-1).cpu().numpy()
            )

    predictions = np.array(predictions)

    mae = mean_absolute_error(targets, predictions)
    rmse = np.sqrt(mean_squared_error(targets, predictions))
    r2 = r2_score(targets, predictions)

    results.append({
        "Seed": seed,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    all_predictions.append(predictions)

    print(
        f"MAE: {mae:.4f} | "
        f"RMSE: {rmse:.4f} | "
        f"R2: {r2:.4f}"
    )


all_predictions = np.array(all_predictions)

mean_predictions = all_predictions.mean(axis=0)
prediction_std = all_predictions.std(axis=0)

results_df = pd.DataFrame(results)

results_df.to_csv(
    "data/esol_gat_three_seed_metrics.csv",
    index=False
)

prediction_df = pd.DataFrame({
    "Actual_LogS": targets,
    "Mean_Predicted_LogS": mean_predictions,
    "Prediction_Std": prediction_std
})

prediction_df.to_csv(
    "data/esol_gat_three_seed_predictions.csv",
    index=False
)

print("\n===== THREE-SEED TEST RESULTS =====")
print(results_df.to_string(index=False))

print("\n===== PREDICTION AGREEMENT =====")
print(f"Mean prediction standard deviation: {prediction_std.mean():.4f}")
print(f"Maximum prediction standard deviation: {prediction_std.max():.4f}")

print("\nFiles saved:")
print("data/esol_gat_three_seed_metrics.csv")
print("data/esol_gat_three_seed_predictions.csv")
