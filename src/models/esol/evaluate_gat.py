
import torch
import numpy as np

from torch_geometric.loader import DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from gat_model import ESOLGAT


# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# Load test dataset
test_graphs = torch.load(
    "data/esol_test.pt",
    weights_only=False
)

test_loader = DataLoader(
    test_graphs,
    batch_size=32,
    shuffle=False
)


# Load trained GAT model
model = ESOLGAT().to(device)

model.load_state_dict(
    torch.load("models/esol_gat.pth", map_location=device)
)

model.eval()


# Collect predictions and actual values
all_predictions = []
all_targets = []

with torch.no_grad():

    for batch in test_loader:
        batch = batch.to(device)

        predictions = model(batch)
        targets = batch.y.view(-1, 1)

        all_predictions.extend(
            predictions.cpu().numpy().flatten()
        )

        all_targets.extend(
            targets.cpu().numpy().flatten()
        )


# Calculate metrics
mae = mean_absolute_error(all_targets, all_predictions)

mse = mean_squared_error(all_targets, all_predictions)
rmse = np.sqrt(mse)

r2 = r2_score(all_targets, all_predictions)


# Display results
print("\nESOL GAT Test Results")
print("---------------------")
print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R2:   {r2:.4f}")


# Display sample predictions
print("\nSample Predictions")
print("------------------")

for i in range(min(10, len(all_targets))):
    print(
        f"Actual LogS: {all_targets[i]:.3f} | "
        f"Predicted LogS: {all_predictions[i]:.3f}"
    )
