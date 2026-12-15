
import torch
import numpy as np
import pandas as pd
from torch_geometric.loader import DataLoader

from src.models.esol.gat_model import ESOLGAT

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load test data
test_graphs = torch.load(
    "data/esol_test.pt",
    map_location="cpu",
    weights_only=False
)

loader = DataLoader(test_graphs, batch_size=32, shuffle=False)

# Load model
model = ESOLGAT().to(device)
model.load_state_dict(
    torch.load(
        "models/esol_gat_conformal.pth",
        map_location=device,
        weights_only=True
    )
)
model.eval()

# Load calibration quantile
calibration = torch.load(
    "models/esol_conformal_calibration.pt",
    map_location="cpu",
    weights_only=True
)

q_hat = calibration["q_hat"]

actuals = []
predictions = []

with torch.no_grad():
    for batch in loader:
        batch = batch.to(device)

        pred = model(batch).view(-1)
        actual = batch.y.view(-1)

        predictions.extend(pred.cpu().numpy())
        actuals.extend(actual.cpu().numpy())

actuals = np.array(actuals)
predictions = np.array(predictions)

# Construct prediction intervals
lower = predictions - q_hat
upper = predictions + q_hat

# Calculate metrics
covered = (actuals >= lower) & (actuals <= upper)

coverage = covered.mean()
average_width = np.mean(upper - lower)
mae = np.mean(np.abs(actuals - predictions))

print("\n===== CONFORMAL TEST RESULTS =====")
print("Test molecules:", len(actuals))
print(f"Empirical coverage: {coverage:.4f} ({coverage*100:.2f}%)")
print(f"Target coverage: 90.00%")
print(f"Average interval width: {average_width:.4f}")
print(f"Test MAE: {mae:.4f}")

# Save predictions and intervals
results = pd.DataFrame({
    "Actual_LogS": actuals,
    "Predicted_LogS": predictions,
    "Lower_Bound": lower,
    "Upper_Bound": upper,
    "Covered": covered
})

results.to_csv(
    "data/esol_conformal_test_results.csv",
    index=False
)

print("\nSaved: data/esol_conformal_test_results.csv")
