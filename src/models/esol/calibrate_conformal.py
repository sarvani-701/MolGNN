
import torch
import numpy as np
from torch_geometric.loader import DataLoader

from src.models.esol.gat_model import ESOLGAT

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load calibration data
calibration_graphs = torch.load(
    "data/esol_val.pt",
    map_location="cpu",
    weights_only=False
)

loader = DataLoader(
    calibration_graphs,
    batch_size=32,
    shuffle=False
)

# Load conformal model
model = ESOLGAT().to(device)
model.load_state_dict(
    torch.load(
        "models/esol_gat_conformal.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()

residuals = []

with torch.no_grad():
    for batch in loader:
        batch = batch.to(device)

        predictions = model(batch).view(-1)
        actual = batch.y.view(-1)

        errors = torch.abs(predictions - actual)
        residuals.extend(errors.cpu().numpy())

residuals = np.array(residuals)

# Calculate 90% conformal quantile
n = len(residuals)
alpha = 0.10

quantile_level = np.ceil((n + 1) * (1 - alpha)) / n
quantile_level = min(quantile_level, 1.0)

q_hat = np.quantile(
    residuals,
    quantile_level,
    method="higher"
)

print("\n===== CONFORMAL CALIBRATION =====")
print("Calibration molecules:", n)
print(f"Mean absolute residual: {residuals.mean():.4f}")
print(f"90% conformal quantile: {q_hat:.4f}")

torch.save(
    {
        "q_hat": float(q_hat),
        "alpha": alpha,
        "calibration_size": n
    },
    "models/esol_conformal_calibration.pt"
)

print("\nCalibration saved successfully!")
