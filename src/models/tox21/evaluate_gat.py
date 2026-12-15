
import torch
import numpy as np
from torch_geometric.loader import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score
from gat_model import Tox21GAT

# Select device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Load test graphs
test_graphs = torch.load("data/tox21_test.pt", weights_only=False)
test_loader = DataLoader(test_graphs, batch_size=32, shuffle=False)

# Load trained model
model = Tox21GAT().to(device)
model.load_state_dict(
    torch.load("models/tox21_gat_tuned.pth", map_location=device)
)
model.eval()

all_predictions = []
all_targets = []

# Generate predictions
with torch.no_grad():
    for batch in test_loader:
        batch = batch.to(device)

        logits = model(batch)
        probabilities = torch.sigmoid(logits)

        targets = batch.y.view_as(probabilities)

        all_predictions.append(probabilities.cpu())
        all_targets.append(targets.cpu())

all_predictions = torch.cat(all_predictions).numpy()
all_targets = torch.cat(all_targets).numpy()

# Tox21 assay names
assay_names = [
    "NR-AR",
    "NR-AR-LBD",
    "NR-AhR",
    "NR-ER",
    "NR-ER-LBD",
    "NR-Aromatase",
    "NR-PPAR-gamma",
    "SR-ARE",
    "SR-ATAD5",
    "SR-HSE",
    "SR-MMP",
    "SR-p53"
]

roc_scores = []
ap_scores = []

print("\nTox21 GAT Test Results")
print("----------------------")

for i, assay in enumerate(assay_names):

    mask = ~np.isnan(all_targets[:, i])

    y_true = all_targets[mask, i]
    y_pred = all_predictions[mask, i]

    active = int(np.sum(y_true == 1))
    inactive = int(np.sum(y_true == 0))

    if len(np.unique(y_true)) < 2:
        roc = float("nan")
        ap = float("nan")
    else:
        roc = roc_auc_score(y_true, y_pred)
        ap = average_precision_score(y_true, y_pred)

        roc_scores.append(roc)
        ap_scores.append(ap)

    print(
        f"{assay:18s} | "
        f"ROC-AUC: {roc:.4f} | "
        f"AP: {ap:.4f} | "
        f"Valid: {len(y_true)} | "
        f"Active: {active} | "
        f"Inactive: {inactive}"
    )

print("\nOverall Results")
print("----------------")

print(f"Mean ROC-AUC: {np.mean(roc_scores):.4f}")
print(f"Mean AP:      {np.mean(ap_scores):.4f}")
