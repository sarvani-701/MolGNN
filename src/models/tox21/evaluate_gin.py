
import torch
import numpy as np
from torch_geometric.loader import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score
from gin_model import Tox21GIN

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load test dataset
test_graphs = torch.load("data/tox21_test.pt", weights_only=False)
test_loader = DataLoader(test_graphs, batch_size=32, shuffle=False)

# Load trained model
model = Tox21GIN().to(device)
model.load_state_dict(
    torch.load("models/tox21_gin.pth", map_location=device)
)
model.eval()

all_predictions = []
all_targets = []

# Generate predictions
with torch.no_grad():
    for batch in test_loader:
        batch = batch.to(device)

        predictions = torch.sigmoid(model(batch))
        targets = batch.y.view_as(predictions)

        all_predictions.append(predictions.cpu().numpy())
        all_targets.append(targets.cpu().numpy())

predictions = np.concatenate(all_predictions, axis=0)
targets = np.concatenate(all_targets, axis=0)

# Tox21 assay names
assays = [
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

print("\nTOX21 GIN TEST RESULTS")
print("----------------------")

for i, assay in enumerate(assays):

    # Ignore missing labels
    mask = ~np.isnan(targets[:, i])

    y_true = targets[mask, i]
    y_pred = predictions[mask, i]

    # Both classes must be present
    if len(np.unique(y_true)) < 2:
        print(f"{assay}: Metrics unavailable (only one class)")
        continue

    roc = roc_auc_score(y_true, y_pred)
    ap = average_precision_score(y_true, y_pred)

    roc_scores.append(roc)
    ap_scores.append(ap)

    print(
        f"{assay:18s} | "
        f"ROC-AUC: {roc:.4f} | "
        f"AP: {ap:.4f} | "
        f"Samples: {len(y_true)}"
    )

print("\nOVERALL PERFORMANCE")
print("--------------------")

print(f"Mean ROC-AUC: {np.mean(roc_scores):.4f}")
print(f"Mean AP:      {np.mean(ap_scores):.4f}")
