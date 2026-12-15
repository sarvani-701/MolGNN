
import torch
import numpy as np

from torch_geometric.loader import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score

from gcn_model import Tox21GCN


# 1. Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# 2. Load test dataset
test_graphs = torch.load(
    "data/tox21_test.pt",
    weights_only=False
)

test_loader = DataLoader(
    test_graphs,
    batch_size=32,
    shuffle=False
)


# 3. Load weighted model
model = Tox21GCN().to(device)

model.load_state_dict(
    torch.load(
        "models/tox21_gcn_weighted.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()


# 4. Generate predictions
all_predictions = []
all_targets = []

with torch.no_grad():

    for batch in test_loader:

        batch = batch.to(device)

        logits = model(batch)
        probabilities = torch.sigmoid(logits)

        targets = batch.y.view_as(logits)

        all_predictions.append(probabilities.cpu().numpy())
        all_targets.append(targets.cpu().numpy())


all_predictions = np.concatenate(all_predictions, axis=0)
all_targets = np.concatenate(all_targets, axis=0)


# 5. Evaluate each assay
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

print("\nWEIGHTED TOX21 GCN TEST RESULTS")
print("=" * 65)

for i, assay in enumerate(assay_names):

    targets = all_targets[:, i]
    predictions = all_predictions[:, i]

    mask = ~np.isnan(targets)

    targets = targets[mask]
    predictions = predictions[mask]

    total = len(targets)
    active = int(np.sum(targets == 1))
    inactive = int(np.sum(targets == 0))

    print(f"\n{assay}")
    print(f"Known labels: {total}")
    print(f"Active: {active}")
    print(f"Inactive: {inactive}")

    if len(np.unique(targets)) < 2:
        print("ROC-AUC: N/A")
        print("Average Precision: N/A")
        continue

    roc = roc_auc_score(targets, predictions)
    ap = average_precision_score(targets, predictions)

    roc_scores.append(roc)
    ap_scores.append(ap)

    print(f"ROC-AUC: {roc:.4f}")
    print(f"Average Precision: {ap:.4f}")


# 6. Macro averages
print("\n" + "=" * 65)

if roc_scores:
    print(f"Mean ROC-AUC: {np.mean(roc_scores):.4f}")

if ap_scores:
    print(f"Mean Average Precision: {np.mean(ap_scores):.4f}")

print("\nWeighted model evaluation completed!")
