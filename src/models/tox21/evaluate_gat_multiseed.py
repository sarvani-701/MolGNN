
import numpy as np
import torch
from torch_geometric.loader import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score

from src.models.tox21.gat_model import Tox21GAT


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

SEEDS = [42, 123, 2025]

ASSAYS = [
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

test_graphs = torch.load(
    "data/tox21_test.pt",
    map_location="cpu",
    weights_only=False
)

test_loader = DataLoader(
    test_graphs,
    batch_size=32,
    shuffle=False
)


def evaluate_model(seed):

    model_path = f"models/tox21_gat_seed_{seed}.pth"

    model = Tox21GAT().to(DEVICE)

    model.load_state_dict(
        torch.load(
            model_path,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    all_predictions = []
    all_targets = []

    with torch.no_grad():

        for batch in test_loader:

            batch = batch.to(DEVICE)

            logits = model(batch)

            probabilities = torch.sigmoid(logits)

            all_predictions.append(
                probabilities.cpu().numpy()
            )

            all_targets.append(
                batch.y.view_as(logits).cpu().numpy()
            )

    predictions = np.concatenate(all_predictions, axis=0)
    targets = np.concatenate(all_targets, axis=0)

    roc_scores = []
    ap_scores = []

    print(f"\nResults for seed {seed}")
    print("-" * 65)

    for i, assay in enumerate(ASSAYS):

        mask = ~np.isnan(targets[:, i])

        y_true = targets[mask, i]
        y_pred = predictions[mask, i]

        if len(np.unique(y_true)) < 2:
            roc = np.nan
        else:
            roc = roc_auc_score(y_true, y_pred)

        ap = average_precision_score(y_true, y_pred)

        roc_scores.append(roc)
        ap_scores.append(ap)

        print(
            f"{assay:18s} | "
            f"ROC-AUC: {roc:.4f} | "
            f"AP: {ap:.4f}"
        )

    mean_roc = np.nanmean(roc_scores)
    mean_ap = np.nanmean(ap_scores)

    print("-" * 65)
    print(f"Mean ROC-AUC: {mean_roc:.4f}")
    print(f"Mean AP:      {mean_ap:.4f}")

    return mean_roc, mean_ap


# Evaluate all seeds

results = []

for seed in SEEDS:

    roc, ap = evaluate_model(seed)

    results.append([seed, roc, ap])


# Final summary

results = np.array(results, dtype=float)

print("\n" + "=" * 65)
print("THREE-SEED FINAL SUMMARY")
print("=" * 65)

for row in results:

    print(
        f"Seed {int(row[0])} | "
        f"ROC-AUC: {row[1]:.4f} | "
        f"AP: {row[2]:.4f}"
    )

print("-" * 65)

print(
    f"Mean ROC-AUC: {np.mean(results[:, 1]):.4f} "
    f"+/- {np.std(results[:, 1], ddof=1):.4f}"
)

print(
    f"Mean AP:      {np.mean(results[:, 2]):.4f} "
    f"+/- {np.std(results[:, 2], ddof=1):.4f}"
)
