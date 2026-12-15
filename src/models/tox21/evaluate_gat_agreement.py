
import torch
import pandas as pd
import numpy as np

from torch_geometric.loader import DataLoader

from src.models.tox21.gat_model import Tox21GAT


# Configuration
DEVICE = torch.device("cpu")
BATCH_SIZE = 32

TEST_PATH = "data/tox21_test.pt"

MODEL_PATHS = [
    "models/tox21_gat_seed_42.pth",
    "models/tox21_gat_seed_123.pth",
    "models/tox21_gat_seed_2025.pth"
]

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


def load_test_data():
    test_data = torch.load(
        TEST_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    return DataLoader(
        test_data,
        batch_size=BATCH_SIZE,
        shuffle=False
    )


def get_predictions(model_path, test_loader):

    model = Tox21GAT().to(DEVICE)

    checkpoint = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint)
    model.eval()

    predictions = []

    with torch.no_grad():

        for batch in test_loader:

            batch = batch.to(DEVICE)

            logits = model(batch)

            probabilities = torch.sigmoid(logits)

            predictions.append(
                probabilities.cpu().numpy()
            )

    return np.concatenate(predictions, axis=0)


if __name__ == "__main__":

    test_loader = load_test_data()

    all_predictions = []

    for model_path in MODEL_PATHS:

        print(f"\nEvaluating: {model_path}")

        predictions = get_predictions(
            model_path,
            test_loader
        )

        all_predictions.append(predictions)

    # Shape: (3 models, 805 molecules, 12 assays)
    all_predictions = np.stack(all_predictions, axis=0)

    # Calculate mean and standard deviation
    mean_predictions = np.mean(
        all_predictions,
        axis=0
    )

    std_predictions = np.std(
        all_predictions,
        axis=0,
        ddof=1
    )

    # Save molecule-level results
    results = pd.DataFrame({
        "Molecule_Index": range(len(mean_predictions))
    })

    for i, assay in enumerate(ASSAYS):

        results[f"{assay}_Mean_Probability"] = (
            mean_predictions[:, i]
        )

        results[f"{assay}_Prediction_Std"] = (
            std_predictions[:, i]
        )

    results.to_csv(
        "data/tox21_gat_agreement.csv",
        index=False
    )

    # Display average prediction variation per assay
    print("\nAverage Prediction Standard Deviation:")
    print("---------------------------------------")

    for i, assay in enumerate(ASSAYS):

        average_std = np.mean(std_predictions[:, i])

        print(f"{assay}: {average_std:.4f}")

    print("\nTotal test molecules:", len(mean_predictions))

    print(
        "\nResults saved to data/tox21_gat_agreement.csv"
    )
