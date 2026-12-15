
import pandas as pd
import torch

from torch_geometric.data import Batch

from src.molecule_graph import smiles_to_graph
from src.models.tox21.predict_tox21 import ASSAYS
from src.models.tox21.gat_model import Tox21GAT


CHECKPOINTS = [
    "models/tox21_gat_seed_42.pth",
    "models/tox21_gat_seed_123.pth",
    "models/tox21_gat_seed_2025.pth"
]


def calculate_model_agreement(smiles):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    graph = smiles_to_graph(smiles)
    batch = Batch.from_data_list([graph]).to(device)

    predictions = []

    for checkpoint in CHECKPOINTS:

        model = Tox21GAT().to(device)

        model.load_state_dict(
            torch.load(
                checkpoint,
                map_location=device,
                weights_only=True
            )
        )

        model.eval()

        with torch.no_grad():
            logits = model(batch)
            probabilities = torch.sigmoid(logits)

        predictions.append(probabilities.cpu().squeeze(0))

    predictions = torch.stack(predictions)

    # Calculate sample standard deviation across models
    prediction_std = predictions.std(dim=0, unbiased=True)

    return prediction_std


def main():

    results = pd.read_csv(
        "data/modification_reliability.csv"
    )

    all_std = []

    for smiles in results["SMILES"]:

        std_values = calculate_model_agreement(smiles)

        all_std.append(std_values.tolist())

    std_df = pd.DataFrame(
        all_std,
        columns=[
            f"{assay}_Prediction_Std"
            for assay in ASSAYS
        ]
    )

    results = pd.concat(
        [results, std_df],
        axis=1
    )

    std_columns = [
        f"{assay}_Prediction_Std"
        for assay in ASSAYS
    ]

    results["Average_Prediction_Std"] = (
        results[std_columns].mean(axis=1)
    )

    # Exploratory agreement categories
    def classify_agreement(value):

        if value <= 0.05:
            return "High"

        elif value <= 0.10:
            return "Moderate"

        else:
            return "Low"

    results["Model_Agreement"] = (
        results["Average_Prediction_Std"]
        .apply(classify_agreement)
    )

    results.to_csv(
        "data/modification_reliability.csv",
        index=False
    )

    print("\nModel Agreement Results:")

    print(
        results[
            [
                "SMILES",
                "Average_Prediction_Std",
                "Model_Agreement"
            ]
        ].to_string(index=False)
    )

    print(
        "\nUpdated results saved to "
        "data/modification_reliability.csv"
    )


if __name__ == "__main__":
    main()
