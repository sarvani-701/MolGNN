
import torch

from torch_geometric.data import Batch

from src.molecule_graph import smiles_to_graph
from src.models.tox21.gat_model import Tox21GAT


CHECKPOINTS = [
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


def predict_tox21(smiles):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    graph = smiles_to_graph(smiles)
    batch = Batch.from_data_list([graph]).to(device)

    all_predictions = []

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

        all_predictions.append(probabilities.cpu())

    # Average predictions across three models
    mean_predictions = torch.stack(
        all_predictions
    ).mean(dim=0)

    return mean_predictions.squeeze(0)


if __name__ == "__main__":

    test_smiles = "CC(=O)N"

    predictions = predict_tox21(test_smiles)

    print("Molecule:", test_smiles)
    print("\nTox21 Predictions:")

    for assay, probability in zip(ASSAYS, predictions):

        print(f"{assay}: {probability.item():.4f}")
