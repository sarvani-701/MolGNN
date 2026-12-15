
import torch

from torch_geometric.data import Batch

from src.molecule_graph import smiles_to_graph
from src.models.esol.gat_model import ESOLGAT


def predict_esol(smiles):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load trained model
    model = ESOLGAT().to(device)

    model.load_state_dict(
        torch.load(
            "models/esol_gat.pth",
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    # Convert SMILES into molecular graph
    graph = smiles_to_graph(smiles)

    # Add batch information
    batch = Batch.from_data_list([graph]).to(device)

    # Predict solubility
    with torch.no_grad():
        prediction = model(batch)

    return prediction.item()


if __name__ == "__main__":

    test_smiles = "CC(=O)N"

    predicted_logS = predict_esol(test_smiles)

    print("Molecule:", test_smiles)
    print("Predicted LogS:", round(predicted_logS, 4))
