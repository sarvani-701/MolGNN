
import torch
from torch_geometric.loader import DataLoader

from gcn_model import ESOLGCN


# Load a few ESOL training graphs
graphs = torch.load(
    "data/esol_train.pt",
    weights_only=False
)

# Create a batch of 4 molecules
loader = DataLoader(graphs[:4], batch_size=4)

# Initialize the model
model = ESOLGCN()

# Test the model
for batch in loader:
    predictions = model(batch)

    print("Prediction shape:", predictions.shape)
    print("Predicted LogS values:")
    print(predictions)

    break
