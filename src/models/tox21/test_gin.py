
import torch
from torch_geometric.loader import DataLoader
from gin_model import Tox21GIN

# Load a few Tox21 training graphs
graphs = torch.load("data/tox21_train.pt", weights_only=False)

loader = DataLoader(graphs[:4], batch_size=4)

# Create the GIN model
model = Tox21GIN()

# Get one batch
batch = next(iter(loader))

# Generate predictions
model.eval()

with torch.no_grad():
    predictions = model(batch)

print("Tox21 GIN Model Test")
print("--------------------")
print("Input graphs:", batch.num_graphs)
print("Output shape:", predictions.shape)
print("Predictions:", predictions)
