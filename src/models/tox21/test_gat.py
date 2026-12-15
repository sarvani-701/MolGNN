
import torch
from torch_geometric.loader import DataLoader
from gat_model import Tox21GAT

# Load four training graphs
graphs = torch.load("data/tox21_train.pt", weights_only=False)

loader = DataLoader(graphs[:4], batch_size=4)

# Create model
model = Tox21GAT()

# Get batch
batch = next(iter(loader))

# Test model
model.eval()

with torch.no_grad():
    predictions = model(batch)

print("Tox21 GAT V2 Test")
print("-----------------")
print("Input graphs:", batch.num_graphs)
print("Output shape:", predictions.shape)
print("Predictions:", predictions)
