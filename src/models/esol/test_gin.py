
import torch
from torch_geometric.loader import DataLoader
from gin_model import ESOLGIN

# Load a few ESOL training graphs
graphs = torch.load("data/esol_train.pt", weights_only=False)

loader = DataLoader(graphs[:4], batch_size=4)

# Create the GIN model
model = ESOLGIN()

# Get one batch
batch = next(iter(loader))

# Make predictions
model.eval()

with torch.no_grad():
    predictions = model(batch)

print("GIN Model Test")
print("----------------")
print("Input graphs:", batch.num_graphs)
print("Output shape:", predictions.shape)
print("Predictions:", predictions)
