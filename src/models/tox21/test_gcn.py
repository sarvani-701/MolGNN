
import torch
from torch_geometric.loader import DataLoader

from gcn_model import Tox21GCN


# 1. Load training graphs
graphs = torch.load(
    "data/tox21_train.pt",
    weights_only=False
)

# 2. Select a small batch
loader = DataLoader(graphs[:4], batch_size=4)

batch = next(iter(loader))

# 3. Initialize the model
model = Tox21GCN()

# 4. Run a forward pass
output = model(batch)

# 5. Display results
print("Input atom features:", batch.x.shape)
print("Input graph connections:", batch.edge_index.shape)
print("Model output shape:", output.shape)

print("\nModel output:")
print(output)

print("\nGCN test completed successfully!")
