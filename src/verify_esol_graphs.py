
import torch

# Load saved ESOL graphs
graphs = torch.load(
    "data/esol_graphs.pt",
    weights_only=False
)

print("ESOL graphs loaded successfully!")

print("Total graphs:", len(graphs))

# Inspect the first graph
print("\nFirst graph:")
print(graphs[0])

# Check feature dimensions
print("\nAtom feature shape:", graphs[0].x.shape)
print("Bond connection shape:", graphs[0].edge_index.shape)
print("Bond feature shape:", graphs[0].edge_attr.shape)
print("LogS target shape:", graphs[0].y.shape)

print("\nFirst graph LogS value:")
print(graphs[0].y)

