
import torch

# Load the saved Tox21 graphs
graphs = torch.load(
    "data/tox21_graphs.pt",
    weights_only=False
)

print("Tox21 graphs loaded successfully!")

print("Total graphs:", len(graphs))

# Inspect the first graph
print("\nFirst graph:")
print(graphs[0])

# Check feature dimensions
print("\nAtom feature shape:", graphs[0].x.shape)
print("Bond connection shape:", graphs[0].edge_index.shape)
print("Bond feature shape:", graphs[0].edge_attr.shape)
print("Toxicity label shape:", graphs[0].y.shape)

# Check missing labels
print("\nMissing toxicity labels:",
      torch.isnan(graphs[0].y).sum().item())
