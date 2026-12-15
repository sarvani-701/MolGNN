
import torch
import pandas as pd

graphs = torch.load(
    "data/esol_train.pt",
    map_location="cpu",
    weights_only=False
)

df = pd.read_csv("data/esol_cleaned.csv")

print("\n===== GRAPH INFORMATION =====")
print("Number of graphs:", len(graphs))
print("First graph:")
print(graphs[0])
print("Graph attributes:", graphs[0].keys())

print("\n===== CSV INFORMATION =====")
print("Columns:", df.columns.tolist())
print(df.head().to_string(index=False))
print("Number of rows:", len(df))
