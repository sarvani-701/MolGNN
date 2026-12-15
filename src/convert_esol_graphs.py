
import pandas as pd
import torch
from molecule_graph import smiles_to_graph


# 1. Load the cleaned ESOL dataset
df = pd.read_csv("data/esol_cleaned.csv")

print("ESOL dataset loaded successfully!")
print("Number of molecules:", len(df))


# 2. Convert SMILES into molecular graphs
graphs = []
invalid_count = 0

for _, row in df.iterrows():

    try:
        # Convert SMILES into a graph
        graph = smiles_to_graph(row["SMILES"])

        # Attach the experimental LogS value
        graph.y = torch.tensor(
            [float(row["LogS"])],
            dtype=torch.float
        )

        graphs.append(graph)

    except Exception as error:
        invalid_count += 1
        print("Conversion failed:", row["SMILES"])
        print("Reason:", error)


# 3. Display conversion results
print("\nESOL graph conversion completed!")
print("Total molecules:", len(df))
print("Successfully converted:", len(graphs))
print("Failed conversions:", invalid_count)


# 4. Inspect the first graph
if graphs:

    print("\nFirst molecular graph:")
    print(graphs[0])

    print("\nAtom feature shape:", graphs[0].x.shape)
    print("Bond connection shape:", graphs[0].edge_index.shape)
    print("Bond feature shape:", graphs[0].edge_attr.shape)

    print("\nFirst graph LogS value:")
    print(graphs[0].y)


# 5. Save the molecular graphs
torch.save(
    graphs,
    "data/esol_graphs.pt"
)

print("\nESOL molecular graphs saved successfully!")
print("Saved file: data/esol_graphs.pt")
