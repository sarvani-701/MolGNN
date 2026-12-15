
import pandas as pd
import torch
from molecule_graph import smiles_to_graph


# 1. Load the cleaned Tox21 dataset
df = pd.read_csv("data/tox21_cleaned.csv")

print("Dataset loaded successfully!")
print("Number of molecules:", len(df))


# 2. Define the 12 Tox21 assay columns
assay_columns = [
    "NR-AR",
    "NR-AR-LBD",
    "NR-AhR",
    "NR-ER",
    "NR-ER-LBD",
    "NR-Aromatase",
    "NR-PPAR-gamma",
    "SR-ARE",
    "SR-ATAD5",
    "SR-HSE",
    "SR-MMP",
    "SR-p53"
]


# 3. Convert SMILES into molecular graphs
graphs = []
invalid_count = 0

for _, row in df.iterrows():

    try:
        # Convert SMILES into a graph
        graph = smiles_to_graph(row["SMILES"])

        # Attach the 12 toxicity labels
        # Missing labels remain NaN
        labels = torch.tensor(
            row[assay_columns].to_numpy(dtype=float),
            dtype=torch.float
        )

        graph.y = labels

        # Store the graph
        graphs.append(graph)

    except Exception as error:
        invalid_count += 1
        print("Conversion failed:", row["SMILES"])
        print("Reason:", error)


# 4. Display conversion results
print("\nGraph conversion completed!")
print("Total molecules:", len(df))
print("Successfully converted:", len(graphs))
print("Failed conversions:", invalid_count)


# 5. Inspect the first molecular graph
if graphs:

    print("\nFirst molecular graph:")
    print(graphs[0])

    print("\nAtom features:")
    print(graphs[0].x)

    print("\nBond connections:")
    print(graphs[0].edge_index)

    print("\nBond features:")
    print(graphs[0].edge_attr)

    print("\nFirst graph toxicity labels:")
    print(graphs[0].y)

    print("\nNumber of toxicity labels:",
          graphs[0].y.shape[0])

# 6. Save molecular graphs
torch.save(
    graphs,
    "data/tox21_graphs.pt"
)

print("\nMolecular graphs saved successfully!")
print("Saved file: data/tox21_graphs.pt")