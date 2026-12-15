
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski

df = pd.read_csv("data/esol_low_solubility_analysis.csv")

results = []

for _, row in df.iterrows():
    mol = Chem.MolFromSmiles(row["SMILES"])

    results.append({
        "SMILES": row["SMILES"],
        "Actual_LogS": row["Actual_LogS"],
        "Predicted_LogS": row["Predicted_LogS"],
        "Absolute_Error": row["Absolute_Error"],
        "Similarity": row["Max_Train_Similarity"],
        "Molecular_Weight": Descriptors.MolWt(mol),
        "LogP": Descriptors.MolLogP(mol),
        "TPSA": Descriptors.TPSA(mol),
        "HBD": Lipinski.NumHDonors(mol),
        "HBA": Lipinski.NumHAcceptors(mol),
        "Rotatable_Bonds": Lipinski.NumRotatableBonds(mol)
    })

result = pd.DataFrame(results)

print("\n===== MOLECULAR PROPERTY ANALYSIS =====")
print(result.describe().round(3).to_string())

print("\n===== LARGEST PREDICTION ERRORS =====")
print(
    result.sort_values("Absolute_Error", ascending=False)
    .head(10)
    .round(3)
    .to_string(index=False)
)

result.to_csv(
    "data/esol_low_solubility_properties.csv",
    index=False
)

print("\nSaved to data/esol_low_solubility_properties.csv")

