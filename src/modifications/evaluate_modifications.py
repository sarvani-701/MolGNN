
import pandas as pd

from src.modifications.molecule_generator import generate_modifications
from src.models.tox21.predict_tox21 import predict_tox21, ASSAYS
from src.models.esol.predict_esol import predict_esol


def evaluate_modifications(original_smiles):

    alternatives = generate_modifications(original_smiles)

    print("\nEvaluating original molecule:", original_smiles)

    # Original molecule predictions
    original_tox = predict_tox21(original_smiles)
    original_sol = predict_esol(original_smiles)

    results = []

    for smiles in alternatives:

        tox_predictions = predict_tox21(smiles)
        sol_prediction = predict_esol(smiles)

        row = {
            "SMILES": smiles,
            "Predicted_LogS": sol_prediction,
            "LogS_Change": sol_prediction - original_sol
        }

        for assay, probability in zip(ASSAYS, tox_predictions):
            row[assay] = probability.item()
            row[f"{assay}_Change"] = (
                probability.item() - original_tox[ASSAYS.index(assay)].item()
            )

        results.append(row)

    df = pd.DataFrame(results)

    # Solubility ranking: highest predicted LogS first
    print("\n========== SOLUBILITY RANKING ==========")

    solubility_ranking = df.sort_values(
        "Predicted_LogS", ascending=False
    )

    print(
        solubility_ranking[
            ["SMILES", "Predicted_LogS", "LogS_Change"]
        ].to_string(index=False)
    )

    # Separate ranking for each Tox21 assay
    for assay in ASSAYS:

        print(f"\n========== {assay} RANKING ==========")

        assay_ranking = df.sort_values(
            assay, ascending=True
        )

        print(
            assay_ranking[
                ["SMILES", assay, f"{assay}_Change"]
            ].to_string(index=False)
        )

    # Save complete results
    df.to_csv(
        "data/molecule_comparison_results.csv",
        index=False
    )

    print("\nResults saved to data/molecule_comparison_results.csv")


if __name__ == "__main__":

    test_smiles = "CCO"

    evaluate_modifications(test_smiles)
