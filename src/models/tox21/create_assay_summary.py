
import pandas as pd

assays = [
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

# ROC-AUC and AP values from the three-seed evaluation
seed_results = {
    "NR-AR": [(0.7665, 0.2801), (0.7427, 0.2877), (0.7584, 0.2738)],
    "NR-AR-LBD": [(0.8204, 0.2510), (0.8328, 0.2598), (0.8256, 0.2727)],
    "NR-AhR": [(0.7969, 0.4192), (0.7968, 0.4142), (0.7936, 0.4142)],
    "NR-ER": [(0.6849, 0.2538), (0.6620, 0.2288), (0.6771, 0.2455)],
    "NR-ER-LBD": [(0.7565, 0.1858), (0.7066, 0.1530), (0.7102, 0.1228)],
    "NR-Aromatase": [(0.5946, 0.1379), (0.5945, 0.1361), (0.5890, 0.1385)],
    "NR-PPAR-gamma": [(0.5433, 0.0412), (0.4784, 0.0343), (0.5351, 0.0389)],
    "SR-ARE": [(0.6395, 0.2945), (0.5862, 0.2589), (0.6146, 0.2810)],
    "SR-ATAD5": [(0.7009, 0.1450), (0.7022, 0.1248), (0.7200, 0.1299)],
    "SR-HSE": [(0.6227, 0.1306), (0.5434, 0.0950), (0.6379, 0.1243)],
    "SR-MMP": [(0.7076, 0.4159), (0.7039, 0.3796), (0.6946, 0.3763)],
    "SR-p53": [(0.6460, 0.1559), (0.6362, 0.1479), (0.6398, 0.1412)]
}

agreement = pd.read_csv("data/tox21_gat_agreement.csv")

rows = []

for assay in assays:
    values = seed_results[assay]

    rows.append({
        "Assay": assay,
        "Mean_ROC_AUC": sum(x[0] for x in values) / 3,
        "Mean_AP": sum(x[1] for x in values) / 3,
        "Prediction_Std": agreement[
            f"{assay}_Prediction_Std"
        ].mean()
    })

summary = pd.DataFrame(rows)

summary.to_csv(
    "data/tox21_assay_reliability_summary.csv",
    index=False
)

print(summary.round(4).to_string(index=False))
print("\nSaved: data/tox21_assay_reliability_summary.csv")
