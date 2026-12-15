import numpy as np
import pandas as pd
from itertools import combinations

# Load reliability results
df = pd.read_csv("data/esol_combined_reliability.csv")

# Calculate absolute prediction errors
df["Absolute_Error"] = (
    df["Actual_LogS"] - df["Mean_Predicted_LogS"]
).abs()

rng = np.random.default_rng(42)
N_BOOTSTRAP = 10000

# Bootstrap MAE confidence intervals
group_results = {}
print("\n===== BOOTSTRAP MAE CONFIDENCE INTERVALS =====")

for group, data in df.groupby("Reliability_Category"):
    errors = data["Absolute_Error"].to_numpy()
    n = len(errors)

    bootstrap_maes = np.array([
        rng.choice(errors, size=n, replace=True).mean()
        for _ in range(N_BOOTSTRAP)
    ])

    lower, upper = np.percentile(bootstrap_maes, [2.5, 97.5])

    group_results[group] = {
        "count": n,
        "mae": errors.mean(),
        "lower": lower,
        "upper": upper,
        "errors": errors
    }

    print(
        f"{group}: n={n}, "
        f"MAE={errors.mean():.4f}, "
        f"95% CI=[{lower:.4f}, {upper:.4f}]"
    )

# Pairwise differences in MAE
print("\n===== PAIRWISE MAE DIFFERENCES =====")

for group_a, group_b in combinations(group_results.keys(), 2):
    errors_a = group_results[group_a]["errors"]
    errors_b = group_results[group_b]["errors"]

    boot_a = np.array([
        rng.choice(errors_a, size=len(errors_a), replace=True).mean()
        for _ in range(N_BOOTSTRAP)
    ])

    boot_b = np.array([
        rng.choice(errors_b, size=len(errors_b), replace=True).mean()
        for _ in range(N_BOOTSTRAP)
    ])

    differences = boot_a - boot_b
    lower, upper = np.percentile(differences, [2.5, 97.5])

    print(f"\n{group_a} MINUS {group_b}")
    print(f"MAE difference: {group_results[group_a]['mae'] - group_results[group_b]['mae']:.4f}")
    print(f"95% CI: [{lower:.4f}, {upper:.4f}]")

    if lower > 0 or upper < 0:
        print("The confidence interval does not include zero.")
    else:
        print("The confidence interval includes zero.")