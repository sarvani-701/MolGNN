
import torch

for name in ["train", "val", "test"]:
    path = f"data/esol_{name}_indices.pt"
    indices = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    print(f"\n{name.upper()} indices")
    print("Count:", len(indices))
    print("First 10:", indices[:10])
    print("Minimum:", min(indices))
    print("Maximum:", max(indices))
