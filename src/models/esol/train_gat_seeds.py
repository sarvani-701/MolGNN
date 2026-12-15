
import random
import numpy as np
import torch
import torch.nn as nn

from torch_geometric.loader import DataLoader
from src.models.esol.gat_model import ESOLGAT


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_model(seed, train_graphs, val_graphs, device):

    print(f"\n{'=' * 50}")
    print(f"TRAINING ESOL GAT - SEED {seed}")
    print(f"{'=' * 50}")

    set_seed(seed)

    train_loader = DataLoader(
        train_graphs, batch_size=32, shuffle=True
    )

    val_loader = DataLoader(
        val_graphs, batch_size=32, shuffle=False
    )

    model = ESOLGAT().to(device)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001
    )

    epochs = 100
    best_val_loss = float("inf")
    patience = 7
    epochs_without_improvement = 0

    checkpoint_path = f"models/esol_gat_seed_{seed}.pth"

    for epoch in range(epochs):

        model.train()
        train_loss = 0

        for batch in train_loader:
            batch = batch.to(device)

            optimizer.zero_grad()

            predictions = model(batch)
            targets = batch.y.view(-1, 1)

            loss = criterion(predictions, targets)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0

        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)

                predictions = model(batch)
                targets = batch.y.view(-1, 1)

                loss = criterion(predictions, targets)
                val_loss += loss.item()

        val_loss /= len(val_loader)

        print(
            f"Seed {seed} | "
            f"Epoch {epoch + 1:02d}/{epochs} | "
            f"Train: {train_loss:.4f} | "
            f"Validation: {val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0

            torch.save(model.state_dict(), checkpoint_path)

            print("Best model saved!")

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print("Early stopping triggered!")
            break

    print(f"Seed {seed} best validation loss: {best_val_loss:.4f}")
    print(f"Checkpoint: {checkpoint_path}")

    return best_val_loss


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    train_graphs = torch.load(
        "data/esol_train.pt", weights_only=False
    )

    val_graphs = torch.load(
        "data/esol_val.pt", weights_only=False
    )

    seeds = [42, 123, 2025]

    results = []

    for seed in seeds:
        best_loss = train_model(
            seed, train_graphs, val_graphs, device
        )

        results.append({
            "Seed": seed,
            "Best_Validation_Loss": best_loss
        })

    import pandas as pd

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        "data/esol_gat_seed_training_results.csv",
        index=False
    )

    print("\n===== THREE-SEED TRAINING RESULTS =====")
    print(results_df.to_string(index=False))

    print("\nResults saved to data/esol_gat_seed_training_results.csv")


if __name__ == "__main__":
    main()
