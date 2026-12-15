
import os
import random
import numpy as np
import torch
import torch.nn.functional as F

from torch_geometric.loader import DataLoader
from gat_model import Tox21GAT


# -----------------------------
# Configuration
# -----------------------------

SEEDS = [42, 123, 2025]

BATCH_SIZE = 32
LEARNING_RATE = 0.001
MAX_EPOCHS = 200
PATIENCE = 15

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)


# -----------------------------
# Load datasets
# -----------------------------

train_graphs = torch.load(
    "data/tox21_train.pt",
    weights_only=False
)

val_graphs = torch.load(
    "data/tox21_val.pt",
    weights_only=False
)

train_loader = DataLoader(
    train_graphs,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_graphs,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# -----------------------------
# Calculate positive weights
# -----------------------------

all_targets = torch.stack(
    [graph.y.view(-1) for graph in train_graphs]
)

positive_counts = torch.nansum(all_targets, dim=0)

valid_counts = (~torch.isnan(all_targets)).sum(dim=0)

negative_counts = valid_counts - positive_counts

pos_weights = negative_counts / positive_counts.clamp(min=1)

pos_weights = pos_weights.to(DEVICE)

print("\nPositive-class weights:")
print(pos_weights)


# -----------------------------
# Loss calculation
# -----------------------------

def calculate_loss(predictions, targets):
    targets = targets.view_as(predictions)

    mask = ~torch.isnan(targets)

    clean_targets = torch.nan_to_num(
        targets,
        nan=0.0
    )

    losses = F.binary_cross_entropy_with_logits(
        predictions,
        clean_targets,
        pos_weight=pos_weights,
        reduction="none"
    )

    valid_loss = losses[mask].mean()

    return valid_loss, mask.sum().item()


# -----------------------------
# Train one seed
# -----------------------------

def train_one_seed(seed):

    print("\n" + "=" * 50)
    print(f"Training GAT with seed {seed}")
    print("=" * 50)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    generator = torch.Generator()
    generator.manual_seed(seed)

    seed_train_loader = DataLoader(
        train_graphs,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator
    )

    model = Tox21GAT().to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-5
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5,
        min_lr=1e-6
    )

    best_val_loss = float("inf")
    patience_counter = 0

    model_path = f"models/tox21_gat_seed_{seed}.pth"

    for epoch in range(1, MAX_EPOCHS + 1):

        # Training
        model.train()

        train_total_loss = 0
        train_total_count = 0

        for batch in seed_train_loader:

            batch = batch.to(DEVICE)

            optimizer.zero_grad()

            predictions = model(batch)

            loss, valid_count = calculate_loss(
                predictions,
                batch.y
            )

            if valid_count == 0:
                continue

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            train_total_loss += loss.item() * valid_count
            train_total_count += valid_count

        train_loss = (
            train_total_loss / train_total_count
        )

        # Validation
        model.eval()

        val_total_loss = 0
        val_total_count = 0

        with torch.no_grad():

            for batch in val_loader:

                batch = batch.to(DEVICE)

                predictions = model(batch)

                loss, valid_count = calculate_loss(
                    predictions,
                    batch.y
                )

                if valid_count == 0:
                    continue

                val_total_loss += loss.item() * valid_count
                val_total_count += valid_count

        val_loss = val_total_loss / val_total_count

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Seed {seed} | Epoch {epoch:03d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"LR: {current_lr:.6f}"
        )

        # Save best checkpoint
        if val_loss < best_val_loss:

            best_val_loss = val_loss
            patience_counter = 0

            torch.save(
                model.state_dict(),
                model_path
            )

            print("Best model saved!")

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:

            print("Early stopping triggered.")
            break

    print(f"\nSeed {seed} completed.")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Saved checkpoint: {model_path}")

    return best_val_loss


# -----------------------------
# Run all seeds
# -----------------------------

results = []

for seed in SEEDS:

    best_loss = train_one_seed(seed)

    results.append((seed, best_loss))


# -----------------------------
# Summary
# -----------------------------

print("\n" + "=" * 50)
print("MULTI-SEED TRAINING SUMMARY")
print("=" * 50)

for seed, loss in results:

    print(
        f"Seed {seed} | "
        f"Best Validation Loss: {loss:.4f}"
    )

print("\nAll training runs completed.")
    