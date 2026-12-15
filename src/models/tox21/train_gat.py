
import random
import numpy as np
import torch
import torch.nn.functional as F

from torch_geometric.loader import DataLoader
from gat_model import Tox21GAT


# ==========================================
# 1. Reproducibility
# ==========================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ==========================================
# 2. Device
# ==========================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# ==========================================
# 3. Load datasets
# ==========================================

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
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    val_graphs,
    batch_size=32,
    shuffle=False
)


# ==========================================
# 4. Calculate positive-class weights
# ==========================================

all_labels = torch.stack([graph.y for graph in train_graphs])

pos_counts = torch.nansum(all_labels, dim=0)

valid_counts = torch.sum(
    ~torch.isnan(all_labels),
    dim=0
)

neg_counts = valid_counts - pos_counts

pos_weights = neg_counts / pos_counts.clamp(min=1)

pos_weights = pos_weights.to(device)

print("\nPositive-class weights:")
print(pos_weights)


# ==========================================
# 5. Create model and optimizer
# ==========================================

model = Tox21GAT().to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=1e-5
)


# ==========================================
# 6. Learning-rate scheduler
# ==========================================

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=5,
    min_lr=1e-6
)


# ==========================================
# 7. Training settings
# ==========================================

max_epochs = 200
patience = 15

best_val_loss = float("inf")
counter = 0

best_model_path = "models/tox21_gat_tuned.pth"


# ==========================================
# 8. Masked weighted BCE loss
# ==========================================

def masked_loss(predictions, targets):

    targets = targets.view_as(predictions)

    mask = ~torch.isnan(targets)

    if mask.sum() == 0:
        return None, 0

    targets_clean = torch.nan_to_num(
        targets,
        nan=0.0
    )

    losses = F.binary_cross_entropy_with_logits(
        predictions,
        targets_clean,
        pos_weight=pos_weights,
        reduction="none"
    )

    loss = losses[mask].mean()

    return loss, mask.sum().item()


# ==========================================
# 9. Training loop
# ==========================================

for epoch in range(max_epochs):

    # --------------------------
    # Training
    # --------------------------

    model.train()

    train_loss_total = 0.0
    train_valid_total = 0

    for batch in train_loader:

        batch = batch.to(device)

        optimizer.zero_grad()

        predictions = model(batch)

        loss, valid_count = masked_loss(
            predictions,
            batch.y
        )

        if loss is None:
            continue

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        train_loss_total += loss.item() * valid_count
        train_valid_total += valid_count

    avg_train_loss = (
        train_loss_total / train_valid_total
        if train_valid_total > 0
        else float("nan")
    )


    # --------------------------
    # Validation
    # --------------------------

    model.eval()

    val_loss_total = 0.0
    val_valid_total = 0

    with torch.no_grad():

        for batch in val_loader:

            batch = batch.to(device)

            predictions = model(batch)

            loss, valid_count = masked_loss(
                predictions,
                batch.y
            )

            if loss is None:
                continue

            val_loss_total += loss.item() * valid_count
            val_valid_total += valid_count

    avg_val_loss = (
        val_loss_total / val_valid_total
        if val_valid_total > 0
        else float("nan")
    )

    if not np.isfinite(avg_val_loss):
        raise RuntimeError("Validation loss is not finite.")

    # Update learning rate
    scheduler.step(avg_val_loss)

    current_lr = optimizer.param_groups[0]["lr"]

    print(
        f"Epoch {epoch + 1:03d} | "
        f"Train Loss: {avg_train_loss:.4f} | "
        f"Val Loss: {avg_val_loss:.4f} | "
        f"LR: {current_lr:.6f}"
    )


    # --------------------------
    # Save best model
    # --------------------------

    if avg_val_loss < best_val_loss:

        best_val_loss = avg_val_loss
        counter = 0

        torch.save(
            model.state_dict(),
            best_model_path
        )

        print("Best model saved!")

    else:

        counter += 1


    # --------------------------
    # Early stopping
    # --------------------------

    if counter >= patience:

        print("\nEarly stopping triggered.")
        break


# ==========================================
# 10. Training summary
# ==========================================

print("\nTraining completed.")

print(
    f"Best validation loss: {best_val_loss:.4f}"
)

print(
    f"Best model saved to: {best_model_path}"
)
