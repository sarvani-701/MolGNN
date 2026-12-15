
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
from gin_model import Tox21GIN

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load datasets
train_graphs = torch.load("data/tox21_train.pt", weights_only=False)
val_graphs = torch.load("data/tox21_val.pt", weights_only=False)

train_loader = DataLoader(train_graphs, batch_size=32, shuffle=True)
val_loader = DataLoader(val_graphs, batch_size=32, shuffle=False)

# Calculate positive weights using training data only
all_train_labels = torch.stack([graph.y for graph in train_graphs])

pos_counts = torch.nansum(all_train_labels, dim=0)
neg_counts = torch.nansum(1 - all_train_labels, dim=0)

pos_weights = neg_counts / pos_counts
pos_weights = pos_weights.to(device)

# Model and optimizer
model = Tox21GIN().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weights,
    reduction="none"
)

# Training settings
max_epochs = 100
patience = 7
best_val_loss = float("inf")
epochs_without_improvement = 0

for epoch in range(max_epochs):

    # Training
    model.train()
    train_loss_total = 0
    train_valid_total = 0

    for batch in train_loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        predictions = model(batch)
        targets = batch.y.view_as(predictions)

        mask = ~torch.isnan(targets)

        if mask.sum() == 0:
            continue

        targets_clean = torch.nan_to_num(targets, nan=0.0)

        losses = criterion(predictions, targets_clean)
        loss = losses[mask].mean()

        loss.backward()
        optimizer.step()

        valid_count = mask.sum().item()
        train_loss_total += loss.item() * valid_count
        train_valid_total += valid_count

    train_loss = train_loss_total / train_valid_total

    # Validation
    model.eval()
    val_loss_total = 0
    val_valid_total = 0

    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)

            predictions = model(batch)
            targets = batch.y.view_as(predictions)

            mask = ~torch.isnan(targets)

            if mask.sum() == 0:
                continue

            targets_clean = torch.nan_to_num(targets, nan=0.0)

            losses = criterion(predictions, targets_clean)
            loss = losses[mask].mean()

            valid_count = mask.sum().item()
            val_loss_total += loss.item() * valid_count
            val_valid_total += valid_count

    val_loss = val_loss_total / val_valid_total

    print(
        f"Epoch {epoch + 1:03d} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f}"
    )

    # Early stopping
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        epochs_without_improvement = 0

        torch.save(model.state_dict(), "models/tox21_gin.pth")

        print("Best model saved!")

    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= patience:
        print("Early stopping triggered.")
        break

print("\nTraining completed.")
print(f"Best validation loss: {best_val_loss:.4f}")
