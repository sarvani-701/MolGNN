
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader

from gcn_model import Tox21GCN


# 1. Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# 2. Load datasets
train_graphs = torch.load(
    "data/tox21_train.pt", weights_only=False
)

val_graphs = torch.load(
    "data/tox21_val.pt", weights_only=False
)


# Calculate positive-class weights from training data

all_labels = torch.stack([graph.y for graph in train_graphs])

pos_counts = torch.nansum(all_labels, dim=0)
neg_counts = torch.sum(~torch.isnan(all_labels), dim=0) - pos_counts

pos_weights = neg_counts / pos_counts.clamp(min=1)

# Keep weights on the same device as the model
pos_weights = pos_weights.to(device)

print("Positive-class weights:")
print(pos_weights)


# 3. Create data loaders
train_loader = DataLoader(
    train_graphs, batch_size=32, shuffle=True
)

val_loader = DataLoader(
    val_graphs, batch_size=32, shuffle=False
)


# 4. Initialize model
model = Tox21GCN().to(device)

optimizer = torch.optim.Adam(
    model.parameters(), lr=0.001
)



# 5. Class-weighted masked binary cross-entropy loss

def masked_loss(predictions, targets, pos_weights):

    # Reshape labels to match model predictions
    targets = targets.view_as(predictions)

    # Ignore missing labels
    mask = ~torch.isnan(targets)

    if mask.sum() == 0:
        return None

    return nn.functional.binary_cross_entropy_with_logits(
        predictions[mask],
        targets[mask],
        pos_weight=pos_weights.expand_as(predictions)[mask]
    )



# 6. Training function
def train_one_epoch():

    model.train()
    total_loss = 0
    valid_batches = 0

    for batch in train_loader:

        batch = batch.to(device)

        optimizer.zero_grad()

        predictions = model(batch)

        loss = masked_loss(predictions, batch.y, pos_weights)

        if loss is None:
            continue

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        valid_batches += 1

    return total_loss / max(valid_batches, 1)


# 7. Validation function
def validate():

    model.eval()
    total_loss = 0
    valid_batches = 0

    with torch.no_grad():

        for batch in val_loader:

            batch = batch.to(device)

            predictions = model(batch)

            loss = masked_loss(predictions, batch.y, pos_weights)
            if loss is None:
                continue

            total_loss += loss.item()
            valid_batches += 1

    return total_loss / max(valid_batches, 1)


# 8. Training loop
epochs = 30

for epoch in range(epochs):

    train_loss = train_one_epoch()
    val_loss = validate()

    print(
        f"Epoch {epoch + 1:02d}/{epochs} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Validation Loss: {val_loss:.4f}"
    )


# 9. Save trained model
torch.save(
    model.state_dict(),
    "models/tox21_gcn_weighted.pth"
)

print("\nWeighted Tox21 GCN training completed!")
print("Model saved to models/tox21_gcn_weighted.pth")