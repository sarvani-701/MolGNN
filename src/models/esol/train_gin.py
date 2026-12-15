
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
from gin_model import ESOLGIN

# Select device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Load training and validation graphs
train_graphs = torch.load("data/esol_train.pt", weights_only=False)
val_graphs = torch.load("data/esol_val.pt", weights_only=False)

train_loader = DataLoader(train_graphs, batch_size=32, shuffle=True)
val_loader = DataLoader(val_graphs, batch_size=32, shuffle=False)

# Create model
model = ESOLGIN().to(device)

# Loss function and optimizer
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Early stopping settings
best_val_loss = float("inf")
patience = 7
counter = 0
max_epochs = 100

# Training loop
for epoch in range(max_epochs):

    model.train()
    total_train_loss = 0

    for batch in train_loader:
        batch = batch.to(device)

        optimizer.zero_grad()

        predictions = model(batch)
        targets = batch.y.view(-1, 1)

        loss = criterion(predictions, targets)
        loss.backward()

        optimizer.step()

        total_train_loss += loss.item() * batch.num_graphs

    avg_train_loss = total_train_loss / len(train_graphs)

    # Validation
    model.eval()
    total_val_loss = 0

    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)

            predictions = model(batch)
            targets = batch.y.view(-1, 1)

            loss = criterion(predictions, targets)

            total_val_loss += loss.item() * batch.num_graphs

    avg_val_loss = total_val_loss / len(val_graphs)

    print(
        f"Epoch {epoch + 1:03d} | "
        f"Train Loss: {avg_train_loss:.4f} | "
        f"Val Loss: {avg_val_loss:.4f}"
    )

    # Save best model
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        counter = 0

        torch.save(model.state_dict(), "models/esol_gin.pth")

    else:
        counter += 1

    # Early stopping
    if counter >= patience:
        print("\nEarly stopping triggered.")
        break

print("\nTraining completed.")
print(f"Best Validation Loss: {best_val_loss:.4f}")
print("Best model saved to models/esol_gin.pth")
