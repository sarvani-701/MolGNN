
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader

from gcn_model import ESOLGCN


# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# Load datasets
train_graphs = torch.load("data/esol_train.pt", weights_only=False)
val_graphs = torch.load("data/esol_val.pt", weights_only=False)

train_loader = DataLoader(train_graphs, batch_size=32, shuffle=True)
val_loader = DataLoader(val_graphs, batch_size=32, shuffle=False)


# Initialize model
model = ESOLGCN().to(device)

# Loss function and optimizer
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)


# Training loop
epochs = 100
best_val_loss = float("inf")
patience = 7
epochs_without_improvement = 0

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


    # Validation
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
        f"Epoch {epoch + 1:02d}/{epochs} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Validation Loss: {val_loss:.4f}"
    )

    # Check whether validation loss improved
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        epochs_without_improvement = 0

        torch.save(model.state_dict(), "models/esol_gcn.pth")

        print("Best model saved!")

    else:
        epochs_without_improvement += 1

    # Early stopping
    if epochs_without_improvement >= patience:
        print("\nEarly stopping triggered!")
        break



print("\nESOL GCN training completed!")
print(f"Best validation loss: {best_val_loss:.4f}")
print("Best model saved to models/esol_gcn.pth")