
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader

from src.models.esol.gat_model import ESOLGAT

# Reproducibility
torch.manual_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Load training data ONLY
train_graphs = torch.load(
    "data/esol_train.pt",
    map_location="cpu",
    weights_only=False
)

train_loader = DataLoader(
    train_graphs,
    batch_size=32,
    shuffle=True
)

# Initialize fresh model
model = ESOLGAT().to(device)

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Fixed training schedule
epochs = 50

for epoch in range(epochs):
    model.train()
    total_loss = 0

    for batch in train_loader:
        batch = batch.to(device)

        optimizer.zero_grad()
        predictions = model(batch)
        targets = batch.y.view(-1, 1)

        loss = criterion(predictions, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)

    print(
        f"Epoch {epoch + 1:02d}/{epochs} | "
        f"Training Loss: {average_loss:.4f}"
    )

# Save separate conformal model
torch.save(
    model.state_dict(),
    "models/esol_gat_conformal.pth"
)

print("\nConformal-specific model training completed!")
print("Saved: models/esol_gat_conformal.pth")
