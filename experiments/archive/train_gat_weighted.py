
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader

from src.models.esol.gat_model import ESOLGAT


def get_weight(target):
    if target <= -5:
        return 2.0
    elif target <= -2:
        return 1.0
    else:
        return 1.0


def main():

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    train_data = torch.load(
        "data/esol_train.pt",
        map_location="cpu",
        weights_only=False
    )

    val_data = torch.load(
        "data/esol_val.pt",
        map_location="cpu",
        weights_only=False
    )

    train_loader = DataLoader(
        train_data,
        batch_size=32,
        shuffle=True
    )

    val_loader = DataLoader(
        val_data,
        batch_size=32,
        shuffle=False
    )

    model = ESOLGAT().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    loss_function = nn.MSELoss(reduction="none")

    best_val_loss = float("inf")
    patience = 7
    counter = 0
    max_epochs = 100

    best_model_path = "models/esol_gat_weighted.pth"

    for epoch in range(max_epochs):

        model.train()
        train_loss = 0.0
        train_count = 0

        for batch in train_loader:

            batch = batch.to(device)

            optimizer.zero_grad()

            predictions = model(batch).view(-1)
            targets = batch.y.view(-1)

            weights = torch.tensor(
                [get_weight(y.item()) for y in targets],
                dtype=torch.float,
                device=device
            )

            losses = loss_function(predictions, targets)
            loss = (losses * weights).mean()

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(targets)
            train_count += len(targets)

        train_loss /= train_count

        model.eval()
        val_loss = 0.0
        val_count = 0

        with torch.no_grad():

            for batch in val_loader:

                batch = batch.to(device)

                predictions = model(batch).view(-1)
                targets = batch.y.view(-1)

                loss = loss_function(
                    predictions,
                    targets
                ).mean()

                val_loss += loss.item() * len(targets)
                val_count += len(targets)

        val_loss /= val_count

        print(
            f"Epoch {epoch + 1:03d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f}"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            counter = 0

            torch.save(
                model.state_dict(),
                best_model_path
            )

        else:

            counter += 1

        if counter >= patience:

            print("\nEarly stopping triggered.")
            break

    print("\nWeighted GAT training completed.")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Model saved to: {best_model_path}")


if __name__ == "__main__":
    main()
