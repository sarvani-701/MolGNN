
import torch
import torch.nn.functional as F

from torch_geometric.nn import GATConv, global_mean_pool


class ESOLGAT(torch.nn.Module):

    def __init__(self, input_dim=5, hidden_dim=64, heads=4):
        super(ESOLGAT, self).__init__()

        # First attention layer
        self.conv1 = GATConv(
            input_dim,
            hidden_dim,
            heads=heads,
            concat=True
        )

        # Second attention layer
        self.conv2 = GATConv(
            hidden_dim * heads,
            hidden_dim,
            heads=1,
            concat=False
        )

        # Regression output layer
        self.fc = torch.nn.Linear(hidden_dim, 1)

    def forward(self, data):

        x = data.x
        edge_index = data.edge_index
        batch = data.batch

        # First graph attention layer
        x = self.conv1(x, edge_index)
        x = F.elu(x)

        # Second graph attention layer
        x = self.conv2(x, edge_index)
        x = F.elu(x)

        # Molecular-level representation
        x = global_mean_pool(x, batch)

        # Predict LogS
        x = self.fc(x)

        return x
