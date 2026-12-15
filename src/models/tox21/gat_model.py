
import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool


class Tox21GAT(torch.nn.Module):
    def __init__(self, input_dim=5, hidden_dim=64, heads=4, output_dim=12):
        super(Tox21GAT, self).__init__()

        self.conv1 = GATConv(
            input_dim, hidden_dim, heads=heads, concat=True
        )

        self.conv2 = GATConv(
            hidden_dim * heads, hidden_dim, heads=1, concat=False
        )

        self.fc = torch.nn.Linear(hidden_dim, output_dim)

    def forward(self, data):
        x = data.x
        edge_index = data.edge_index
        batch = data.batch

        x = self.conv1(x, edge_index)
        x = F.elu(x)

        x = self.conv2(x, edge_index)
        x = F.elu(x)

        x = global_mean_pool(x, batch)
        x = self.fc(x)

        return x
