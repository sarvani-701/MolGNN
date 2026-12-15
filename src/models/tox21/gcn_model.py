
import torch
import torch.nn.functional as F

from torch_geometric.nn import GCNConv, global_mean_pool


class Tox21GCN(torch.nn.Module):

    def __init__(self, input_dim=5, hidden_dim=64, output_dim=12):
        super(Tox21GCN, self).__init__()

        # Graph convolution layers
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

        # Fully connected output layer
        self.fc = torch.nn.Linear(hidden_dim, output_dim)

    def forward(self, data):

        x = data.x
        edge_index = data.edge_index
        batch = data.batch

        # First graph convolution
        x = self.conv1(x, edge_index)
        x = F.relu(x)

        # Second graph convolution
        x = self.conv2(x, edge_index)
        x = F.relu(x)

        # Convert atom-level features to molecule-level features
        x = global_mean_pool(x, batch)

        # Predict 12 toxicity assay outputs
        x = self.fc(x)

        return x
