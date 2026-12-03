"""Phase 4 models: the five predictors the team plan asks for, on one footing.

  lr         logistic regression on the node's own features (no graph)
  sgc        Simple Graph Convolution: S^K X, then a linear classifier
  gcn        Graph Convolutional Network (symmetric neighbourhood averaging)
  sage       GraphSAGE (separate self and neighbour weights, mean aggregation)
  gat        Graph Attention Network (learned weights over neighbours)

All GNNs take two layers, hidden size 64, dropout 0.5, and read the same
input features X0 (one embedding block). They are transductive: the whole graph
is visible, but only TRAINING nodes' labels enter the loss. Validation and
test nodes' labels are never used until scoring. torch and torch_geometric are
imported lazily.
"""

from __future__ import annotations

ARCHITECTURES = ("lr", "sgc", "gcn", "sage", "gat")
#: Controls that are not part of the five-model grid: the no-graph twin of the GNNs
#: (same two layers, hidden size and dropout, but it never reads an edge).
CONTROLS = ("mlp", "lp")


def build_model(name: str, in_dim: int, hidden: int = 64, dropout: float = 0.5, heads: int = 4):
    import torch
    from torch import nn
    from torch_geometric.nn import GATConv, GCNConv, SAGEConv, SGConv

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.name = name
            self.dropout = dropout
            if name == "lr":
                self.lin = nn.Linear(in_dim, 1)
            elif name == "mlp":
                self.l1, self.l2 = nn.Linear(in_dim, hidden), nn.Linear(hidden, 1)
            elif name == "sgc":
                self.conv = SGConv(in_dim, 1, K=2, cached=True)
            elif name == "gcn":
                self.c1, self.c2 = GCNConv(in_dim, hidden), GCNConv(hidden, 1)
            elif name == "sage":
                self.c1, self.c2 = SAGEConv(in_dim, hidden), SAGEConv(hidden, 1)
            elif name == "gat":
                self.c1 = GATConv(in_dim, hidden // heads, heads=heads, dropout=dropout)
                self.c2 = GATConv(hidden, 1, heads=1, dropout=dropout)
            else:
                raise ValueError(f"unknown model {name!r}; choose from {ARCHITECTURES + CONTROLS}")

        def forward(self, x, edge_index):
            if self.name == "lr":
                return self.lin(x).squeeze(-1)
            if self.name == "mlp":
                x = torch.nn.functional.dropout(x, self.dropout, self.training)
                x = torch.relu(self.l1(x))
                x = torch.nn.functional.dropout(x, self.dropout, self.training)
                return self.l2(x).squeeze(-1)
            if self.name == "sgc":
                return self.conv(x, edge_index).squeeze(-1)
            x = torch.nn.functional.dropout(x, self.dropout, self.training)
            x = torch.relu(self.c1(x, edge_index))
            x = torch.nn.functional.dropout(x, self.dropout, self.training)
            return self.c2(x, edge_index).squeeze(-1)

    return Net()
