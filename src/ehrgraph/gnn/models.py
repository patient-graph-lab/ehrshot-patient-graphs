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
#: Our proposed variant (extra credit, option A) and its two ablations; see `_tr_sage_layer`.
PROPOSED = ("trsage", "trsage_nogate", "trsage_nodecay")
#: Controls that are not part of the five-model grid: the no-graph twin of the GNNs
#: (same two layers, hidden size and dropout, but it never reads an edge).
CONTROLS = ("mlp", "lp")


def _tr_sage_layer(nn, torch, in_d: int, out_d: int, decay: bool, gate: bool):
    """One layer of the time-respecting, gated GraphSAGE (TR-SAGE).

    Messages flow only along the given directed links (earlier stay to later stay), so a stay never
    reads the record of a stay dated after it. Each message is down-weighted by how long ago its
    sender was, w = exp(-lambda * log(1 + gap)) with a learned lambda >= 0 (`decay`). The update is
    h' = W_s h + g * W_n mean_w(h_neighbours), where the gate g in (0, 1) is computed per stay from
    [h, mean] (`gate`), so the layer can switch its links off for stays where they do not help, the
    case our experiments found for most stays, instead of always averaging them in.
    """

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.ws, self.wn = nn.Linear(in_d, out_d), nn.Linear(in_d, out_d, bias=False)
            self.gate = nn.Linear(2 * in_d, 1) if gate else None
            self.raw_lam = nn.Parameter(torch.tensor(0.0)) if decay else None

        def forward(self, x, edge_index, gap, ew=None):
            src, dst = edge_index
            w = torch.ones(src.shape[0], device=x.device) if ew is None else ew
            if self.raw_lam is not None:
                lam = torch.nn.functional.softplus(self.raw_lam)
                w = w * torch.exp(-lam * torch.log1p(gap.clamp(min=0)))
            num = torch.zeros_like(x).index_add_(0, dst, x[src] * w[:, None])
            den = torch.zeros(x.shape[0], device=x.device).index_add_(0, dst, w).clamp(min=1e-6)
            agg = num / den[:, None]
            g = torch.sigmoid(self.gate(torch.cat([x, agg], dim=1))) if self.gate else 1.0
            return self.ws(x) + g * self.wn(agg)

    return Layer()


def build_model(
    name: str,
    in_dim: int,
    hidden: int = 64,
    dropout: float = 0.5,
    heads: int = 4,
    layers: int | None = None,
    aggr: str | None = None,
):
    """`layers` and `aggr` are only used by the ablations (sage/gcn depth, sage aggregator);
    left as None, every model is exactly the one used in the earlier runs."""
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
            elif name in ("sage", "gcn") and layers not in (None, 2):
                dims = [in_dim] + [hidden] * (layers - 1) + [1]
                make = (
                    (lambda a, b: SAGEConv(a, b, aggr=aggr or "mean"))
                    if name == "sage"
                    else GCNConv
                )
                self.convs = nn.ModuleList(
                    make(a, b) for a, b in zip(dims[:-1], dims[1:], strict=False)
                )
            elif name == "sage" and aggr not in (None, "mean"):
                self.c1, self.c2 = (
                    SAGEConv(in_dim, hidden, aggr=aggr),
                    SAGEConv(hidden, 1, aggr=aggr),
                )
            elif name == "sage":
                self.c1, self.c2 = SAGEConv(in_dim, hidden), SAGEConv(hidden, 1)
            elif name == "gcn":
                self.c1, self.c2 = GCNConv(in_dim, hidden), GCNConv(hidden, 1)
            elif name in PROPOSED:
                kw = {"decay": name != "trsage_nodecay", "gate": name != "trsage_nogate"}
                self.t1 = _tr_sage_layer(nn, torch, in_dim, hidden, **kw)
                self.t2 = _tr_sage_layer(nn, torch, hidden, 1, **kw)
            elif name == "gat":
                self.c1 = GATConv(in_dim, hidden // heads, heads=heads, dropout=dropout)
                self.c2 = GATConv(hidden, 1, heads=1, dropout=dropout)
            else:
                raise ValueError(f"unknown model {name!r}; choose from {ARCHITECTURES + CONTROLS}")

        def forward(self, x, edge_index, gap=None, ew=None):
            if self.name == "lr":
                return self.lin(x).squeeze(-1)
            if self.name == "mlp":
                x = torch.nn.functional.dropout(x, self.dropout, self.training)
                x = torch.relu(self.l1(x))
                x = torch.nn.functional.dropout(x, self.dropout, self.training)
                return self.l2(x).squeeze(-1)
            if self.name == "sgc":
                return self.conv(x, edge_index).squeeze(-1)
            if self.name in PROPOSED:
                x = torch.nn.functional.dropout(x, self.dropout, self.training)
                x = torch.relu(self.t1(x, edge_index, gap, ew))
                x = torch.nn.functional.dropout(x, self.dropout, self.training)
                return self.t2(x, edge_index, gap, ew).squeeze(-1)
            if hasattr(self, "convs"):
                for conv in self.convs[:-1]:
                    x = torch.nn.functional.dropout(x, self.dropout, self.training)
                    x = torch.relu(conv(x, edge_index))
                x = torch.nn.functional.dropout(x, self.dropout, self.training)
                return self.convs[-1](x, edge_index).squeeze(-1)
            kw = {"edge_weight": ew} if (ew is not None and self.name == "gcn") else {}
            x = torch.nn.functional.dropout(x, self.dropout, self.training)
            x = torch.relu(self.c1(x, edge_index, **kw))
            x = torch.nn.functional.dropout(x, self.dropout, self.training)
            return self.c2(x, edge_index, **kw).squeeze(-1)

    return Net()
