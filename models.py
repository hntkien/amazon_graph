import os 
os.environ["DGLBACKEND"] = "pytorch"
import torch
import dgl 
from dgl.nn.pytorch.conv import GraphConv, GATConv, SAGEConv
import torch.nn as nn 
import torch.nn.functional as F

class LinearLayer(nn.Module):
    def __init__(
            self, 
            input_dim: int,
            output_dim: int,
            num_layers: int = 2,
    ) -> None:
        """Feature Projection Layer. 

        Args:
            input_dim (int): Input feature dimension.
            output_dim (int): Output feature dimension.
        """
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(input_dim, output_dim))
        for _ in range(1, num_layers):
            self.layers.append(nn.Linear(output_dim, output_dim))

        # self.linear = nn.Linear(input_dim, output_dim)
        # nn.init.xavier_uniform_(self.linear.weight)
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight)
        # self.dropout = nn.Dropout(0.5)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        """Forward pass for feature processing.

        Args:
            feats (torch.Tensor): Input features.

        Returns:
            torch.Tensor: Processed features.
        """
        if len(self.layers) == 1:
            return self.layers[0](feats)
        else:
            for layer in self.layers[:-1]:
                feats = F.relu(layer(feats))
                # feats = self.dropout(feats)
            feats = self.layers[-1](feats)
            return feats

class GCN(nn.Module):
    def __init__(
            self, 
            input_dim: int, 
            hidden_dim: int, 
            output_dim: int, 
            num_layers: int = 2, 
            dropout: float = 0.5
    ) -> None:
        """Graph Convolutional Network (GCN) for node classification.

        Args:
            input_dim (int): Input feature dimension.
            hidden_dim (int): Hidden layer dimension.
            output_dim (int): Output feature dimension (number of classes).
            num_layers (int, optional): Number of GCN layers. Defaults to 2.
            dropout (float, optional): Dropout rate. Defaults to 0.5.
        """
        super().__init__()
        self.gcn_layers = nn.ModuleList()
        self.gcn_layers.append(GraphConv(
            in_feats=input_dim, 
            out_feats=hidden_dim, 
            bias=False,
            allow_zero_in_degree=True
        ))
        if num_layers > 2:
            for _ in range(1, num_layers - 1):
                self.gcn_layers.append(GraphConv(
                    in_feats=hidden_dim, 
                    out_feats=hidden_dim, 
                    bias=False,
                    allow_zero_in_degree=True
                ))
        # Output layer
        self.gcn_layers.append(GraphConv(
            in_feats=hidden_dim, 
            out_feats=output_dim, 
            bias=False,
            allow_zero_in_degree=True
        ))
        self.dropout = nn.Dropout(dropout)

    def forward(self, graph: dgl.DGLGraph, feats: torch.Tensor) -> torch.Tensor:
        """Forward pass for GCN.

        Args:
            graph (dgl.DGLGraph): Input graph.
            feats (torch.Tensor): Node features.
        Returns:
            torch.Tensor: Output logits for each node.
        """
        h = feats
        for i, layer in enumerate(self.gcn_layers):
            h_res = h  # Save the input for residual connection
            h = layer(graph, h)
            # h = F.relu(h + h_res)  # Residual connection
            # h = self.dropout(h)
            if i != len(self.gcn_layers) - 1:  # No activation or dropout on the last layer
                h = F.relu(h + h_res)  # Residual connection
                h = self.dropout(h)
        return h
    
class GAT(nn.Module):
    def __init__(
            self, 
            input_dim: int, 
            hidden_dim: int, 
            output_dim: int, 
            num_layers: int = 2, 
            num_heads: int = 4, 
            dropout: float = 0.5
    ) -> None:
        """Graph Attention Network (GAT).

        Args:
            input_dim (int): Input feature dimension.
            hidden_dim (int): Hidden layer dimension.
            output_dim (int): Output feature dimension (number of classes).
            num_layers (int, optional): Number of GAT layers. Defaults to 2.
            num_heads (int, optional): Number of attention heads. Defaults to 4.
            dropout (float, optional): Dropout rate. Defaults to 0.5.
        """
        super().__init__()
        self.gat_layers = nn.ModuleList()
        self.gat_layers.append(GATConv(
            in_feats=input_dim, 
            out_feats=hidden_dim // num_heads, 
            num_heads=num_heads, 
            allow_zero_in_degree=True, 
            residual=True,
            # bias=False, 
            # feat_drop=dropout,
            # attn_drop=dropout, 
            # activation=F.relu
        ))
        if num_layers > 2:
            for _ in range(1, num_layers - 1):
                self.gat_layers.append(GATConv(
                    in_feats=hidden_dim, 
                    out_feats=hidden_dim // num_heads, 
                    num_heads=num_heads, 
                    allow_zero_in_degree=True, 
                    residual=True, 
                    # bias=False, 
                    # feat_drop=dropout,
                    # attn_drop=dropout,
                    # activation=F.relu
                ))
        # Output layer: No reisudal, no activation, no dropout
        self.gat_layers.append(GATConv(
            in_feats=hidden_dim, 
            out_feats=output_dim // num_heads, 
            num_heads=num_heads, 
            allow_zero_in_degree=True, 
            residual=False,
        ))
        self.dropout = nn.Dropout(dropout)

    def forward(self, graph: dgl.DGLGraph, feats: torch.Tensor) -> torch.Tensor:
        """Forward pass for GAT.

        Args:
            graph (dgl.DGLGraph): Input graph.
            feats (torch.Tensor): Node features.
        Returns:
            torch.Tensor: Output logits for each node.
        """
        h = feats
        for i, layer in enumerate(self.gat_layers):
            h = layer(graph, h)
            if i != len(self.gat_layers) - 1:  # No activation or dropout on the last layer
                # Concatenate attention heads for the next layer
                h = h.flatten(1)
                h = F.relu(h)
                h = self.dropout(h)
            else:
                h = h.flatten(1)
            # h = h.flatten(1) # Flatten the multi-head output
        return h
    
class GraphSAGE(nn.Module):
    def __init__(
            self, 
            input_dim: int, 
            hidden_dim: int, 
            output_dim: int, 
            num_layers: int = 2, 
            dropout: float = 0.5
    ) -> None:
        """GraphSAGE Encoder.

        Args:
            input_dim (int): Input feature dimension.
            hidden_dim (int): Hidden layer dimension.
            output_dim (int): Output feature dimension (number of classes).
            num_layers (int, optional): Number of GraphSAGE layers. Defaults to 2.
            dropout (float, optional): Dropout rate. Defaults to 0.5.
        """
        super().__init__()
        self.sage_layers = nn.ModuleList()
        self.sage_layers.append(SAGEConv(
            in_feats=input_dim, 
            out_feats=hidden_dim, 
            feat_drop=dropout,
            # bias=False,
            activation=F.relu,
            aggregator_type='mean', 
        ))
        if num_layers > 2:
            for _ in range(1, num_layers - 1):
                self.sage_layers.append(SAGEConv(
                    in_feats=hidden_dim, 
                    out_feats=hidden_dim, 
                    feat_drop=dropout,
                    activation=F.relu,
                    # bias=False,
                    aggregator_type='mean', 
                ))
        # Output layer
        self.sage_layers.append(SAGEConv(
            in_feats=hidden_dim, 
            out_feats=output_dim, 
            # bias=False,
            aggregator_type='mean', 
        ))
        self.dropout = nn.Dropout(dropout)

    def forward(self, graph: dgl.DGLGraph, feats: torch.Tensor) -> torch.Tensor:
        """Forward pass for GraphSAGE.

        Args:
            graph (dgl.DGLGraph): Input graph.
            feats (torch.Tensor): Node features.
        Returns:
            torch.Tensor: Output logits for each node.
        """
        h = feats
        for i, layer in enumerate(self.sage_layers):
            h = layer(graph, h)
            # if i != len(self.sage_layers) - 1:  # No activation or dropout on the last layer
            #     h = F.relu(h)
            #     h = self.dropout(h)
        return h


class GNNEncoder(nn.Module):
    """
    A link predictor that uses a GCN to compute node embeddings and then applies a dot product for edge prediction.
    """
    def __init__(
            self, 
            input_dim: int, 
            hidden_dim: int, 
            layer: str = "gcn",
            num_layers: int = 2, 
            num_heads: int = 4,
            dropout: float = 0.5
    ) -> None:
        """Graph-based Link Predictor that combines a GCN for node embedding generation with a dot product predictor for link prediction.

        Args:
            input_dim (int): Input feature dimension.
            hidden_dim (int): Hidden layer dimension for the GCN.
            layer (str, optional): Type of GNN to use ("gcn" or "gat"). Defaults to "gcn".
            num_layers (int, optional): Number of GNN layers. Defaults to 2.
            num_heads (int, optional): Number of attention heads for GAT. Defaults to 4.
            dropout (float, optional): Dropout rate. Defaults to 0.5.
        """
        super().__init__()
        self.projection = LinearLayer(input_dim, hidden_dim, num_layers=1)
        if layer == "gcn":
            self.gnn = GCN(
                input_dim=hidden_dim, 
                hidden_dim=hidden_dim, 
                output_dim=hidden_dim, 
                num_layers=num_layers, 
                dropout=dropout
            )
        elif layer == "gat":
            self.gnn = GAT(
                input_dim=hidden_dim, 
                hidden_dim=hidden_dim, 
                output_dim=hidden_dim, 
                num_layers=num_layers, 
                dropout=dropout,
                num_heads=num_heads
            )
        elif layer == "sage":
            self.gnn = GraphSAGE(
                input_dim=hidden_dim, 
                hidden_dim=hidden_dim, 
                output_dim=hidden_dim, 
                num_layers=num_layers, 
                dropout=dropout
            )
        else:
            raise ValueError(f"Unsupported GNN layer type: {layer}")
        self.dropout = nn.Dropout(dropout)

    def forward(self, graph: dgl.DGLGraph) -> torch.Tensor:
        h = graph.ndata['feat']
        h = F.relu(self.projection(h))
        h = self.dropout(h)
        h = self.gnn(graph, h)
        return h

class DotPredictor(nn.Module):
    """
    An edge predictor utilising the dot product of incident node embedidngs.
    """
    def forward(self, graph: dgl.DGLGraph, h: torch.Tensor) -> torch.Tensor:
        h = F.normalize(h, p=2, dim=1)
        with graph.local_scope():
            graph.ndata['h'] = h
            graph.apply_edges(dgl.function.u_dot_v('h', 'h', 'score'))
            return graph.edata['score'].squeeze()

class MLPPredictor(nn.Module):
    """An edge scorer that uses an MLP on pairwise node embeddings."""
    def __init__(self, hidden_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim*4, hidden_dim),
            nn.ReLU(),
            # nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, graph: dgl.DGLGraph, h: torch.Tensor) -> torch.Tensor:
        h = F.normalize(h, p=2, dim=1)
        with graph.local_scope():
            graph.ndata['h'] = h

            def apply_mlp(edges):
                h_u = edges.src['h']
                h_v = edges.dst['h']
                features = torch.cat(
                    [h_u, h_v, torch.abs(h_u - h_v), h_u * h_v],
                    dim=1
                )
                score = self.mlp(features).squeeze(1)
                return {'score': score}

            graph.apply_edges(apply_mlp)
            return graph.edata['score'].squeeze()

    

