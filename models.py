import os 
os.environ["DGLBACKEND"] = "pytorch"
import torch
import dgl 
from dgl.nn import GraphConv, GATConv
import torch.nn as nn 
import torch.nn.functional as F

class LinearLayer(nn.Module):
    def __init__(
            self, 
            input_dim: int,
            output_dim: int,
    ) -> None:
        """Feature Projection Layer. 

        Args:
            input_dim (int): Input feature dimension.
            output_dim (int): Output feature dimension.
        """
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        nn.init.xavier_uniform_(self.linear.weight)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        """Forward pass for feature processing.

        Args:
            feats (torch.Tensor): Input features.

        Returns:
            torch.Tensor: Processed features.
        """
        return self.linear(feats) 
    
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
        self.gcn_layers.append(GraphConv(input_dim, hidden_dim, allow_zero_in_degree=True))
        if num_layers > 2:
            for _ in range(1, num_layers - 1):
                self.gcn_layers.append(GraphConv(hidden_dim, hidden_dim, allow_zero_in_degree=True))
        # Output layer
        self.gcn_layers.append(GraphConv(hidden_dim, output_dim, allow_zero_in_degree=True))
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
    
class GNNEncoder(nn.Module):
    """
    A link predictor that uses a GCN to compute node embeddings and then applies a dot product for edge prediction.
    """
    def __init__(
            self, 
            input_dim: int, 
            hidden_dim: int, 
            num_layers: int = 2, 
            dropout: float = 0.5
    ) -> None:
        """Graph-based Link Predictor that combines a GCN for node embedding generation with a dot product predictor for link prediction.

        Args:
            input_dim (int): Input feature dimension.
            hidden_dim (int): Hidden layer dimension for the GCN.
            num_layers (int, optional): Number of GCN layers. Defaults to 2.
            dropout (float, optional): Dropout rate. Defaults to 0.5.
        """
        super().__init__()
        self.projection = LinearLayer(input_dim, hidden_dim)
        self.gcn = GCN(
            input_dim=hidden_dim, 
            hidden_dim=hidden_dim, 
            output_dim=hidden_dim, 
            num_layers=num_layers, 
            dropout=dropout
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, graph: dgl.DGLGraph) -> torch.Tensor:
        h = graph.ndata['feat']
        h = F.relu(self.projection(h))
        h = self.dropout(h)
        h = self.gcn(graph, h)
        return h

class DotPredictor(nn.Module):
    """
    An edge predictor utilising the dot product of incident node embedidngs.
    """
    def forward(self, graph: dgl.DGLGraph, h: torch.Tensor) -> torch.Tensor:
        with graph.local_scope():
            graph.ndata['h'] = h
            graph.apply_edges(dgl.function.u_dot_v('h', 'h', 'score'))
            return graph.edata['score'].squeeze()
        

    
