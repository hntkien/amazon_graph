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
        return F.relu(self.linear(feats)) 
    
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
        self.gcn_layers.append(GraphConv(input_dim, hidden_dim))
        if num_layers > 2:
            for _ in range(1, num_layers - 1):
                self.gcn_layers.append(GraphConv(hidden_dim, hidden_dim))
        # Output layer
        self.gcn_layers.append(GraphConv(hidden_dim, output_dim))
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
            h = layer(graph, h)
            if i != len(self.gcn_layers) - 1:  # No activation or dropout on the last layer
                h = F.relu(h)
                h = self.dropout(h)
        return h
    
class NodeClassifier(nn.Module):
    def __init__(
            self, 
            input_dim: int, 
            hidden_dim: int, 
            output_dim: int, 
            num_layers: int = 2, 
            dropout: float = 0.5
    ) -> None:
        """Node classification model that combines a feature projection layer with a GCN.

        Args:
            input_dim (int): Input feature dimension.
            hidden_dim (int): Hidden layer dimension.
            output_dim (int): Output feature dimension (number of classes).
            num_layers (int, optional): Number of GCN layers. Defaults to 2.
            dropout (float, optional): Dropout rate. Defaults to 0.5.
        """
        super().__init__()
        self.feature_projection = LinearLayer(input_dim, hidden_dim)
        self.gcn = GCN(
            input_dim=hidden_dim, 
            hidden_dim=hidden_dim, 
            output_dim=hidden_dim, 
            num_layers=num_layers, 
            dropout=dropout
        )
        self.classifier = nn.Linear(hidden_dim, output_dim)

    def forward(self, graph: dgl.DGLGraph, feats: torch.Tensor = None) -> torch.Tensor:
        """Forward pass for node classification.

        Args:
            graph (dgl.DGLGraph): Input graph with node features in 'feat'.
            feats (torch.Tensor, optional): Input features. Defaults to None. If None, uses graph.ndata['feat'].
        Returns:
            torch.Tensor: Logits for each class.
        """
        if feats is None:
            feats = graph.ndata['feat']
        feats = self.feature_projection(feats)
        logits = self.gcn(graph, feats)
        logits = self.classifier(logits)
        return logits
    
# Example usage:
if __name__ == "__main__":
    import argparse
    from dataset import AmazonComputersDataset
    from dgl.transforms import AddReverse
    parser = argparse.ArgumentParser(description="Node Classification with GCN")
    parser.add_argument("--data_dir", type=str, default="./data", help="Directory to store the dataset.")
    parser.add_argument("--force_reload", action="store_true", help="Whether to force re-processing of the dataset.")
    parser.add_argument("--task", type=str, help="Task type (node classification or link prediction)")
    parser.add_argument("--hidden_dim", type=int, default=64, help="Hidden layer dimension")
    parser.add_argument("--num_layers", type=int, default=2, help="Number of GCN layers")
    parser.add_argument("--dropout", type=float, default=0.5, help="Dropout rate")
    args = parser.parse_args()
    dataset = AmazonComputersDataset(
        root=args.data_dir, 
        task=args.task, 
        force_reload=args.force_reload
    )
    graph = dataset[0] 
    transform = AddReverse()
    graph = transform(graph).add_self_loop()
    features = graph.ndata["feat"]
    model = NodeClassifier(
        input_dim=graph.ndata["feat"].shape[1], 
        hidden_dim=args.hidden_dim, 
        output_dim=dataset.num_classes, 
        num_layers=args.num_layers, 
        dropout=args.dropout
    )
    logits = model(graph, features)
    print(f"Logits shape: {logits.shape}")
