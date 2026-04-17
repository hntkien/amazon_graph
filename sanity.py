import argparse
from dataset import AmazonComputersDataset
from models import GNNEncoder, LinearLayer, DotPredictor
from transforms import * 
from utils import compute_binary_cross_entropy, compute_bpr_loss

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Node Classification with GCN")
    parser.add_argument("--data_dir", type=str, default="./data", help="Directory to store the dataset.")
    parser.add_argument("--force_reload", action="store_true", help="Whether to force re-processing of the dataset.")
    parser.add_argument("--task", type=str, help="Task type (node classification or link prediction)")
    parser.add_argument("--hidden_dim", type=int, default=64, help="Hidden layer dimension")
    parser.add_argument("--num_layers", type=int, default=2, help="Number of GCN layers")
    parser.add_argument("--dropout", type=float, default=0.5, help="Dropout rate")
    parser.add_argument("--neg_k", type=int, default=4, help="Number of negatives per positive edge (link task only)")
    args = parser.parse_args()
    dataset = AmazonComputersDataset(
        root=args.data_dir, 
        task=args.task, 
        force_reload=args.force_reload
    )
    graph = dataset[0] 

    if args.task == "node":
        graph = transforms(remove_isolated_nodes(graph))
        features = graph.ndata["feat"]
        encoder = GNNEncoder(
            input_dim=features.shape[1], 
            hidden_dim=args.hidden_dim, 
            num_layers=args.num_layers, 
            dropout=args.dropout
        )
        predictor = LinearLayer(args.hidden_dim, dataset.num_classes)
        # Example forward pass
        logits = predictor(encoder(graph))
        print(f"Logits shape: {logits.shape}")
    elif args.task == "link":
        train_graph, val_graph, test_graph = create_inductive_node_splits(graph, train_ratio=0.7, val_ratio=0.1)
        train_mp_g, train_target_g, train_neg_g = transforms(train_graph, task="link", k=args.neg_k)
        encoder = GNNEncoder(
            input_dim=graph.ndata["feat"].shape[1], 
            hidden_dim=args.hidden_dim, 
            num_layers=args.num_layers, 
            dropout=args.dropout
        )
        predictor = DotPredictor()
        # Example forward pass
        h = encoder(train_mp_g) 
        pos_score = predictor(train_target_g, h)
        neg_score = predictor(train_neg_g, h)
        print(f"Positive scores shape: {pos_score.shape}, Negative scores shape: {neg_score.shape}")
        loss = compute_bpr_loss(pos_score, neg_score)
        print(f"Example loss: {loss.item()}")
    else:
        raise ValueError(f"Unsupported task type: {args.task}")
        
