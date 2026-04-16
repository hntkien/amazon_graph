import argparse
from dataset import AmazonComputersDataset
from models import LinkPredictionEncoder, NodeClassifier, DotPredictor
from transforms import * 
from utils import compute_binary_cross_entropy

if __name__ == "__main__":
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

    if args.task == "node":
        graph = transforms(remove_isolated_nodes(graph))
        features = graph.ndata["feat"]
        model = NodeClassifier(
            input_dim=features.shape[1], 
            hidden_dim=args.hidden_dim, 
            output_dim=dataset.num_classes, 
            num_layers=args.num_layers, 
            dropout=args.dropout
        )
        logits = model(graph)
        print(f"Logits shape: {logits.shape}")
    elif args.task == "link":
        train_graph, val_graph, test_graph = create_inductive_node_splits(graph, train_ratio=0.7, val_ratio=0.1)
        # Split validation and test edges for proper evaluation 
        train_mp_g, train_target_g = split_edges_for_evaluation(train_graph, target_ratio=0.2)
        train_neg_g = construct_negative_graph(g=train_mp_g, k=1)
        encoder = LinkPredictionEncoder(
            input_dim=graph.ndata["feat"].shape[1], 
            hidden_dim=args.hidden_dim, 
            num_layers=args.num_layers, 
            dropout=args.dropout
        )
        predictor = DotPredictor()
        # Example forward pass
        h = encoder(train_mp_g, train_mp_g.ndata["feat"]) 
        pos_score = predictor(train_target_g, h)
        neg_score = predictor(train_neg_g, h)
        print(f"Positive scores shape: {pos_score.shape}, Negative scores shape: {neg_score.shape}")
        loss = compute_binary_cross_entropy(pos_score, neg_score)
        print(f"Example loss: {loss.item()}")
    else:
        raise ValueError(f"Unsupported task type: {args.task}")
        
