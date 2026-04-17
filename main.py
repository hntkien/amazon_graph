from collections import defaultdict
import os 
os.environ["DGLBACKEND"] = "pytorch"
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from models import GNNEncoder, LinearLayer, DotPredictor, MLPPredictor
from utils import *
from transforms import *
from dataset import AmazonComputersDataset
from train import *

def main(args):
    # ========== Gloabl Setup ========== #
    set_random_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    splits = (0.24, 0.06, 0.7)  # Train, Validation, Test splits
    edge_splits = (0.7, 0.15, 0.15)

    # ========== Load Dataset and Prepare Graph ========== #
    dataset = AmazonComputersDataset(
        root=args.data_dir,
        task=args.task, 
        split=splits,
        force_reload=args.force_reload
    )
    graph = dataset[0]
    # graph = remove_isolated_nodes(graph)
    encoder = GNNEncoder(
        input_dim=graph.ndata['feat'].shape[1],
        hidden_dim=args.hidden_dim,
        layer=args.model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout
    ).to(device) 

    # ========== Initialize Model, Loss Function, and Optimizer ========== #
    if args.task == "node":
        graph = transforms(graph, task="node").to(device)
        predictor = LinearLayer(
            input_dim=args.hidden_dim, 
            output_dim=dataset.num_classes,
            num_layers=1
        ).to(device)
        criterion = nn.CrossEntropyLoss()

    elif args.task == "link":
        # Initialize link prediction model and loss function
        train_g, val_g, test_g = create_inductive_node_splits(
            g=graph, 
            train_ratio=edge_splits[0], 
            val_ratio=edge_splits[1]
        )
        if args.link_predictor == "mlp":
            predictor = MLPPredictor(
                hidden_dim=args.hidden_dim,
                dropout=args.dropout
            ).to(device)
        else:
            predictor = DotPredictor().to(device)
        criterion = compute_binary_cross_entropy
        # criterion = compute_bpr_loss
    else:
        raise ValueError(f"Unsupported task type: {args.task}")

    optimizer = optim.AdamW(
        list(encoder.parameters()) + list(predictor.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=args.epochs,
        eta_min=1e-5
    )

    # Log directory 
    plot_dir = os.path.join(args.output_dir, "plots", f"{args.model}")
    os.makedirs(plot_dir, exist_ok=True)

    # ========== Visualise the Node Embedding Before Training ========== #
    if args.task == "node":
        with torch.no_grad():
            encoder.eval()
            initial_logits = encoder(graph)
            tsne(initial_logits, color=graph.ndata['label'].cpu().detach(), untrained=True, save_dir=plot_dir, plot=args.plot)

    # ========== Training Loop ========== #
    ckpt_dir = os.path.join(args.output_dir, "ckpts", f"{args.model}")
    os.makedirs(ckpt_dir, exist_ok=True)
    encoder_ckpt_path = os.path.join(ckpt_dir, f"best_encoder_{args.task}_{args.model}.pth")
    predictor_ckpt_path = os.path.join(ckpt_dir, f"best_predictor_{args.task}_{args.model}.pth")
    ckpt_path = {
        "encoder": encoder_ckpt_path,
        "predictor": predictor_ckpt_path,
    }

    train_losses, val_losses, train_metrics, val_metrics = train(
        model=(encoder, predictor),
        graph=(train_g.to(device), val_g.to(device)) if args.task == "link" else graph.to(device),
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        epochs=args.epochs,
        task=args.task,
        ckpt_path=ckpt_path,
        target_metric=args.target_metric,
        patience=args.patience,
        neg_k=args.neg_k
    )

    # ========== Visulise the Training Progress ========== #
    visualize_progress(
        train_data=train_losses, 
        val_data=val_losses, 
        metric=f"Loss",
        task=args.task,
        save_dir=plot_dir, 
        plot=args.plot
    )
    for metric in train_metrics.keys():
        visualize_progress(
            train_data=train_metrics[metric],
            val_data=val_metrics[metric],
            metric=f"{metric}",
            task=args.task,
            save_dir=plot_dir,
            plot=args.plot
        )
    # ========== Load Best Model and Evaluate on Test Set ========== #
    encoder.load_state_dict(torch.load(ckpt_path["encoder"], weights_only=True, map_location=device))
    predictor.load_state_dict(torch.load(ckpt_path["predictor"], weights_only=True, map_location=device))
    # Visualise the node embedding after training
    if args.task == "node":
        with torch.no_grad():
            encoder.eval()
            final_logits = encoder(graph)
            tsne(final_logits, color=graph.ndata['label'].cpu().detach(), untrained=False, save_dir=plot_dir, plot=args.plot)
        test(encoder, predictor, graph, task=args.task)
    elif args.task == "link":
        test(
            encoder,
            predictor,
            test_g.to(device),
            task=args.task,
            neg_k=args.neg_k,
            eval_neg_multiplier=args.eval_neg_multiplier,
        )
    else:
        raise ValueError(f"Unsupported task type: {args.task}")

def argument_parser():
    parser = argparse.ArgumentParser(description="Training and Evaluation Script for Graph Neural Networks on Amazon Computers Dataset")
    parser.add_argument("--data_dir", type=str, default="./data", help="Directory to store the dataset.")
    parser.add_argument("--output_dir", type=str, default="./output", help="Directory to save outputs (models, plots).")
    parser.add_argument("--force_reload", action="store_true", help="Whether to force re-processing of the dataset.")
    parser.add_argument("--task", type=str, default="node", help="Task type (node classification or link prediction)")
    parser.add_argument("--model", type=str, default="gcn", choices=["gcn", "gat", "sage"], help="GNN model type (e.g., gcn, gat)")
    parser.add_argument("--hidden_dim", type=int, default=64, help="Hidden layer dimension")
    parser.add_argument("--num_layers", type=int, default=2, help="Number of GCN layers")
    parser.add_argument("--dropout", type=float, default=0.5, help="Dropout rate")
    parser.add_argument("--num_heads", type=int, default=4, help="Number of attention heads for GAT (ignored for GCN)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=5e-4, help="Weight decay for optimizer")
    parser.add_argument("--epochs", type=int, default=500, help="Number of training epochs")
    parser.add_argument("--patience", type=int, default=20, help="Patience for early stopping")
    parser.add_argument("--target_metric", type=str, default="accuracy", help="Metric to monitor for early stopping")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--plot", action="store_true", help="Whether to display plots during training.")
    parser.add_argument("--neg_k", type=int, default=4, help="Number of negatives per positive edge (link task only)")
    parser.add_argument("--eval_neg_multiplier", type=int, default=3, help="Multiplier for negatives at validation/test in link task")
    parser.add_argument(
        "--link_predictor",
        type=str,
        default="mlp",
        choices=["dot", "mlp"],
        help="Edge scoring function for link prediction"
    )
    return parser.parse_args()

if __name__ == "__main__":
    args = argument_parser()
    main(args)
