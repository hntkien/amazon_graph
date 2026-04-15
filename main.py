from collections import defaultdict
import os 
os.environ["DGLBACKEND"] = "pytorch"
import argparse
from pprint import pprint
import torch
import dgl
import numpy as np 
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm 
from models import NodeClassifier
from utils import *
from dataset import AmazonComputersDataset
from train import *

def train():
    pass 
def test(): 
    pass 

def main(args):
    # ========== Gloabl Setup ========== #
    set_random_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    splits = (0.24, 0.06, 0.7)  # Train, Validation, Test splits

    # ========== Load Dataset and Prepare Graph ========== #
    dataset = AmazonComputersDataset(
        root=args.data_dir,
        task=args.task, 
        split=splits,
        force_reload=args.force_reload
    )
    graph = dataset[0]
    graph = transforms(graph)
    graph = graph.to(device)

    # ========== Initialize Model, Loss Function, and Optimizer ========== #
    if args.task == "node":
        model = NodeClassifier(
            input_dim=graph.ndata['feat'].shape[1],
            hidden_dim=args.hidden_dim,
            output_dim=dataset.num_classes,
            num_layers=args.num_layers,
            dropout=args.dropout
        ).to(device)
        criterion = nn.CrossEntropyLoss()
    else:
        raise ValueError(f"Unsupported task type: {args.task}")

    optimizer = optim.AdamW(
        model.parameters(), 
        lr=args.lr, 
        weight_decay=args.weight_decay
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=args.epochs,
        eta_min=1e-5
    )

    # Log directory 
    plot_dir = os.path.join(args.output_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    # ========== Visualise the Node Embedding Before Training ========== #
    with torch.no_grad():
        model.eval()
        initial_logits = model(graph, graph.ndata['feat'])
        tsne(initial_logits, color=graph.ndata['label'].cpu().detach(), untrained=True, save_dir=plot_dir, plot=args.plot)

    # ========== Training Loop ========== #
    train_losses, val_losses = [], []
    train_metrics, val_metrics = defaultdict(list), defaultdict(list)
    best_metric = float('-inf')
    patience_counter = 0 
    ckpt_dir = os.path.join(args.output_dir, "ckpts")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"best_model_{args.task}.pth")

    iterator = tqdm(range(args.epochs), desc="Training", leave=False)

    for epoch in iterator:
        train_loss, val_loss = train_epoch(model, graph, criterion, optimizer)
        scheduler.step()
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # Compute metrics on validation set
        model.eval()
        train_metric = evaluate(model, graph, graph.ndata['train_mask'], task=args.task)
        val_metric = evaluate(model, graph, graph.ndata['val_mask'], task=args.task)

        # Append metrics to history
        for key in train_metric:
            train_metrics[key].append(train_metric[key])
            val_metrics[key].append(val_metric[key])

        # Update best metric and implement early stopping
        current_metric = val_metric.get(args.target_metric, 0)  
        if current_metric > best_metric:
            best_metric = current_metric
            patience_counter = 0 
            torch.save(model.state_dict(), ckpt_path)
        else:
            patience_counter += 1

        # Update progress bar description
        iterator.set_postfix({
            "Train Loss": f"{train_loss:.4f}",
            "Val Loss": f"{val_loss:.4f}",
            f"Val {args.target_metric}": f"{val_metric.get(args.target_metric, 0):.4f}"
        })

        # Early stopping check
        if patience_counter >= args.patience:
            print(f"Early stopping triggered at epoch {epoch+1}")
            break
    
    print(f"Best {args.target_metric}: {best_metric:.4f} at epoch {epoch+1-patience_counter}")

    # ========== Visulise the Training Progress ========== #
    visualize_progress(
        train_data=train_losses, 
        val_data=val_losses, 
        metric="Loss",
        save_dir=plot_dir, 
        plot=args.plot
    )
    for metric in train_metrics.keys():
        visualize_progress(
            train_data=train_metrics[metric],
            val_data=val_metrics[metric],
            metric=metric,
            save_dir=plot_dir,
            plot=args.plot
        )
    # ========== Load Best Model and Evaluate on Test Set ========== #
    model.load_state_dict(torch.load(ckpt_path, weights_only=True, map_location=device))
    # Visualise the node embedding after training
    with torch.no_grad():
        model.eval()
        final_logits = model(graph, graph.ndata['feat'])
        tsne(final_logits, color=graph.ndata['label'].cpu().detach(), untrained=False, save_dir=plot_dir, plot=args.plot)
    test_metric = evaluate(model, graph, graph.ndata['test_mask'], task=args.task)
    print("Test Metrics:")
    pprint(test_metric)

def argument_parser():
    parser = argparse.ArgumentParser(description="Training and Evaluation Script for Graph Neural Networks on Amazon Computers Dataset")
    parser.add_argument("--data_dir", type=str, default="./data", help="Directory to store the dataset.")
    parser.add_argument("--output_dir", type=str, default="./output", help="Directory to save outputs (models, plots).")
    parser.add_argument("--force_reload", action="store_true", help="Whether to force re-processing of the dataset.")
    parser.add_argument("--task", type=str, default="node", help="Task type (node classification or link prediction)")
    parser.add_argument("--hidden_dim", type=int, default=64, help="Hidden layer dimension")
    parser.add_argument("--num_layers", type=int, default=2, help="Number of GCN layers")
    parser.add_argument("--dropout", type=float, default=0.5, help="Dropout rate")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=5e-4, help="Weight decay for optimizer")
    parser.add_argument("--epochs", type=int, default=500, help="Number of training epochs")
    parser.add_argument("--patience", type=int, default=20, help="Patience for early stopping")
    parser.add_argument("--target_metric", type=str, default="accuracy", help="Metric to monitor for early stopping")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--plot", action="store_true", help="Whether to display plots during training.")
    return parser.parse_args()

if __name__ == "__main__":
    args = argument_parser()
    main(args)
