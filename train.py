import os 
import dgl
from pprint import pprint
import torch 
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim 
from collections import defaultdict
from tqdm import tqdm 
from typing import Tuple, Dict
from metrics import compute_metrics


def train_epoch(
        model: nn.Module, 
        graph: dgl.DGLGraph, 
        criterion: nn.Module, 
        optimizer: optim.Optimizer,
) -> Tuple[float, float]:
    """Train the model for one epoch.

    Args:
        model (nn.Module): The model to train.
        graph (dgl.DGLGraph): The input graph.
        criterion (nn.Module): The loss function.
        optimizer (optim.Optimizer): The optimizer for updating model parameters.

    Returns:
        Tuple[float, float]: A tuple containing the average training and validation for the epoch.
    """
    torch.cuda.empty_cache()
    model.train()
    optimizer.zero_grad() 
    train_mask = graph.ndata["train_mask"].to(torch.bool)
    val_mask = graph.ndata["val_mask"].to(torch.bool)
    logits = model(graph, graph.ndata['feat'])
    train_loss = criterion(
        logits[train_mask], 
        graph.ndata['label'][train_mask]
    )
    train_loss.backward()
    # Gradient clipping to prevent exploding gradients
    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    
    # Compute training metrics
    with torch.no_grad():
        val_loss = criterion(
            logits[val_mask], 
            graph.ndata['label'][val_mask]
        )
    
    return train_loss.item(), val_loss.item()

def get_preds(logits: torch.Tensor, task: str) -> torch.Tensor:
    """Get predicted class labels from logits.

    Args:
        logits (torch.Tensor): The output logits from the model.
        task (str): The type of task (e.g., "node").

    Returns:
        torch.Tensor: Predicted class labels.
    """
    if task == "node":
        return logits.argmax(dim=1)
    elif task == "link":
        return torch.sigmoid(logits) > 0.5  # binary link prediction
    else:
        raise ValueError(f"Unsupported task type: {task}")
    
@torch.no_grad()
def evaluate(
        model: nn.Module, 
        graph: dgl.DGLGraph,
        masks: torch.Tensor,
        task: str = "node"
) -> Dict[str, float]:
    """Evaluate the model on the validation set.

    Args:
        model (nn.Module): The model to evaluate.
        graph (dgl.DGLGraph): The input graph.
        masks (torch.Tensor): A tensor containing the train, validation, and test masks.
        task (str): The type of task (e.g., "node").

    Returns:
        dict: A dictionary containing the three evaluation metrics for each task.
    """
    model.eval()
    logits = model(graph, graph.ndata['feat'])

    if masks.dtype != torch.bool:
        masks = masks.bool()
    preds = get_preds(logits[masks], task)
    labels = graph.ndata['label'][masks]
    metrics = compute_metrics(preds, labels, task=task)
    
    return metrics

def train(
        model: nn.Module, 
        graph: dgl.DGLGraph, 
        criterion: nn.Module, 
        optimizer: optim.Optimizer, 
        scheduler: optim.lr_scheduler._LRScheduler,
        **kwargs
) -> Tuple[list, list, Dict[str, list], Dict[str, list]]:
    """Train the model for a specified number of epochs.

    Args:
        model (nn.Module): The model to train.
        graph (dgl.DGLGraph): The input graph.
        criterion (nn.Module): The loss function.
        optimizer (optim.Optimizer): The optimizer for updating model parameters.
        scheduler (optim.lr_scheduler._LRScheduler): Learning rate scheduler.

    Returns:
        Tuple[list, list, Dict[str, list], Dict[str, list]]: A tuple containing lists of training losses, validation losses, training metrics, and validation metrics for each epoch.
    """
    # Get Keyword Arguemnts
    epochs = kwargs.get("epochs", 100)
    task = kwargs.get("task", "node")
    ckpt_path = kwargs.get("ckpt_path", "./best_model.pth")
    target_metric = kwargs.get("target_metric", "accuracy")

    # Initialize tracking variables
    train_losses, val_losses = [], []
    train_metrics, val_metrics = defaultdict(list), defaultdict(list)
    best_metric = float('-inf')
    patience_counter = 0 

    iterator = tqdm(range(1, epochs + 1), desc="Training", leave=False)

    for epoch in iterator:
        train_loss, val_loss = train_epoch(model, graph, criterion, optimizer)
        scheduler.step()
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # Compute metrics on validation set
        train_metric = evaluate(model, graph, graph.ndata['train_mask'], task=task)
        val_metric = evaluate(model, graph, graph.ndata['val_mask'], task=task)

        for metric_name in train_metric:
            train_metrics[metric_name].append(train_metric[metric_name])
            val_metrics[metric_name].append(val_metric[metric_name])
        
        # Update best metric and implement early stopping 
        current_metric = val_metric.get(target_metric, 0)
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
            f"Val {target_metric}": f"{current_metric:.4f}"
        })

        # Early stopping check
        if patience_counter >= kwargs.get("patience", 10):
            print(f"Early stopping triggered at epoch {epoch}")
            break
    
    print(f"Best {target_metric}: {best_metric:.4f} at epoch {epoch+1-patience_counter}")

    return train_losses, val_losses, train_metrics, val_metrics

def test(
        model: nn.Module,
        graph: dgl.DGLGraph,
        task: str = "node"
) -> None:
    """Final Evaluation of the model on the test set.

    Args:
        model (nn.Module): The model to evaluate.
        graph (dgl.DGLGraph): The input graph.
        task (str, optional): The type of task (e.g., "node"). Defaults to "node".
    """
    test_metrics = evaluate(model, graph, graph.ndata['test_mask'], task=task)
    print("Test Metrics:")
    pprint(test_metrics)
