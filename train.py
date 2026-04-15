import os 
import dgl
import torch 
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim 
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