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
from transforms import transforms

def train_epoch_node(
        encoder: nn.Module, 
        predictor: nn.Module, 
        graph: dgl.DGLGraph, 
        criterion: nn.Module, 
        optimizer: optim.Optimizer,
) -> Tuple[float, float]:
    """Train the model for one epoch.

    Args:
        encoder (nn.Module): The encoder module.
        predictor (nn.Module): The predictor module.
        graph (dgl.DGLGraph): The input graph.
        criterion (nn.Module): The loss function.
        optimizer (optim.Optimizer): The optimizer for updating model parameters.

    Returns:
        Tuple[float, float]: A tuple containing the average training and validation for the epoch.
    """
    torch.cuda.empty_cache()
    encoder.train()
    predictor.train()
    optimizer.zero_grad() 
    train_mask = graph.ndata["train_mask"].to(torch.bool)
    val_mask = graph.ndata["val_mask"].to(torch.bool)
    logits = predictor(encoder(graph))
    train_loss = criterion(
        logits[train_mask], 
        graph.ndata['label'][train_mask]
    )
    train_loss.backward()
    # Gradient clipping to prevent exploding gradients
    nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(predictor.parameters()), max_norm=1.0)
    optimizer.step()
    
    # Compute training metrics
    with torch.no_grad():
        val_loss = criterion(
            logits[val_mask], 
            graph.ndata['label'][val_mask]
        )
    
    return train_loss.item(), val_loss.item()

def get_task_outputs(logits: torch.Tensor, task: str) -> torch.Tensor:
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
        return torch.sigmoid(logits)
    else:
        raise ValueError(f"Unsupported task type: {task}")
    
@torch.no_grad()
def evaluate_node(
        encoder: nn.Module,
        predictor: nn.Module, 
        graph: dgl.DGLGraph,
        masks: torch.Tensor,
) -> Dict[str, float]:
    """Evaluate the model on the validation set.

    Args:
        encoder (nn.Module): The encoder module.
        predictor (nn.Module): The predictor module.
        graph (dgl.DGLGraph): The input graph.
        masks (torch.Tensor): A tensor containing the train, validation, and test masks.
        task (str): The type of task (e.g., "node").

    Returns:
        dict: A dictionary containing the three evaluation metrics for each task.
    """
    encoder.eval()
    predictor.eval()
    logits = predictor(encoder(graph))

    if masks.dtype != torch.bool:
        masks = masks.bool()
    preds = get_task_outputs(logits[masks], task="node")
    labels = graph.ndata['label'][masks]
    metrics = compute_metrics(preds.cpu(), labels.cpu(), task="node")
    return metrics

def train_epoch_link(
        encoder: nn.Module, 
        predictor: nn.Module,
        train_graph: Tuple[dgl.DGLGraph, dgl.DGLGraph, dgl.DGLGraph],
        val_graph: Tuple[dgl.DGLGraph, dgl.DGLGraph, dgl.DGLGraph],
        criterion: callable, 
        optimizer: optim.Optimizer, 
) -> Tuple[float, float]:
    """Train the link prediction model for one epoch.

    Args:
        encoder (nn.Module): The GCN encoder to compute node embeddings.
        predictor (nn.Module): The predictor to compute edge scores from node embeddings.
        train_graph (Tuple[dgl.DGLGraph, dgl.DGLGraph, dgl.DGLGraph]): The training graph.
        val_graph (Tuple[dgl.DGLGraph, dgl.DGLGraph, dgl.DGLGraph]): The validation graph.
        criterion (callable): The loss function for link prediction.
        optimizer (optim.Optimizer): The optimizer for updating model parameters.

    Returns:
        Tuple[float, float]: A tuple containing the average training and validation losses for the epoch.
    """
    torch.cuda.empty_cache()
    encoder.train() 
    predictor.train()
    optimizer.zero_grad()
    # Forward pass
    train_mp_g, train_target_g, train_neg_g = train_graph
    h_train = encoder(train_mp_g)
    train_pos_score = predictor(train_target_g, h_train)
    train_neg_score = predictor(train_neg_g, h_train)
    train_loss = criterion(train_pos_score, train_neg_score)
    train_loss.backward()
    # Gradient clipping to prevent exploding gradients
    nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(predictor.parameters()), max_norm=1.0)
    optimizer.step()

    with torch.no_grad():
        val_mp_g, val_target_g, val_neg_g = val_graph
        h_val = encoder(val_mp_g)
        val_pos_score = predictor(val_target_g, h_val)
        val_neg_score = predictor(val_neg_g, h_val)
        val_loss = criterion(val_pos_score, val_neg_score)

    return train_loss.item(), val_loss.item()

@torch.no_grad()
def evaluate_link(
        encoder: nn.Module,
        predictor: nn.Module, 
        graph: dgl.DGLGraph,
        threshold: float = 0.5,
) -> Dict[str, float]:
    """Evaluate the link prediction model on the validation set.

    Args:
        encoder (nn.Module): The encoder module.
        predictor (nn.Module): The predictor module.
        graph (dgl.DGLGraph): The input graph.
        threshold (float, optional): The threshold for converting probabilities to binary predictions. Defaults to 0.5.
    Returns:
        dict: A dictionary containing evaluation metrics for link prediction.
    """
    encoder.eval()
    predictor.eval()
    # Implement link prediction evaluation logic here
    mp_g, target_g, neg_g = graph
    h = encoder(mp_g)
    pos_logits = predictor(target_g, h)
    neg_logits = predictor(neg_g, h)
    pos_probs = get_task_outputs(pos_logits, task="link")
    neg_probs = get_task_outputs(neg_logits, task="link")
    labels = torch.cat([torch.ones_like(pos_probs), torch.zeros_like(neg_probs)]).cpu()
    preds = torch.cat([pos_probs, neg_probs]).cpu()
    metrics = compute_metrics(preds, labels, task="link", threshold=threshold)
    return metrics


def train(
        model: Tuple[nn.Module, nn.Module],
        graph: dgl.DGLGraph | Tuple[dgl.DGLGraph, dgl.DGLGraph],
        criterion: nn.Module, 
        optimizer: optim.Optimizer, 
        scheduler: optim.lr_scheduler._LRScheduler,
        eval_neg_multiplier: int = 3,
        **kwargs
) -> Tuple[list, list, Dict[str, list], Dict[str, list]]:
    """Train the model for a specified number of epochs.

    Args:
        model (Tuple[nn.Module, nn.Module]): A tuple containing the encoder and predictor modules.
        graph (dgl.DGLGraph | Tuple[dgl.DGLGraph, dgl.DGLGraph]): The input graph.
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
    neg_k = kwargs.get("neg_k", 1)
    encoder, predictor = model

    # Initialize tracking variables
    train_losses, val_losses = [], []
    train_metrics, val_metrics = defaultdict(list), defaultdict(list)
    best_metric = float('-inf')
    best_epoch = 0
    patience_counter = 0 

    val_graph = None
    if task == "link":
        # Fix validation split/negatives for stable early stopping
        val_graph = transforms(graph[1], task="link", k=neg_k*eval_neg_multiplier)

    iterator = tqdm(range(1, epochs + 1), desc="Training", leave=False)

    for epoch in iterator:
        if task == "node":
            train_loss, val_loss = train_epoch_node(encoder, predictor, graph, criterion, optimizer)
            scheduler.step()
            # Compute metrics on validation set
            train_metric = evaluate_node(encoder, predictor, graph, graph.ndata['train_mask'])
            val_metric = evaluate_node(encoder, predictor, graph, graph.ndata['val_mask'])
        elif task == "link":
            train_graph = transforms(graph[0], task="link", k=neg_k)
            train_loss, val_loss = train_epoch_link(encoder, predictor, train_graph, val_graph, criterion, optimizer)
            scheduler.step()
            # Compute metrics on validation set
            train_metric = evaluate_link(encoder, predictor, train_graph)
            val_metric = evaluate_link(encoder, predictor, val_graph)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        for metric_name in train_metric:
            train_metrics[metric_name].append(train_metric[metric_name])
            val_metrics[metric_name].append(val_metric[metric_name])
        
        # Update best metric and implement early stopping 
        current_metric = val_metric.get(target_metric, 0)
        if current_metric > best_metric:
            best_metric = current_metric
            best_epoch = epoch
            patience_counter = 0
            torch.save(encoder.state_dict(), ckpt_path["encoder"])
            torch.save(predictor.state_dict(), ckpt_path["predictor"])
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
    
    print(f"Best {target_metric}: {best_metric:.4f} at epoch {best_epoch}")

    return train_losses, val_losses, train_metrics, val_metrics

def test(
        encoder: nn.Module,
        predictor: nn.Module,
        graph: dgl.DGLGraph,
        task: str = "node",
        neg_k: int = 1,
        eval_neg_multiplier: int = 3,
        threshold: float = 0.5
) -> None:
    """Final Evaluation of the model on the test set.

    Args:
        encoder (nn.Module): The encoder module.
        predictor (nn.Module): The predictor module.
        graph (dgl.DGLGraph): The input graph.
        task (str, optional): The type of task (e.g., "node"). Defaults to "node".
        neg_k (int, optional): The number of negative samples to generate for link prediction. Defaults to 1.
        eval_neg_multiplier (int, optional): The multiplier for the number of negative samples to generate for evaluation. Defaults to 3.
        threshold (float, optional): The threshold for converting probabilities to binary predictions. Defaults to 0.5.
    """
    if task == "node":
        test_metrics = evaluate_node(encoder, predictor, graph, graph.ndata['test_mask'])
        print("Test Metrics:")
        pprint(test_metrics)
    elif task == "link":
        graph = transforms(graph, task="link", k=neg_k * eval_neg_multiplier)
        test_metrics = evaluate_link(encoder, predictor, graph, threshold=threshold)
        print("Test Metrics:")
        pprint(test_metrics)
    else:
        raise ValueError(f"Unsupported task type: {task}")