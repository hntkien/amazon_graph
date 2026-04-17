import numpy as np 
import torch 
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
    precision_score
)
from typing import Dict 

# ========== Accuracy Computation ========== #
def compute_accuracy(preds: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute accuracy for node classification.

    Args:
        preds (torch.Tensor): Predicted class labels.
        labels (torch.Tensor): True class labels.

    Returns:
        float: Accuracy score.
    """
    preds = preds.cpu().numpy()
    labels = labels.cpu().numpy()
    return accuracy_score(labels, preds, normalize=True)

# ========== F1 Score Computation ========== #
def compute_f1_score(
        preds: torch.Tensor, 
        labels: torch.Tensor, 
        average: str = "micro"
) -> float:
    """Compute F1 score for node classification.

    Args:
        preds (torch.Tensor): Predicted class labels.
        labels (torch.Tensor): True class labels.
        average (str, optional): The averaging method for F1 score. Defaults to "micro".
    Returns:
        float: F1 score.
    """
    preds = preds.cpu().numpy()
    labels = labels.cpu().numpy()
    return f1_score(labels, preds, average=average, zero_division=0)

def compute_binary_f1_score(
        probs: torch.Tensor,
        labels: torch.Tensor,
        threshold: float = 0.5
) -> float:
    """Compute F1 score for binary link prediction.

    Args:
        probs (torch.Tensor): Predicted probabilities for positive edges.
        labels (torch.Tensor): Binary labels (0/1).
        threshold (float, optional): Threshold to convert probabilities to labels.
            Defaults to 0.5.

    Returns:
        float: F1 score.
    """
    preds = (probs > threshold).cpu().numpy()
    labels = labels.cpu().numpy()
    return f1_score(labels, preds, average="binary", zero_division=0)


# ========== Metrics Computation for Different Tasks ========== #
def compute_metrics(
        preds: torch.Tensor, 
        labels: torch.Tensor, 
        task: str
) -> Dict[str, float]:
    """Compute multiple evaluation metrics for a task.

    Args:
        preds (torch.Tensor): Predicted class labels.
        labels (torch.Tensor): True class labels.
        task (str): The type of task (e.g., "node_classification").

    Returns:
        Dict[str, float]: A dictionary containing computed metrics (accuracy and F1 score).
    """
    if task == "node":
        accuracy = compute_accuracy(preds, labels)
        micro_f1 = compute_f1_score(preds, labels, average="micro")
        macro_f1 = compute_f1_score(preds, labels, average="macro")
        return {
            "accuracy": accuracy,
            "micro_f1": micro_f1,
            "macro_f1": macro_f1
        }
    elif task == "link":
        recall = recall_score(labels.numpy(), preds.numpy() > 0.5, zero_division=0)
        roc = roc_auc_score(labels.numpy(), preds.numpy()) 
        # ap = average_precision_score(labels.numpy(), preds.numpy())
        ap = precision_score(labels.numpy(), preds.numpy() > 0.5, zero_division=0)
        f1 = compute_binary_f1_score(preds, labels, threshold=0.5)
        return {
            "recall": recall,
            "roc_auc": roc,
            "ap": ap,
            "f1_score": f1, 
        }
    else:
        raise ValueError(f"Unsupported task type: {task}")
