import numpy as np 
import torch 
from sklearn.metrics import accuracy_score, f1_score 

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

def compute_metrics(
        preds: torch.Tensor, 
        labels: torch.Tensor, 
        task: str
) -> dict:
    """Compute multiple evaluation metrics for a task.

    Args:
        preds (torch.Tensor): Predicted class labels.
        labels (torch.Tensor): True class labels.
        task (str): The type of task (e.g., "node_classification").

    Returns:
        dict: A dictionary containing computed metrics (accuracy and F1 score).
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
        pass
    else:
        raise ValueError(f"Unsupported task type: {task}")
