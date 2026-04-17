import os
import random
import numpy as np
import torch
import dgl 
from typing import Any, Optional

def compute_binary_cross_entropy(
        pos_score: torch.Tensor, 
        neg_score: torch.Tensor
) -> torch.Tensor:
    """Compute binary cross-entropy loss for link prediction.

    Args:
        pos_score (torch.Tensor): Predicted scores for positive edges.
        neg_score (torch.Tensor): Predicted scores for negative edges.

    Returns:
        torch.Tensor: The computed binary cross-entropy loss.
    """
    pos_score = pos_score.view(-1)
    neg_score = neg_score.view(-1)
    # Create labels: 1 for positive edges, 0 for negative edges
    labels = torch.cat([torch.ones_like(pos_score), torch.zeros_like(neg_score)], dim=0)
    # Concatenate scores for positive and negative edges
    scores = torch.cat([pos_score, neg_score], dim=0)
    # Compute binary cross-entropy loss
    if pos_score.numel() == 0:
        raise ValueError("pos_score must be non-empty.")
    pos_weight = torch.tensor(
        float(neg_score.numel()) / float(pos_score.numel()),
        device=scores.device,
        dtype=scores.dtype,
    )
    loss = torch.nn.functional.binary_cross_entropy_with_logits(scores, labels, pos_weight=pos_weight)
    return loss

def compute_bpr_loss(
        pos_score: torch.Tensor, 
        neg_score: torch.Tensor, 
        k: Optional[int] = None
) -> torch.Tensor:
    """Compute Bayesian Personalized Ranking (BPR) loss for link prediction.

    Args:
        pos_score (torch.Tensor): Predicted scores for positive edges.
        neg_score (torch.Tensor): Predicted scores for negative edges.
        k (int, optional): Number of negative samples per positive edge. If not
            provided, it is inferred from the score lengths.

    Returns:
        torch.Tensor: The computed BPR loss.
    """
    pos_score = pos_score.view(-1)
    neg_score = neg_score.view(-1)
    if pos_score.numel() == 0 or neg_score.numel() == 0:
        raise ValueError("pos_score and neg_score must be non-empty.")
    inferred_k = neg_score.numel() // pos_score.numel()
    if k is None:
        k = inferred_k
    if pos_score.numel() * k != neg_score.numel():
        raise ValueError(
            "neg_score length must be a multiple of pos_score length; "
            f"got pos={pos_score.numel()}, neg={neg_score.numel()}, k={k}."
        )
    # BPR loss encourages positive edges to have higher scores than negative edges
    neg_score = neg_score.view(-1, k).mean(dim=1)
    loss = torch.mean(-torch.nn.LogSigmoid()(pos_score - neg_score))
    return loss


def set_random_seed(seed: int = 42) -> None:
    """Fixes random seeds for reproducibility.

    This function sets the random seed for Python's `random`, `numpy`,
    `torch`, and `dgl` libraries to ensure that experiments are
    reproducible.

    Args:
        seed (int, optional): The seed value to use. Defaults to 42.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dgl.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def measure_time(func):
    """Decorator to measure the execution time of a function."""
    import time
    def wrapper(*args, **kwargs):
        start_time = time.time()
        # print(f"Starting {func.__name__}...")
        result = func(*args, **kwargs)  # Call the function with any arguments it was called with
        end_time = time.time()
        elapsed_time = end_time - start_time
        print(f"Done! Execution time of {func.__name__} function: {elapsed_time:.2f} seconds")
        return result  # Return the result of the function call
    return wrapper

def visualize_progress(
        train_data: list, 
        val_data: list, 
        metric: str, 
        task: str,
        save_dir: str,
        plot: bool = False
) -> None:
    """Helper function to visualise the training progress. 

    Args:
        train_data (list): The set of training data points (e.g., loss or accuracy values).
        val_data (list): The set of validation data points (e.g., loss or accuracy values).
        metric (str): The name of the metric being visualized (e.g., "Loss" or "Accuracy").
        save_dir (str): Directory to save the visualization.
        plot (bool): Whether to display the plot.
    """
    import matplotlib.pyplot as plt
    metric = metric.capitalize() 
    task = task.capitalize()
    num_dpts = len(train_data)
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, num_dpts + 1), train_data, label=f"Training {metric}")
    plt.plot(range(1, num_dpts + 1), val_data, label=f"Validation {metric}")
    plt.xlabel("Epoch")
    plt.ylabel(metric)
    plt.title(f"Training and Validation {metric} ({task}) Over Epochs")
    plt.legend() 
    if plot:
        plt.show() 
    # Save plot
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, f"progress_{task.lower()}_{metric.lower()}.png"))

def tsne(
        h: torch.Tensor, 
        color: Any, 
        untrained: bool, 
        save_dir: str, 
        plot: bool = False
) -> None:
    """Helper function to visualize node embeddings using t-SNE.

    Args:
        h (torch.Tensor): Node embeddings.
        color (Any): Color labels for the nodes (e.g., class labels).
        plot (bool): Whether to display the plot. Defaults to False.
        untrained (bool): Whether the embeddings are from an untrained model.
        save_dir (str): Directory to save the visualization.
    """
    from sklearn.manifold import TSNE
    import matplotlib.pyplot as plt

    if untrained:
        string = "untrained"
    else:
        string = "trained"

    h = h.cpu().detach().numpy()
    tsne = TSNE(n_components=2, random_state=42)
    h_2d = tsne.fit_transform(h)

    plt.figure(figsize=(10, 10))
    scatter = plt.scatter(h_2d[:, 0], h_2d[:, 1], c=color, cmap='tab10', alpha=0.7)
    plt.legend(*scatter.legend_elements(), title="Classes")
    plt.xticks([])
    plt.yticks([])
    plt.title(f"t-SNE Visualization of {string.capitalize()} Node Embeddings")
    plt.xlabel("t-SNE Dimension 1")
    plt.ylabel("t-SNE Dimension 2")
    if plot:
        plt.show()
    # Save plot 
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, f"tsne_{string}.png"))