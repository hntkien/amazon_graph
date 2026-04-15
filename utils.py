import os
import random
import numpy as np
import torch
import dgl 
from typing import Any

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

def remove_isolated_nodes(graph: dgl.DGLGraph) -> dgl.DGLGraph:
    """Remove isolated nodes from the graph.

    Args:
        graph (dgl.DGLGraph): Input graph.

    Returns:
        dgl.DGLGraph: Graph with isolated nodes removed.
    """
    # Get the number of neighbors for each node
    in_degrees = graph.in_degrees()
    out_degrees = graph.out_degrees()
    num_neighbors = in_degrees + out_degrees
    # Filter out isolated nodes (nodes with zero neighbors)
    isolated_nodes = torch.where(num_neighbors == 0)[0]
    # Remove isolated nodes from the graph
    graph = dgl.remove_nodes(graph, isolated_nodes)
    return graph

def transforms(graph: dgl.DGLGraph) -> dgl.DGLGraph:
    """Apply transformations to the graph.

    Args:
        graph (dgl.DGLGraph): Input graph.

    Returns:
        dgl.DGLGraph: Transformed graph.
    """
    # Example transformation: add reverse edges
    graph = dgl.add_reverse_edges(graph)
    graph = remove_isolated_nodes(graph)
    return graph.add_self_loop()

def visualize_progress(
        train_data: list, 
        val_data: list, 
        metric: str, 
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
    num_dpts = len(train_data)
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, num_dpts + 1), train_data, label=f"Training {metric}")
    plt.plot(range(1, num_dpts + 1), val_data, label=f"Validation {metric}")
    plt.xlabel("Epoch")
    plt.ylabel(metric)
    plt.title(f"Training and Validation {metric} Over Epochs")
    plt.legend() 
    if plot:
        plt.show() 
    # Save plot
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, f"progress_{metric.lower()}.png"))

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