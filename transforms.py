import torch 
import dgl 
from typing import Tuple 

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

def create_inductive_node_splits(
        g: dgl.DGLGraph,
        train_ratio: float = 0.7, 
        val_ratio: float = 0.1,
) -> Tuple[dgl.DGLGraph, dgl.DGLGraph, dgl.DGLGraph]:
    """Splits a single graph into completely disjoint subgraphs based on nodes.

    Args:
        g (dgl.DGLGraph): The input whole graph.
        train_ratio (float): Ratio of nodes to use for the training subgraph.
        val_ratio (float): Ratio of nodes to use for the validation subgraph.

    Returns:
        Tuple[dgl.DGLGraph, dgl.DGLGraph, dgl.DGLGraph]: 
            The independent training, validation, and testing subgraphs.
    """
    num_nodes = g.num_nodes() 
    perm = torch.randperm(num_nodes) 

    train_end = int(train_ratio * num_nodes)
    val_end = train_end + int(val_ratio * num_nodes)

    train_nodes = perm[:train_end]
    val_nodes = perm[train_end:val_end]
    test_nodes = perm[val_end:]

    train_g = dgl.node_subgraph(g, train_nodes)
    val_g = dgl.node_subgraph(g, val_nodes)
    test_g = dgl.node_subgraph(g, test_nodes)

    return train_g, val_g, test_g

def split_edges_for_evaluation(
        g: dgl.DGLGraph, 
        target_ratio: float = 0.2
) -> Tuple[dgl.DGLGraph, dgl.DGLGraph]:
    """Splits a subgraph's edges into message-passing and target prediction edges.

    Args:
        g (dgl.DGLGraph): The subgraph to split.
        target_ratio (float): The fraction of edges to hide and use as targets.

    Returns:
        Tuple[dgl.DGLGraph, dgl.DGLGraph]: 
            - mp_g: Graph used for message passing (target edges removed).
            - target_g: Graph containing only the target edges to predict.
    """
    u, v = g.edges() 
    num_edges = g.num_edges()
    if num_edges == 0:
        raise ValueError("Graph has no edges to split.")

    # Split at undirected-pair level so that (u, v) and (v, u) are held out together.
    pair_u = torch.minimum(u, v)
    pair_v = torch.maximum(u, v)
    pairs = torch.stack([pair_u, pair_v], dim=1)
    unique_pairs, pair_inverse = torch.unique(pairs, dim=0, return_inverse=True)

    num_pairs = unique_pairs.shape[0]
    if num_pairs == 0:
        raise ValueError("Graph has no valid edge pairs to split.")
    target_size = max(1, int(num_pairs * target_ratio))

    target_pair_ids = torch.randperm(num_pairs, device=u.device)[:target_size]
    target_mask = torch.isin(pair_inverse, target_pair_ids)
    target_eids = torch.nonzero(target_mask, as_tuple=False).view(-1)

    # Remove target edges to prevent data leakage during embedidng generation 
    mp_g = dgl.remove_edges(g, target_eids)

    # Create a graph exclusively holding the positive links 
    target_u, target_v = u[target_eids], v[target_eids]
    target_g = dgl.graph((target_u, target_v), num_nodes=g.num_nodes(), device=g.device)

    return mp_g, target_g

def construct_negative_graph(
        g: dgl.DGLGraph,
        num_samples: int
) -> dgl.DGLGraph:
    """Constructs a negative graph for link prediction by sampling non-existent edges.

    Args:
        g (dgl.DGLGraph): The input graph.
        num_samples (int): The number of negative samples to generate.

    Returns:
        dgl.DGLGraph: A graph containing the negative edges.
    """
    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")
    device = g.device

    neg_src, neg_dst = dgl.sampling.global_uniform_negative_sampling(
        g,
        num_samples=num_samples,
        replace=True,
    )
    if neg_src.device != device:
        neg_src = neg_src.to(device)
        neg_dst = neg_dst.to(device)
    return dgl.graph((neg_src, neg_dst), num_nodes=g.num_nodes(), device=device)

def transforms(graph: dgl.DGLGraph, task: str, k: int = 1) -> dgl.DGLGraph | Tuple[dgl.DGLGraph, dgl.DGLGraph, dgl.DGLGraph]:
    """Apply transformations to the graph.

    Args:
        graph (dgl.DGLGraph): Input graph.
        task (str): The type of task (e.g., "node", "link").
        k (int, optional): The number of negative samples per positive edge. Defaults to 1.

    Returns:
        dgl.DGLGraph | Tuple[dgl.DGLGraph, dgl.DGLGraph, dgl.DGLGraph]: Transformed graph(s).
    """
    # Example transformation: add reverse edges
    # graph = remove_isolated_nodes(graph)
    if task == "node":
        graph = remove_isolated_nodes(graph)
        graph = dgl.add_reverse_edges(graph)
        graph = dgl.add_self_loop(graph)
    elif task == "link":
        mp_g, target_g = split_edges_for_evaluation(graph, target_ratio=0.2)
        num_pos = target_g.num_edges()
        neg_g = construct_negative_graph(graph, num_samples=num_pos * k)
        mp_g = dgl.add_reverse_edges(mp_g)
        mp_g = dgl.add_self_loop(mp_g)
        graph = (mp_g, target_g, neg_g)
    return graph