import torch 
import dgl 
import numpy as np 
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

def transforms(graph: dgl.DGLGraph) -> dgl.DGLGraph:
    """Apply transformations to the graph.

    Args:
        graph (dgl.DGLGraph): Input graph.

    Returns:
        dgl.DGLGraph: Transformed graph.
    """
    # Example transformation: add reverse edges
    # graph = remove_isolated_nodes(graph)
    graph = dgl.add_reverse_edges(graph)
    graph = dgl.add_self_loop(graph)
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
    eids = np.random.permutation(np.arange(num_edges)) 

    target_size = int(num_edges * target_ratio) 
    target_eids = eids[:target_size]

    # Remove target edges to prevent data leakage during embedidng generation 
    mp_g = dgl.remove_edges(g, target_eids)
    # mp_g = remove_isolated_nodes(mp_g)
    mp_g = transforms(mp_g)

    # Create a graph exclusively holding the positive links 
    target_u, target_v = u[target_eids], v[target_eids]
    target_g = dgl.graph((target_u, target_v), num_nodes=g.num_nodes())

    return mp_g, target_g

def construct_negative_graph(g: dgl.DGLGraph, k: int = 1) -> dgl.DGLGraph:
    """Constructs a negative graph for link prediction by sampling non-existent edges.

    Args:
        g (dgl.DGLGraph): The input graph.
        k (int): The number of negative samples to generate per positive edge.

    Returns:
        dgl.DGLGraph: A graph containing the negative edges.
    """
    src, dst = g.edges() 
    num_nodes = g.num_nodes() 

    # For every source node, randomly sample `k` destination nodes 
    neg_src = src.repeat_interleave(k)
    neg_dst = torch.randint(0, num_nodes, (len(neg_src),))

    return dgl.graph((neg_src, neg_dst), num_nodes=num_nodes)