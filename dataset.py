import os 
import json
os.environ["DGLBACKEND"] = "pytorch"
from typing import Optional, Tuple
import dgl 
import torch 
import numpy as np 
import pandas as pd 
import scipy.sparse as sp
from urllib.request import urlretrieve
from dgl.data import DGLDataset 

class AmazonComputersDataset(DGLDataset):
    """DGLDataset for the Amazon Computers dataset. 

    This dataset is a subset of the Amazon co-purchase graph, where nodes represent products and edges represent co-purchase relationships. 
    Each node has a bag-of-words feature vector derived from product reviews, and the task is to classify products into categories.
    """
    _name = "computers" # The Amazon Computers dataset.
    
    def __init__(
            self, 
            root: str, 
            task: str = "node",
            split: Tuple[float, float, float] = (0.24, 0.06, 0.70),
            force_reload: bool = False,
            verbose: bool = False
        ) -> None:
        """Initialise the Amazon Computer Co-Purchase Dataset. 

        Args:
            root (str): Directory to store raw data. 
            task (str, optional): The type of task. Defaults to "node".
            split (Tuple[float, float, float], optional): The split ratios for train, validation, and test sets. Defaults to (0.24, 0.06, 0.70).
            force_reload (bool, optional): Whether to re-process the raw files. Defaults to False.
            verbose (bool, optional): Whether to print verbose output. Defaults to False.
        """
        # Initialise internal state placeholders 
        self.graph: Optional[dgl.DGLGraph] = None
        self.num_classes: Optional[int] = None
        self.class_mapping: Optional[dict] = None
        self.task = task
        self.split = split

        # Set up directories for raw and processed data
        raw_dir = os.path.join(root, "raw")
        save_dir = os.path.join(root, "processed")
        super().__init__(
            name="amazon_computers",
            raw_dir=raw_dir,
            save_dir=save_dir,
            force_reload=force_reload,
            verbose=verbose
        )

    def download(self):
        """Download the raw dataset (.npz file)."""
        os.makedirs(self.raw_dir, exist_ok=True) 
        url = f"https://github.com/shchur/gnn-benchmark/raw/master/data/npz/amazon_electronics_{self._name}.npz"
        self.npz_path = os.path.join(self.raw_dir, f"amazon_electronics_{self._name}.npz")
        if not os.path.exists(self.npz_path):
            print(f"Downloading dataset...")
            urlretrieve(url, self.npz_path)
            print(f"Dataset downloaded and saved to {self.npz_path}.")
        else:
            print(f"Dataset already exists at {self.npz_path}.")

    def process(self):
        self._preprocess()
        """Process the raw dataset and construct the DGL graph."""
        # Load processed data
        edge_df = pd.read_csv(os.path.join(self.raw_dir, "edges.csv"))
        node_df = pd.read_csv(os.path.join(self.raw_dir, "nodes.csv"))
        class_df = pd.read_csv(os.path.join(self.raw_dir, "classes.csv"))

        # Construct DGL graph
        self.graph = dgl.graph(
            data=(edge_df["source"], edge_df["target"]),
            num_nodes=node_df.shape[0]
        )
        self.graph.ndata["feat"] = torch.from_numpy(node_df.drop(columns=["node_id", "label"]).values).float()
        self.graph.ndata["label"] = torch.from_numpy(node_df["label"].values).long()
        self.num_classes = len(class_df)
        self.class_mapping = dict(zip(
            (class_df["class_id"].astype(str)), 
            class_df["class_name"]
        ))

        # Create train/val/test masks based on the specified split ratios
        self._split_masks(self.task, self.split)

    def _preprocess(self):
        """Preprocess the raw dataset and save intermediate files."""
        data = np.load(self.npz_path, allow_pickle=True)

        # ----- Reconstruct sparse matrices and labels -----
        # Adjacency matrix (CSR Format) 
        adj = sp.csr_matrix(
            (data["adj_data"], data["adj_indices"], data["adj_indptr"]),
            shape=data["adj_shape"]
        )
        # Attribute matrix (CSR Format)
        features = sp.csr_matrix(
            (data["attr_data"], data["attr_indices"], data["attr_indptr"]),
            shape=data["attr_shape"]
        )
        # Labels 
        labels = data["labels"] 
        class_names = data["class_names"] 

        # ----- Save processed data -----
        # Convert sparse adjacency to COO format for row/col index access 
        adj_coo = adj.tocoo() 
        edge_df = pd.DataFrame({
            "source": adj_coo.row,
            "target": adj_coo.col
        })
        edge_df.to_csv(os.path.join(self.raw_dir, "edges.csv"), index=False)

        # Convert feature to dense format
        features = features.tocoo() 
        features_mat = np.zeros((features.shape[0], features.shape[1]), dtype=np.float32)
        assert len(features.row) == len(features.data), "Row indices and data lengths do not match."
        features_mat[features.row, features.col] = features.data
        node_df = pd.DataFrame(features_mat)
        node_df["label"] = labels
        node_df["node_id"] = node_df.index
        # move node_id tp the first column 
        nodes_df = node_df[["node_id"] + [col for col in node_df.columns if col != "node_id"]]
        nodes_df.to_csv(os.path.join(self.raw_dir, "nodes.csv"), index=False)

        # ----- Save classes.csv -----
        class_df = pd.DataFrame({
            "class_id": np.arange(len(class_names)),
            "class_name": class_names
        })
        class_df.to_csv(os.path.join(self.raw_dir, "classes.csv"), index=False)
        # print(f"Data saved to {self.raw_dir}.")

    def _split_masks(self, task: str, split: tuple) -> None:
        """Split the dataset into train/val/test masks. 

        Args:
            task (str): The type of task (e.g., "node").
            split (tuple): The split ratios for train, validation, and test sets.
        """
        # For node classification, we create boolean masks for each node indicating whether it belongs to the train, validation, or test set.
        if self.task == "node":
            # Specify node indices for each split based on the provided ratios
            num_nodes = self.graph.num_nodes() 
            perm = torch.randperm(num_nodes)
            train_indices = perm[:int(split[0] * num_nodes)]
            val_indices = perm[int(split[0] * num_nodes):int((split[0] + split[1]) * num_nodes)]
            test_indices = perm[int((split[0] + split[1]) * num_nodes):]

            # Create boolean masks
            train_mask = torch.zeros(num_nodes, dtype=torch.bool)
            val_mask = torch.zeros(num_nodes, dtype=torch.bool)
            test_mask = torch.zeros(num_nodes, dtype=torch.bool)

            train_mask[train_indices] = True
            val_mask[val_indices] = True 
            test_mask[test_indices] = True

            # Store masks in graph's node data
            self.graph.ndata["train_mask"] = train_mask.to(torch.bool)
            self.graph.ndata["val_mask"] = val_mask.to(torch.bool)
            self.graph.ndata["test_mask"] = test_mask.to(torch.bool)
        else:
            raise NotImplementedError(f"Task type '{task}' is not supported for mask splitting.")
        
    def __getitem__(self, idx):
        """Get the graph and labels for the specified index. 

        Args:
            idx (int): The index of the graph to retrieve. Since this dataset contains only one graph, idx should be 0.
        """
        if idx != 0:
            raise IndexError("This dataset contains only one graph. Index should be 0.")
        return self.graph
    
    def __len__(self):
        """Return the number of graphs in the dataset. Since this dataset contains only one graph, it returns 1."""
        return 1
    
    def save(self) -> None:
        """Save the processed graph to disk."""
        graph_path = os.path.join(self.save_path, f"{self.name}.bin")
        dgl.save_graphs(
            filename=graph_path, 
            g_list=[self.graph], 
            labels={"num_classes": torch.tensor([self.num_classes])}
        )
        class_mapping_path = os.path.join(self.save_path, f"{self.name}_class_mapping.json")
        if self.class_mapping is not None and self.num_classes is not None:
            # class_names = [self.class_mapping[i] for i in range(self.num_classes)]
            with open(class_mapping_path, "w", encoding="utf-8") as file:
                json.dump(self.class_mapping, file, indent=2, ensure_ascii=False)

    def load(self) -> None:
        """Load the processed graph from disk."""
        graph_path = os.path.join(self.save_path, f"{self.name}.bin")
        if not os.path.exists(graph_path):
            raise FileNotFoundError(f"Processed graph file not found at {graph_path}. Please run process() to create it.")
        graphs, info = dgl.load_graphs(graph_path)
        self.graph = graphs[0]
        self.num_classes = info["num_classes"].item()
        class_mapping_path = os.path.join(self.save_path, f"{self.name}_class_mapping.json")
        if os.path.exists(class_mapping_path):
            with open(class_mapping_path, "r", encoding="utf-8") as file:
                self.class_mapping = json.load(file)
        # Infer num_classes from the graph data 
        if self.num_classes is None and "label" in self.graph.ndata:
            self.num_classes = int(self.graph.ndata["label"].max().item()) + 1

    def has_cache(self) -> bool:
        """Check if the processed graph file exists on disk."""
        graph_path = os.path.join(self.save_path, f"{self.name}.bin")
        class_mapping_path = os.path.join(self.save_path, f"{self.name}_class_mapping.json")
        return os.path.exists(graph_path) and os.path.exists(class_mapping_path)
    

# ========== Execution and Report Statistics ==========
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Process the Amazon Computers dataset and report statistics.")
    parser.add_argument("--data_dir", type=str, default="./data", help="Directory to store the dataset.")
    parser.add_argument("--force_reload", action="store_true", help="Whether to force re-processing of the dataset.")
    args = parser.parse_args()
    # ========== Load the Dataset and Process it ==========
    dataset = AmazonComputersDataset(
        root=args.data_dir, 
        task="node",
        force_reload=args.force_reload
    )
    graph = dataset[0]
    # ========== Report Statistics ==========
    # Basic graph statistics
    print(f"\n ===== Amazon Computers Dataset Statistics =====")
    print(f"Number of nodes: {graph.num_nodes()}")
    print(f"Number of edges: {graph.num_edges()}")
    print(f"Number of classes: {dataset.num_classes}")
    print(f"Number of node features: {graph.ndata['feat'].shape[1]}")
    print(f"Has isolated nodes: {graph.in_degrees().min().item() == 0}")
    # Check for self-loops
    self_loop_count = (graph.edges()[0] == graph.edges()[1]).sum().item()
    has_self_loops = self_loop_count > 0
    print(f"Has self-loops: {has_self_loops}")
    
    # Check if graph is directed by comparing edge counts
    num_edges = graph.num_edges()
    reverse_edges = graph.edge_ids(graph.edges()[1], graph.edges()[0], return_uv=True)
    is_directed = len(reverse_edges[2]) < num_edges
    print(f"Is the graph directed: {is_directed}")

    # Node degree distribution
    degrees = graph.in_degrees().numpy()
    print(f"Graph density: {graph.num_edges() / (graph.num_nodes() * (graph.num_nodes() - 1)):.6f}")
    print(f"Average node degree: {degrees.mean():.2f}")
    print(f"Median node degree: {np.median(degrees)}")
    print(f"Standard deviation of node degree: {degrees.std():.2f}")
    print(f"Max node degree: {degrees.max()}")
    print(f"Min node degree: {degrees.min()}")
    # Visualise degree distribution
    import matplotlib.pyplot as plt
    plt.hist(degrees, bins=50, log=True)
    plt.title("Node Degree Distribution (Log Scale)")
    plt.xlabel("Node Degree")
    plt.ylabel("Frequency (Log Scale)")
    plt.show()

    # Class distribution
    labels = graph.ndata["label"].numpy()
    unique, counts = np.unique(labels, return_counts=True)
    class_names = [dataset.class_mapping[str(i)] for i in unique]
    class_counts = dict(zip(class_names, map(int, counts)))
    from pprint import pprint
    print("Class distribution:\n")
    pprint(class_counts)
    # Visualise class distribution
    import seaborn as sns 
    sns.barplot(x=class_names, y=counts, palette="viridis", hue=class_names)
    plt.title("Distribution of Product Categories")
    plt.xticks(rotation=45, ha="right")
    plt.xlabel("Product Category (Class ID)")
    plt.ylabel("Number of Nodes")
    plt.show()

