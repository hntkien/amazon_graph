import os 
import numpy as np 
import scipy.sparse as sp 
import pandas as pd 
from urllib.request import urlretrieve

def download_data(data_dir: str) -> str:
    """Download the raw dataset to the specifiied directory. 

    Args:
        data_dir (str): Location to save the data. 
    Returns:
        str: Path to the downloaded .npz file.
    """
    dataset_name = "computers"  # The Amazon Computers dataset.
    url = f"https://github.com/shchur/gnn-benchmark/raw/master/data/npz/amazon_electronics_{dataset_name}.npz"
    os.makedirs(data_dir, exist_ok=True) 
    npz_path = os.path.join(data_dir, f"amazon_electronics_{dataset_name}.npz")
    if not os.path.exists(npz_path):
        print(f"Downloading dataset...")
        urlretrieve(url, npz_path)
        print(f"Dataset downloaded and saved to {npz_path}.")
    else:
        print(f"Dataset already exists at {npz_path}.")
    return npz_path

def process(npz_path: str) -> None: 
    """Processing the raw data. 

    Args:
        npz_path (str): Path to the .npz file containing the raw dataset.
    """
    data_dir = os.path.dirname(npz_path)
    data = np.load(npz_path, allow_pickle=True)
    print(f"Keys in npz file: {list(data.keys())}") 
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
    edge_df.to_csv(os.path.join(data_dir, "edges.csv"), index=False)
    # Convert feature to dense format
    features = features.tocoo() 
    features_mat = np.zeros((features.shape[0], features.shape[1]), dtype=np.float32)
    assert len(features.row) == len(features.col)
    for i in range(len(features.row)):
        features_mat[features.row[i], features.col[i]] = features.data[i]
    node_df = pd.DataFrame(features_mat)
    node_df["label"] = labels
    node_df["node_id"] = node_df.index
    # move node_id tp the first column 
    nodes_df = node_df[["node_id"] + [col for col in node_df.columns if col != "node_id"]]
    nodes_df.to_csv(os.path.join(data_dir, "nodes.csv"), index=False)
    # ----- Save classes.csv -----
    class_df = pd.DataFrame({
        "class_id": np.arange(len(class_names)),
        "class_name": class_names
    })
    class_df.to_csv(os.path.join(data_dir, "classes.csv"), index=False)
    print(f"Processed data saved to {data_dir}.")




# ========== Execution ==========
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Preprocess the Amazon Computers dataset.")
    parser.add_argument("--data_dir", type=str, default="./data", help="Directory to save the raw dataset.")
    args = parser.parse_args()
    npz_path = download_data(args.data_dir)
    process(npz_path)