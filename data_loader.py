
from pathlib import Path
import json

import numpy as np
import pandas as pd

from prediction_model import load_trained_model


# Project directories
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dashboard_exports"


def load_dashboard_data():

    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Dashboard data folder not found: {DATA_DIR}"
        )

    data = {}

    # Load CSV files
    csv_files = {
        "degree_centrality": "degree_centrality.csv",
        "betweenness_centrality": "betweenness_centrality.csv",
        "closeness_centrality": "closeness_centrality.csv",

        "all_degree_centrality": "all_degree_centrality.csv",
        "all_betweenness_centrality": "all_betweenness_centrality.csv",
        "all_closeness_centrality": "all_closeness_centrality.csv",

        "community_assignments": "community_assignments.csv",
        "community_summary": "community_summary.csv",
        "temporal_propagation": "temporal_propagation.csv",
        "confusion_matrix": "confusion_matrix.csv",
        "prediction_analysis": "test_prediction_analysis.csv"
    }

    for key, filename in csv_files.items():

        file_path = DATA_DIR / filename

        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing file: {filename}"
            )

        data[key] = pd.read_csv(file_path)

    # Load JSON files
    with open(DATA_DIR / "evaluation_metrics.json", "r") as file:
        data["metrics"] = json.load(file)

    with open(DATA_DIR / "model_config.json", "r") as file:
        data["model_config"] = json.load(file)

    with open(DATA_DIR / "model_comparison.json", "r") as file:
        data["model_comparison"] = json.load(file)

    # Load NumPy files
    numpy_files = {
        "actual_labels": "actual_labels.npy",
        "predicted_labels": "predicted_labels.npy",
        "shap_background": "shap_background_full.npy",
        "shap_values": "shap_values_full.npy",
        "graph_embeddings": "test_graph_embeddings.npy",
        "graph_features": "test_graph_features.npy"
    }

    for key, filename in numpy_files.items():

        file_path = DATA_DIR / filename

        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing file: {filename}"
            )

        data[key] = np.load(
            file_path,
            allow_pickle=False
        )

    # Load trained GraphSAGE model
    checkpoint_path = (
        DATA_DIR / "weighted_graphsage_v5_degree.pth"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            "GraphSAGE model checkpoint not found."
        )

    model, device = load_trained_model(checkpoint_path)

    data["model_path"] = checkpoint_path
    data["model"] = model
    data["device"] = device

    return data
