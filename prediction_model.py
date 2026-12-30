
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import SAGEConv, global_mean_pool


class Weighted_GraphSAGE_V5_60_DC(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = SAGEConv(1, 16)
        self.conv2 = SAGEConv(16, 16)

        self.dropout = nn.Dropout(0.3)

        self.classifier = nn.Sequential(
            nn.Linear(21, 16),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(16, 3)
        )

    def forward(self, data):

        x = data.x.float()
        edge_index = data.edge_index
        batch = data.batch

        # GraphSAGE layers
        x = F.relu(self.conv1(x, edge_index))
        x = self.dropout(x)
        x = F.relu(self.conv2(x, edge_index))

        # Graph-level embedding
        graph_embedding = global_mean_pool(x, batch)

        num_graphs = graph_embedding.size(0)

        # Node count
        node_count = torch.bincount(
            batch,
            minlength=num_graphs
        ).float().view(-1, 1)

        # Sentiment features
        sentiment = data.sentiment_features.float().reshape(
            num_graphs, 3
        )

        # Mean degree centrality
        degree_centrality = (
            data.degree_centrality_feature.float().reshape(
                num_graphs, 1
            )
        )

        # Combine graph-level features
        graph_features = torch.cat(
            [
                node_count,
                sentiment,
                degree_centrality
            ],
            dim=1
        )

        combined = torch.cat(
            [
                graph_embedding,
                graph_features
            ],
            dim=1
        )

        return self.classifier(combined)

    
    def load_trained_model(model_path):

        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        model = Weighted_GraphSAGE_V5_60_DC().to(device)

        checkpoint = torch.load(
            model_path,
            map_location=device,
            weights_only=True
        )

        model.load_state_dict(checkpoint)

        model.eval()

        return model, device

    
def load_trained_model(model_path):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = Weighted_GraphSAGE_V5_60_DC().to(device)

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint)

    model.eval()

    return model, device

