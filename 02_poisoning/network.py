
import torch
import torch.nn as nn
import torch.nn.functional as F

class GraphSAGELayer(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.linear = nn.Linear(in_channels * 2, out_channels)

    def forward(self, x: torch.Tensor, adj_matrix: torch.Tensor) -> torch.Tensor:
        neighbor_features = torch.matmul(adj_matrix, x)
        combined = torch.cat([x, neighbor_features], dim=-1)
        return F.gelu(self.linear(combined))

class GraphSAGENetwork(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int):
        super().__init__()
        self.layer1 = GraphSAGELayer(in_channels, hidden_channels)
        self.layer2 = GraphSAGELayer(hidden_channels, out_channels)
        self.dropout = nn.Dropout(0.025)

    def forward(self, x: torch.Tensor, adj_matrix: torch.Tensor) -> torch.Tensor:
        x = self.layer1(x, adj_matrix)
        x = self.dropout(x)
        return self.layer2(x, adj_matrix)

class NetworkTrafficClassifier(nn.Module):
    def __init__(self, graph_in_channels: int, graph_hidden_channels: int,
                 graph_out_channels: int, num_classes: int):
        super().__init__()
        self.graph_net = GraphSAGENetwork(graph_in_channels, graph_hidden_channels, graph_out_channels)
        self.mlp = nn.Sequential(
            nn.Linear(graph_out_channels * 2, 256), nn.ReLU(), nn.Dropout(0.025),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.025),
        )
        self.classifier = nn.Linear(128, num_classes)

    @staticmethod
    def _pool(node_features: torch.Tensor) -> torch.Tensor:
        graph_max = torch.max(node_features, dim=1)[0]
        graph_mean = torch.mean(node_features, dim=1)
        return torch.cat([graph_max, graph_mean], dim=1)

    def forward(self, node_features: torch.Tensor, adj_matrix: torch.Tensor) -> torch.Tensor:
        graph_features = self.graph_net(node_features, adj_matrix)
        graph_features = self._pool(graph_features)
        return self.classifier(self.mlp(graph_features))

    def staged_forward(self, node_features: torch.Tensor, adj_matrix: torch.Tensor,
                       start_layer_idx: int):
        """Return features from the selected stage onward, detaching earlier stages.

        Stages: 0=graph layer 1, 1=graph layer 2, 2=MLP, 3=logits.
        """
        if start_layer_idx not in (0, 1, 2, 3):
            raise ValueError(f"start_layer_idx must be 0..3, got {start_layer_idx}")
        layer_features = {}
        with torch.no_grad():
            if start_layer_idx == 0:
                boundary = node_features
            else:
                out1 = self.graph_net.dropout(self.graph_net.layer1(node_features, adj_matrix))
                if start_layer_idx == 1:
                    boundary = out1
                else:
                    out2 = self.graph_net.layer2(out1, adj_matrix)
                    pooled = self._pool(out2)
                    boundary = pooled if start_layer_idx == 2 else self.mlp(pooled)
        boundary = boundary.detach()
        if start_layer_idx == 0:
            out1 = self.graph_net.dropout(self.graph_net.layer1(boundary, adj_matrix))
            layer_features['graphsage_layer1'] = self._pool(out1)
            out2 = self.graph_net.layer2(out1, adj_matrix)
            layer_features['graphsage_layer2'] = self._pool(out2)
            mlp_output = self.mlp(layer_features['graphsage_layer2'])
            layer_features['mlp_features'] = mlp_output
        elif start_layer_idx == 1:
            out2 = self.graph_net.layer2(boundary, adj_matrix)
            layer_features['graphsage_layer2'] = self._pool(out2)
            mlp_output = self.mlp(layer_features['graphsage_layer2'])
            layer_features['mlp_features'] = mlp_output
        elif start_layer_idx == 2:
            mlp_output = self.mlp(boundary)
            layer_features['mlp_features'] = mlp_output
        else:
            mlp_output = boundary
        logits = self.classifier(mlp_output)
        layer_features['classifier_logits'] = logits
        return layer_features, logits

def create_model(graph_in_channels: int = 13, graph_hidden_channels: int = 128,
                 graph_out_channels: int = 64, num_classes: int = 9) -> NetworkTrafficClassifier:
    return NetworkTrafficClassifier(graph_in_channels, graph_hidden_channels,
                                    graph_out_channels, num_classes)
