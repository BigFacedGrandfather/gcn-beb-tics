import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, SAGEConv, ResGatedGraphConv, global_mean_pool, global_add_pool


class GCNDistance(nn.Module):
    """
    거리 매트릭스를 활용하는 GCN 모델
    분자 내 모든 원자 쌍 간의 거리 정보를 활용하여 분자 구조 학습
    """

    def __init__(self, in_channels, hidden_channels, out_channels, drop_out, pooling_method, model_name):
        super(GCNDistance, self).__init__()

        # Select the appropriate graph convolutional layer based on model_name
        if model_name == 'GCNConv':
            conv_layer = GCNConv
        elif model_name == 'GATConv':
            conv_layer = lambda in_c, out_c: GATConv(in_c, out_c, heads=1)  # Assuming 1 head for simplicity
        elif model_name == 'SAGEConv':
            conv_layer = SAGEConv
        elif model_name == 'ResGatedGraphConv':
            conv_layer = ResGatedGraphConv
        else:
            raise ValueError(f"Unsupported model name: {model_name}")

        # 거리 정보 인코딩 레이어
        self.dist_encoder = nn.Sequential(
            nn.Linear(1, hidden_channels),
            nn.ReLU(),
            nn.LayerNorm(hidden_channels)
        )

        # 컨볼루션 레이어 (거리 정보가 추가되므로 입력 채널 수 증가)
        self.conv1 = conv_layer(in_channels + hidden_channels, hidden_channels)
        self.bn1 = nn.BatchNorm1d(hidden_channels)
        self.conv2 = conv_layer(hidden_channels, hidden_channels)
        self.bn2 = nn.BatchNorm1d(hidden_channels)
        self.conv3 = conv_layer(hidden_channels, hidden_channels)
        self.bn3 = nn.BatchNorm1d(hidden_channels)
        self.conv4 = conv_layer(hidden_channels, hidden_channels)
        self.bn4 = nn.BatchNorm1d(hidden_channels)

        # 출력 레이어
        if pooling_method == 'hybrid':
            self.fc = nn.Linear(hidden_channels * 2, out_channels)
        else:
            self.fc = nn.Linear(hidden_channels, out_channels)

        self.drop_out = drop_out
        self.pooling_method = pooling_method

    def forward(self, x, edge_index, batch, pos):
        # 거리 매트릭스 계산
        dist_matrix = torch.cdist(pos, pos)

        # 각 노드에 대한 거리 특성 계산
        # 각 원자의 다른 모든 원자와의 거리 정보를 평균화하여 사용
        dist_features = dist_matrix.mean(dim=1).unsqueeze(-1)
        dist_encoded = self.dist_encoder(dist_features)

        # 노드 특성과 거리 정보 결합
        x = torch.cat([x, dist_encoded], dim=-1)

        # 그래프 컨볼루션 처리
        x = F.relu(self.bn1(self.conv1(x, edge_index)))
        x = F.dropout(x, p=self.drop_out, training=self.training)
        x = F.relu(self.bn2(self.conv2(x, edge_index)))
        x = F.dropout(x, p=self.drop_out, training=self.training)
        x = F.relu(self.bn3(self.conv3(x, edge_index)))
        x = F.dropout(x, p=self.drop_out, training=self.training)
        x = F.relu(self.bn4(self.conv4(x, edge_index)))
        x = F.dropout(x, p=self.drop_out, training=self.training)

        # 풀링 처리
        if self.pooling_method == 'mean':
            x = global_mean_pool(x, batch)
        elif self.pooling_method == 'add':
            x = global_add_pool(x, batch)
        elif self.pooling_method == 'hybrid':
            x_sum = global_add_pool(x, batch)
            x_mean = global_mean_pool(x, batch)
            x = torch.cat([x_sum, x_mean], dim=1)

        x = self.fc(x)
        # 물리적 제약 조건: 크로스 섹션은 음수가 될 수 없음
        x = F.relu(x)  # ReLU 활성화 함수로 음수 방지
        return x