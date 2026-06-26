import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, SAGEConv, ResGatedGraphConv, global_mean_pool, global_add_pool


class GCNDistanceImproved(nn.Module):
    """
    개선된 거리 매트릭스를 활용하는 GCN 모델
    - 분자 내부 원자 간 거리 정보만 사용 (배치 내 다른 분자 원자 제외)
    - 개별 거리 정보를 보존하여 구조적 세부사항 학습
    - 거리 분포(히스토그램) 정보 추가
    
    [수정 내역]
    - 버그 수정: torch.cdist(pos, pos)가 배치 내 모든 원자(다른 분자 포함) 간
      거리를 계산하던 문제를 batch 텐서를 이용해 같은 분자 원자끼리만
      계산하도록 수정함.
    """

    def __init__(self, in_channels, hidden_channels, out_channels, drop_out, pooling_method, model_name):
        super(GCNDistanceImproved, self).__init__()

        # Select the appropriate graph convolutional layer based on model_name
        if model_name == 'GCNConv':
            conv_layer = GCNConv
        elif model_name == 'GATConv':
            conv_layer = lambda in_c, out_c: GATConv(in_c, out_c, heads=1)
        elif model_name == 'SAGEConv':
            conv_layer = SAGEConv
        elif model_name == 'ResGatedGraphConv':
            conv_layer = ResGatedGraphConv
        else:
            raise ValueError(f"Unsupported model name: {model_name}")

        # 거리 정보 인코딩 레이어 (최근접 원자 평균 거리 → scalar 1개 입력)
        self.dist_encoder = nn.Sequential(
            nn.Linear(1, hidden_channels // 2),
            nn.ReLU(),
            nn.LayerNorm(hidden_channels // 2)
        )

        # 거리 분포 히스토그램 인코딩 레이어 (10-bin 히스토그램 입력)
        self.dist_distribution_encoder = nn.Sequential(
            nn.Linear(10, hidden_channels // 2),
            nn.ReLU(),
            nn.LayerNorm(hidden_channels // 2)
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
        """
        x         : 노드 특성 [전체 원자 수, in_channels]
        edge_index : 엣지 인덱스 [2, 엣지 수]
        batch      : 각 원자가 속한 분자 인덱스 [전체 원자 수]
        pos        : 원자 3D 좌표 [전체 원자 수, 3]
        """

        dist_features_list = []

        for i in range(pos.size(0)):
            # ── [핵심 수정] ──────────────────────────────────────────────
            # batch[i] 와 동일한 분자에 속한 원자만 선택
            mol_id   = batch[i]
            mol_mask = (batch == mol_id)          # 같은 분자 원자 마스크
            mol_pos  = pos[mol_mask]              # [분자 내 원자 수, 3]
            # ──────────────────────────────────────────────────────────────

            # 원자 i ~ 같은 분자 모든 원자 간 유클리드 거리
            distances = torch.norm(mol_pos - pos[i:i+1], dim=1)  # [분자 내 원자 수]

            # 자기 자신(거리=0) 제외
            non_self_distances = distances[distances > 1e-6]

            # 1. 최근접 원자 5개 평균 거리
            sorted_distances, _ = torch.sort(non_self_distances)
            k = min(5, sorted_distances.size(0))
            nearest_distances = sorted_distances[:k]
            # 원자 수가 5개 미만인 분자를 위해 패딩
            if k < 5:
                pad = torch.zeros(5 - k, device=pos.device)
                nearest_distances = torch.cat([nearest_distances, pad])
            mean_nearest = nearest_distances.mean().unsqueeze(-1)   # [1]

            # 2. 거리 분포 히스토그램 (0~5 Å, 10 bin)
            if non_self_distances.size(0) > 0:
                hist = torch.histc(non_self_distances, bins=10, min=0.0, max=5.0)
                hist_sum = hist.sum()
                if hist_sum > 0:
                    hist = hist / hist_sum   # 정규화
            else:
                hist = torch.zeros(10, device=pos.device)

            # 3. 인코딩 후 결합
            nearest_encoded = self.dist_encoder(mean_nearest)           # [hidden//2]
            hist_encoded    = self.dist_distribution_encoder(
                                  hist.unsqueeze(0)).squeeze(0)          # [hidden//2]
            combined = torch.cat([nearest_encoded, hist_encoded], dim=-1)  # [hidden]
            dist_features_list.append(combined)

        dist_features = torch.stack(dist_features_list, dim=0)   # [전체 원자 수, hidden]

        # 노드 특성과 거리 feature 결합
        x = torch.cat([x, dist_features], dim=-1)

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
            x_sum  = global_add_pool(x, batch)
            x_mean = global_mean_pool(x, batch)
            x = torch.cat([x_sum, x_mean], dim=1)

        x = self.fc(x)
        # 물리적 제약 조건: 크로스 섹션은 음수가 될 수 없음
        x = F.relu(x)
        return x
