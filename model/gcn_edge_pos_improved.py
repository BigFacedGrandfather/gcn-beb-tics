import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, SAGEConv, ResGatedGraphConv, global_mean_pool, global_add_pool


class GCNEdgePosImproved(nn.Module):
    """
    개선된 Edge_index와 pos를 함께 사용하는 GCN 모델
    - 분자 내부 원자 간 상대좌표만 사용 (배치 내 다른 분자 원자 제외)
    - 좌표 변환 불변성 보장 (분자 중심을 원점으로 이동)
    - 물리적 제약 조건 고려

    [수정 내역]
    - 버그 수정 (relative_pos 루프): `pos - pos[i:i+1]` 가 배치 내 모든 원자
      (다른 분자 포함) 와의 상대좌표를 계산하던 문제를 batch 텐서를 이용해
      같은 분자 원자끼리만 계산하도록 수정함.
    - 중심 좌표 계산(mol_centers)은 기존 코드가 이미 올바르게 batch 기반으로
      구현되어 있어 그대로 유지함.
    """

    def __init__(self, in_channels, hidden_channels, out_channels, drop_out, pooling_method, model_name):
        super(GCNEdgePosImproved, self).__init__()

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

        # 3D 좌표 인코딩 레이어 (분자 중심 기준 좌표)
        self.pos_encoder = nn.Sequential(
            nn.Linear(3, hidden_channels // 3),
            nn.ReLU(),
            nn.LayerNorm(hidden_channels // 3)
        )

        # 상대적 위치 관계 인코딩 (같은 분자 내 다른 원자들 평균 방향)
        self.relative_pos_encoder = nn.Sequential(
            nn.Linear(3, hidden_channels // 3),
            nn.ReLU(),
            nn.LayerNorm(hidden_channels // 3)
        )

        # 분자 중심으로부터의 거리 인코딩 (scalar)
        self.center_dist_encoder = nn.Sequential(
            nn.Linear(1, hidden_channels // 3),
            nn.ReLU(),
            nn.LayerNorm(hidden_channels // 3)
        )

        # 세 인코더 출력을 합친 차원: (hidden//3) * 3
        pos_feature_dim = (hidden_channels // 3) * 3
        self.conv1 = conv_layer(in_channels + pos_feature_dim, hidden_channels)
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

        # ── (1) 분자별 중심 좌표 계산 (기존 코드 — 이미 올바름) ────────────────
        if batch is not None:
            batch_size = batch.max().item() + 1
            centers = []
            for b in range(batch_size):
                mask = (batch == b)
                center = pos[mask].mean(dim=0)
                centers.append(center)
            centers = torch.stack(centers)       # [배치 크기, 3]
            mol_centers = centers[batch]         # [전체 원자 수, 3]
        else:
            mol_centers = pos.mean(dim=0, keepdim=True).expand(pos.size(0), -1)

        # ── (2) 분자 중심 기준 절대좌표 (좌표 변환 불변성 보장) ────────────────
        centered_pos = pos - mol_centers                          # [전체 원자 수, 3]
        pos_encoded  = self.pos_encoder(centered_pos)            # [전체 원자 수, hidden//3]

        # ── (3) 같은 분자 내 상대좌표 평균 (핵심 수정 부분) ─────────────────────
        relative_pos_list = []

        for i in range(pos.size(0)):
            # ── [핵심 수정] ───────────────────────────────────────────────
            # batch[i] 와 동일한 분자에 속한 원자만 선택
            mol_id   = batch[i]
            mol_mask = (batch == mol_id)          # 같은 분자 원자 마스크
            mol_pos  = pos[mol_mask]              # [분자 내 원자 수, 3]
            # ──────────────────────────────────────────────────────────────

            # 분자 내 다른 원자들과의 상대 위치 벡터
            relative_vectors = mol_pos - pos[i:i+1]   # [분자 내 원자 수, 3]

            # 자기 자신(거리≈0 벡터) 제외
            norms = torch.norm(relative_vectors, dim=1)
            non_self_mask = norms > 1e-6
            non_self_relative = relative_vectors[non_self_mask]

            if non_self_relative.size(0) > 0:
                avg_relative = non_self_relative.mean(dim=0)   # [3]
            else:
                avg_relative = torch.zeros(3, device=pos.device)

            relative_pos_list.append(avg_relative)

        relative_pos         = torch.stack(relative_pos_list)        # [전체 원자 수, 3]
        relative_pos_encoded = self.relative_pos_encoder(relative_pos)  # [전체 원자 수, hidden//3]

        # ── (4) 분자 중심으로부터의 거리 ──────────────────────────────────────
        center_distances    = torch.norm(centered_pos, dim=1, keepdim=True)  # [전체 원자 수, 1]
        center_dist_encoded = self.center_dist_encoder(center_distances)      # [전체 원자 수, hidden//3]

        # ── (5) 위치 feature 결합 → 노드 feature와 concatenate ───────────────
        pos_features = torch.cat(
            [pos_encoded, relative_pos_encoded, center_dist_encoded], dim=-1
        )   # [전체 원자 수, (hidden//3)*3]
        x = torch.cat([x, pos_features], dim=-1)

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
