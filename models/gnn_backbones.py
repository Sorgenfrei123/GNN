import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, SAGEConv
import torch.nn as nn

class GNNBackbone(nn.Module):
    def __init__(self, in_channels, hidden_channels, backbone_type='GAT', num_layers=4):
        super().__init__()
        self.backbone_type = backbone_type
        self.layers = nn.ModuleList()
        
        # 第一层
        if backbone_type == 'GAT':
            self.layers.append(GATConv(in_channels, hidden_channels // 4, heads=4))
        elif backbone_type == 'GCN':
            self.layers.append(GCNConv(in_channels, hidden_channels))
        elif backbone_type == 'GraphSAGE':
            self.layers.append(SAGEConv(in_channels, hidden_channels))

        # 隐藏层(叠加深度)
        for _ in range(num_layers - 2):
            if backbone_type == 'GAT':
                self.layers.append(GATConv(hidden_channels, hidden_channels // 4, heads=4))
            elif backbone_type == 'GCN':
                self.layers.append(GCNConv(hidden_channels, hidden_channels))
            elif backbone_type == 'GraphSAGE':
                self.layers.append(SAGEConv(hidden_channels, hidden_channels))

        # 最后一层(保持维度)
        if backbone_type == 'GAT':
            self.layers.append(GATConv(hidden_channels, hidden_channels // 4, heads=4))
        else:
            self.layers.append(self.layers[-1].__class__(hidden_channels, hidden_channels))

    def forward(self, x, edge_index):
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=0.2, training=self.training)
        return x