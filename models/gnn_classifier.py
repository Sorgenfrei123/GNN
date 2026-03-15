import torch.nn as nn
import torch.nn.functional as F
from .gnn_backbones import GNNBackbone
from .gnn_pooling import GraphPooler
from utils.timer import CUDATimer

class GNNClassifier(nn.Module):
    def __init__(self, in_channels, hidden_channels=512, num_classes=10, 
                 backbone_type='GAT', pool_type='diff_pool', device='cuda'):
        super().__init__()
        # 骨干网络
        self.backbone = GNNBackbone(in_channels, hidden_channels, backbone_type, num_layers=4)
        
        # 池化层
        self.pooler = GraphPooler(hidden_channels, pool_type)
        
        # 分类器：3层MLP
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Linear(hidden_channels // 2, num_classes)
        )
        
        self.timer = CUDATimer(device)
        self.time_stats = {'backbone_ms': 0.0, 'pool_ms': 0.0}

    def forward(self, x, edge_index, batch, record_time=False):
        if record_time: self.timer.start()
        x = self.backbone(x, edge_index)
        if record_time: self.time_stats['backbone_ms'] = self.timer.stop()
        
        if record_time: self.timer.start()
        x_graph, link_loss, ent_loss = self.pooler(x, edge_index, batch)
        if record_time: self.time_stats['pool_ms'] = self.timer.stop()
        
        out = self.classifier(x_graph)
        return out, link_loss, ent_loss