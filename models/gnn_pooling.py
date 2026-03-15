import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool, global_add_pool, dense_diff_pool
from torch_geometric.utils import to_dense_batch, to_dense_adj
from torch_geometric.nn import GCNConv

class DiffPoolLayer(nn.Module):
    def __init__(self, in_channels, num_clusters=32): 
        super().__init__()

        self.assign_gnn1 = GCNConv(in_channels, in_channels)
        self.assign_gnn2 = GCNConv(in_channels, num_clusters)
        
    def forward(self, x, edge_index, batch):
        # 生成分配矩阵 S (通过深层 GNN)
        s = self.assign_gnn1(x, edge_index)
        s = F.relu(s)
        s = self.assign_gnn2(s, edge_index)
        
        #转换格式
        x_dense, mask = to_dense_batch(x, batch)
        adj_dense = to_dense_adj(edge_index, batch)
        s_dense, _ = to_dense_batch(s, batch)
        
        # DiffPool降维
        x_pooled, adj_pooled, link_loss, ent_loss = dense_diff_pool(x_dense, adj_dense, s_dense, mask)
        
        # 最终池化为向量
        out = x_pooled.mean(dim=1) 
        return out, link_loss, ent_loss

class GraphPooler(nn.Module):
    def __init__(self, in_channels, pool_type='diff_pool'):
        super().__init__()
        self.pool_type = pool_type
        if pool_type == 'diff_pool':
            self.diff_pool = DiffPoolLayer(in_channels, num_clusters=32)

    def forward(self, x, edge_index, batch):
        link_loss, ent_loss = 0, 0
        if self.pool_type == 'mean_pool':
            out = global_mean_pool(x, batch)
        elif self.pool_type == 'sum_pool':
            out = global_add_pool(x, batch)
        elif self.pool_type == 'diff_pool':
            out, link_loss, ent_loss = self.diff_pool(x, edge_index, batch)
        return out, link_loss, ent_loss