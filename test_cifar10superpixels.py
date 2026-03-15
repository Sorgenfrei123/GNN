import torch
from torch_geometric.datasets import GNNBenchmarkDataset

# 检查 GNN 数据集
dataset = GNNBenchmarkDataset(root='./data', name='CIFAR10', split='train')
print(f"图数据集长度: {len(dataset)}")
print(f"第一个图的结构: {dataset[0]}") 
# 预期输出类似: Data(x=[117, 5], edge_index=[2, 1156], y=[1], pos=[117, 2])