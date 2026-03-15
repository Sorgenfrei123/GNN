import os
import shutil
from torchvision import datasets
from torch_geometric.datasets import GNNBenchmarkDataset

def setup_data():
    data_path = './data'
    
    # 1.下载标准 CIFAR10 
    print("--- 步骤 1: 正在准备 CIFAR10 原始图像 ---")
    datasets.CIFAR10(root=data_path, train=True, download=True)
    datasets.CIFAR10(root=data_path, train=False, download=True)

    # 2. 载 CIFAR10-Superpixels
    print("\n--- 步骤 2: 正在准备 CIFAR10-Superpixels 图数据集 ---")
    raw_file = os.path.join(data_path, 'CIFAR10/raw/CIFAR10_v2.zip')
    
    try:
        GNNBenchmarkDataset(root=data_path, name='CIFAR10', split='train')
        GNNBenchmarkDataset(root=data_path, name='CIFAR10', split='test')
        print("\n 数据集准备就绪")
    except Exception as e:
        print(f"\n 下载失败: {e}")

if __name__ == "__main__":
    setup_data()