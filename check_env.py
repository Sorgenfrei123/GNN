import torch
import torch_geometric
from torchvision import datasets, transforms
from torch_geometric.datasets import GNNBenchmarkDataset
from torch_geometric.nn import GATConv, dense_diff_pool
import timm

def check_everything():
    print("环境验证")
    print(f"PyTorch 版本: {torch.__version__}")
    print(f"CUDA 是否可用: {torch.cuda.is_available()}")
    print(f"PyG 版本: {torch_geometric.__version__}")
    
    print("\n Baseline模型库验证")
    try:
        # 是否能创建ViT-Tiny
        model = timm.create_model('vit_tiny_patch16_224', pretrained=False)
        print("ViT-Tiny (timm) 库加载成功")
    except Exception as e:
        print(f"timm 库加载异常: {e}")

    print("\n--- 3. 数据集结构验证 ---")
    try:
        # 验证CIFAR10-Superpixels
        dataset = GNNBenchmarkDataset(root='./data', name='CIFAR10', split='train')
        data = dataset[0]
        print(f"CIFAR10-Superpixels 读取成功!")
        print(f"   图属性: 节点特征维度={data.x.shape[1]}, 类别数={dataset.num_classes}")
    except Exception as e:
        print(f"数据集读取失败: {e}")

    print("\n--- 4. 核心算子验证 (GAT & DiffPool) ---")
    try:
        # 测试 GAT
        x = torch.randn(8, 16) 
        edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)
        gat = GATConv(16, 32, heads=1)
        out = gat(x, edge_index)
        print("GATConv 运行正常")
        print("dense_diff_pool 算子定位成功")
        
    except Exception as e:
        print(f"算子运行异常: {e}")

if __name__ == "__main__":
    check_everything()