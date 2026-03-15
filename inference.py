import torch
import argparse
from torch_geometric.datasets import GNNBenchmarkDataset
from torch_geometric.loader import DataLoader as GNNDataLoader
from torchvision import datasets, transforms
from torch.utils.data import DataLoader as BaselineDataLoader
from models.gnn_classifier import GNNClassifier
from models.baselines import get_baseline_model
from utils.metrics import calculate_accuracy

def run_performance_test(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if args.task == 'gnn':
        dataset = GNNBenchmarkDataset(root='./data', name='CIFAR10', split='test')
        loader = GNNDataLoader(dataset, batch_size=args.batch_size, shuffle=False)
        model = GNNClassifier(in_channels=dataset.num_node_features, 
                              hidden_channels=args.hidden_channels, 
                              num_classes=10, 
                              backbone_type=args.backbone, 
                              pool_type=args.pool, 
                              device=device)
    else:
        size = 128 if args.model_name == 'vit_tiny' else 32
        transform = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                                        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        dataset = datasets.CIFAR10(root='./data', train=False, transform=transform)
        loader = BaselineDataLoader(dataset, batch_size=args.batch_size, shuffle=False)
        model = get_baseline_model(args.model_name, num_classes=10)

    model.load_state_dict(torch.load(args.weights_path, map_location=device))
    model = model.to(device).eval()

    total_acc = 0
    total_time = 0
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    print(f"\n--- 性能评估: {args.weights_path} (维度: {args.hidden_channels if args.task=='gnn' else 'N/A'}) ---")
    
    with torch.no_grad():
        for batch in loader:
            start_event.record()
            if args.task == 'gnn':
                batch = batch.to(device)
                out, _, _ = model(batch.x, batch.edge_index, batch.batch, record_time=True)
                labels = batch.y
            else:
                inputs, labels = batch[0].to(device), batch[1].to(device)
                out = model(inputs)
            end_event.record()
            torch.cuda.synchronize()
            total_time += start_event.elapsed_time(end_event)
            total_acc += calculate_accuracy(out, labels)

    num_batches = len(loader)
    print(f"最终测试准确率: {total_acc / num_batches:.4f}")
    print(f"平均推理耗时 (Batch): {total_time / num_batches:.2f} ms")
    if args.task == 'gnn':
        print("\n--- GNN 组件耗时分解 (单位: ms) ---")
        for stage, t in model.time_stats.items():
            # 计算在该阶段消耗的平均时间
            avg_stage_time = t / num_batches
            print(f"{stage}: {avg_stage_time:.2f} ms")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=str, required=True, choices=['gnn', 'baseline'])
    parser.add_argument('--weights_path', type=str, required=True)
    parser.add_argument('--backbone', type=str, default='GAT')
    parser.add_argument('--pool', type=str, default='diff_pool')
    parser.add_argument('--model_name', type=str, default='resnet18')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--hidden_channels', type=int, default=512)
    run_performance_test(parser.parse_args())