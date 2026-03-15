import os
import torch
import argparse
import json
from torch_geometric.datasets import GNNBenchmarkDataset
from torch_geometric.loader import DataLoader
from models.gnn_classifier import GNNClassifier
from utils.metrics import calculate_accuracy, set_seed
from utils.early_stopping import EarlyStopping

def train_gnn(args):
    # 环境准备
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if not os.path.exists('logs'): os.makedirs('logs')
    if not os.path.exists('checkpoints'): os.makedirs('checkpoints')

    # 数据加载
    train_dataset = GNNBenchmarkDataset(root='./data', name='CIFAR10', split='train')
    test_dataset = GNNBenchmarkDataset(root='./data', name='CIFAR10', split='test')
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # 模型初始化
    model = GNNClassifier(
        in_channels=train_dataset.num_node_features,
        hidden_channels=args.hidden_channels,
        num_classes=10,
        backbone_type=args.backbone,
        pool_type=args.pool,
        device=device
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    criterion = torch.nn.CrossEntropyLoss()

    history = {
        'train_loss': [],
        'test_acc': []
    }

    save_path = f"checkpoints/gnn_{args.backbone}_{args.pool}_best.pth"
    early_stopping = EarlyStopping(patience=20, verbose=True, save_path=save_path)

    print(f">>> 开始实验: {args.backbone} + {args.pool}")

    # 训练循环
    for epoch in range(args.epochs):
        # 训练
        model.train()
        total_train_loss = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out, link_loss, ent_loss = model(batch.x, batch.edge_index, batch.batch, record_time=False)
            loss = criterion(out, batch.y) + link_loss + ent_loss
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()

        # 验证/测试
        model.eval()
        epoch_val_loss = 0
        epoch_val_acc = 0
        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(device)
                out, l_loss, e_loss = model(batch.x, batch.edge_index, batch.batch, record_time=False)
                epoch_val_loss += (criterion(out, batch.y) + l_loss + e_loss).item()
                epoch_val_acc += calculate_accuracy(out, batch.y)

        # 数据对齐与保存
        avg_train_loss = total_train_loss / len(train_loader)
        avg_val_loss = epoch_val_loss / len(test_loader)
        avg_val_acc = epoch_val_acc / len(test_loader)

        history['train_loss'].append(avg_train_loss)
        history['test_acc'].append(avg_val_acc)

        print(f"Epoch {epoch+1:03d} | Train Loss: {avg_train_loss:.4f} | Test Acc: {avg_val_acc:.4f}")

        # 早停与调度
        scheduler.step(avg_val_loss)
        early_stopping(avg_val_loss, model)
        if early_stopping.early_stop:
            print("Early stopping triggered.")
            break

    # 日志保存
    log_name = f"logs/history_{args.backbone}_{args.pool}.json"
    with open(log_name, 'w') as f:
        json.dump(history, f, indent=4)
    print(f">>> 实验完成！日志已存入: {log_name}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--backbone', type=str, default='GAT')
    parser.add_argument('--pool', type=str, default='diff_pool')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--hidden_channels', type=int, default=128)
    args = parser.parse_args()
    train_gnn(args)