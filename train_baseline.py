import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from models.baselines import get_baseline_model
from utils.metrics import calculate_accuracy, set_seed
from utils.early_stopping import EarlyStopping
import argparse

def train_baseline(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    size = 128 if args.model == 'vit_tiny' else 32
    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    train_loader = DataLoader(datasets.CIFAR10('./data', train=True, download=True, transform=transform), batch_size=64, shuffle=True)
    test_loader = DataLoader(datasets.CIFAR10('./data', train=False, transform=transform), batch_size=64)

    model = get_baseline_model(args.model, num_classes=10, use_pretrained=args.pretrained).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    criterion = torch.nn.CrossEntropyLoss()
    early_stopping = EarlyStopping(patience=20, save_path=f"checkpoints/baseline_{args.model}_best.pth")

    print(f"开始训练基准模型: {args.model}")
    for epoch in range(args.epochs):
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(inputs), labels)
            loss.backward()
            optimizer.step()
        
        model.eval()
        val_loss, val_acc = 0, 0
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                val_loss += criterion(outputs, labels).item()
                val_acc += calculate_accuracy(outputs, labels)
        
        avg_val_loss = val_loss / len(test_loader)
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1}: Val Loss={avg_val_loss:.4f}, Val Acc={val_acc/len(test_loader):.4f}, LR={current_lr}")
        
        # 调度器与早停逻辑
        scheduler.step(avg_val_loss)
        early_stopping(avg_val_loss, model)
        if early_stopping.early_stop: break

if __name__ == '__main__':
    set_seed(42)
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='resnet18')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--pretrained', action='store_true', help='是否使用预训练权重')
    train_baseline(parser.parse_args())