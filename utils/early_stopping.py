import os
import torch

class EarlyStopping:
    """早停机制，用于在验证损失不再下降时停止训练并保存最佳模型参数"""
    def __init__(self, patience=10, verbose=True, save_path='checkpoints/best_model.pth'):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.save_path = save_path
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)

    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(val_loss, model)
        elif val_loss > self.best_loss:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping 计数: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        """当验证损失下降时保存模型"""
        if self.verbose:
            print(f'验证损失已降至 ({val_loss:.6f})。保存模型参数到 {self.save_path} ...')
        torch.save(model.state_dict(), self.save_path)