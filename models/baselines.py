import torch
import torchvision.models as models
from torchvision.models.vision_transformer import VisionTransformer

def get_baseline_model(model_name, num_classes=10, use_pretrained=False):
    """
    获取基准模型
    :param model_name: 'resnet18' 或 'vit_tiny'
    :param use_pretrained: 是否使用预训练权重。
    """
    if model_name == 'resnet18':
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if use_pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
        
    elif model_name == 'vit_tiny':
        # 手动构建ViT-Tiny
        if use_pretrained:
            print("torchvision 官方没有提供 ViT-Tiny 的预训练权重，将从零开始训练。")
        
        model = VisionTransformer(
            image_size=128,     
            patch_size=16,
            num_layers=12,
            num_heads=3,
            hidden_dim=192,
            mlp_dim=768,
            num_classes=num_classes
        )
        
    else:
        raise ValueError(f"不支持的模型类型: {model_name}")
        
    return model