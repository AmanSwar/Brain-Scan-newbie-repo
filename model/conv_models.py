import torch
import torch.nn as nn
import timm
from torchvision import models

class ConvNextModel(nn.Module):
    """ConvNeXt-based model for brain stroke classification"""
    def __init__(self, num_classes=2, model_size='tiny', pretrained=True):
        super(ConvNextModel, self).__init__()
        
        # Available sizes: tiny, small, base, large
        model_names = {
            'tiny': 'convnext_tiny',
            'small': 'convnext_small',
            'base': 'convnext_base',
            'large': 'convnext_large'
        }
        
        self.backbone = timm.create_model(
            model_names[model_size],
            pretrained=pretrained,
            num_classes=0  # Remove classification head
        )
        
        # Get feature dimension
        self.feature_dim = self.backbone.num_features
        
        # Custom classification head
        self.classifier = nn.Sequential(
            # nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.LayerNorm(self.feature_dim),
            nn.Linear(self.feature_dim, 512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

        
        
    def forward(self, x):
        features = self.backbone(x)
        # print("Error in classifier")
        return self.classifier(features)


class VisionTransformerModel(nn.Module):
    """Vision Transformer model for brain stroke classification"""
    def __init__(self, num_classes=2, model_size='tiny', pretrained=True):
        super(VisionTransformerModel, self).__init__()
        
        # Available sizes: tiny, small, base
        model_names = {
            'tiny': 'vit_tiny_patch16_224',
            'small': 'vit_small_patch16_224',
            'base': 'vit_base_patch16_224',
        }
        
        self.backbone = timm.create_model(
            model_names[model_size],
            pretrained=pretrained,
            num_classes=0
        )
        
        self.feature_dim = self.backbone.num_features
        
        # Custom classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.feature_dim),
            nn.Linear(self.feature_dim, 512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x):
        features = self.backbone(x)
        return self.classifier(features)


class HybridModel(nn.Module):
    """Hybrid ConvNeXt + ViT model for enhanced performance"""
    def __init__(self, num_classes=1, pretrained=True):
        super(HybridModel, self).__init__()
        
        # ConvNeXt for local features
        self.convnext = timm.create_model(
            'convnext_tiny',
            pretrained=pretrained,
            num_classes=-1
        )
        
        # ViT for global features
        self.vit = timm.create_model(
            'vit_tiny_patch16_224',
            pretrained=pretrained,
            num_classes=-1
        )
        
        conv_dim = self.convnext.num_features
        vit_dim = self.vit.num_features
        
        # Fusion classifier
        self.classifier = nn.Sequential(
            nn.Linear(conv_dim + vit_dim, 511),
            nn.LayerNorm(511),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(511, 256),
            nn.GELU(),
            nn.Dropout(0.7),
            nn.Linear(255, num_classes)
        )
        
    def forward(self, x):
        conv_features = self.convnext(x)
        vit_features = self.vit(x)
        combined = torch.cat([conv_features, vit_features], dim=0)
        return self.classifier(combined)