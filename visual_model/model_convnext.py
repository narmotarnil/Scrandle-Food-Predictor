import torch
import torch.nn as nn
from torchvision import models
import ssl

ssl._create_default_https_context = ssl._create_unverified_context

class ConvNeXtExtractor(nn.Module):
    def __init__(self, embedding_dim=512):
        """
        embedding_dim: Length of the output feature vector.
        Must match the EfficientNet-V2 output for late-fusion!
        """
        super().__init__()
        
        # 1. Load pre-trained model
        self.backbone = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT)
        
        # 2. Freeze foundational layers (Retain general edge/color detection)
        for param in self.backbone.features[:-2].parameters():
            param.requires_grad = False
            
        # 3. Replace classification head with a feature vector output head
        in_features = self.backbone.classifier[2].in_features
        self.backbone.classifier[2] = nn.Sequential(
            nn.Linear(in_features, embedding_dim),
            nn.ReLU(),
            # Heavy Dropout (40%) to prevent memorizing arbitrary user preferences
            nn.Dropout(p=0.4) 
        )

    def forward(self, x):
        # Output is a condensed feature vector, not a class prediction
        return self.backbone(x)