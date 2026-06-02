import torch
import torch.nn as nn
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
from transformers import DistilBertModel

class ScrandleFusionRegressor(nn.Module):
    def __init__(self, freeze_vision_base=True, freeze_text_base=True):
        super(ScrandleFusionRegressor, self).__init__()
        
        # ==========================================
        # 1. VISION BACKBONE: ConvNeXt-Tiny
        # ==========================================
        # Load pre-trained model
        self.vision_model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
        
        # FREEZING FOUNDATIONAL LAYERS (Per your ECS111 Proposal)
        if freeze_vision_base:
            for param in self.vision_model.parameters():
                param.requires_grad = False
            
            # Unfreeze the final two stages and the classifier head for fine-tuning
            for param in self.vision_model.features[6:].parameters():
                param.requires_grad = True
            for param in self.vision_model.classifier.parameters():
                param.requires_grad = True
                
        # Remove the final classification node to extract the raw 768-dimensional feature vector
        self.vision_model.classifier[2] = nn.Identity() 
        
        # ==========================================
        # 2. TEXT BACKBONE: DistilBERT
        # ==========================================
        self.text_model = DistilBertModel.from_pretrained("distilbert-base-uncased")
        
        # Optional: Freeze the text model if you don't have enough VRAM to fine-tune both simultaneously
        if freeze_text_base:
            for param in self.text_model.parameters():
                param.requires_grad = False
            # Unfreeze the last transformer block for fine-tuning
            for param in self.text_model.transformer.layer[-1].parameters():
                param.requires_grad = True
        
        # ==========================================
        # 3. FUSION MLP (Regression Head)
        # ==========================================
        # Input Size: 768 (Vision) + 768 (Text) + 1 (Price) = 1537
        self.mlp = nn.Sequential(
            nn.Linear(1537, 512),
            nn.GELU(),             # Smooth activation to match ConvNeXt's internal math
            nn.Dropout(0.4),       # 40% Heavy Dropout (Per your proposal)
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(128, 1)      # Single node output for Continuous Regression (No Sigmoid)
        )

    def forward(self, images, input_ids, attention_mask, prices):
        # A. Extract Visual Features
        v_image = self.vision_model(images)
        
        # B. Extract Text Features
        text_outputs = self.text_model(input_ids=input_ids, attention_mask=attention_mask)
        # Grab the [CLS] token from the final hidden state as the caption summary
        v_text = text_outputs.last_hidden_state[:, 0, :] 
        
        # Ensure price tensor is strictly shape (batch_size, 1) for concatenation
        prices = prices.view(-1, 1)

        # C. Apply Explicit Human-Logic Weights (93% Image / 2% Text / 5% Price)
        v_image_weighted = v_image * 0.93
        v_text_weighted = v_text * 0.02
        v_price_weighted = prices * 0.05
        
        # D. Multimodal Late Fusion (Concatenation)
        v_fused = torch.cat((v_image_weighted, v_text_weighted, v_price_weighted), dim=1)
        
        # E. Final Prediction
        predicted_percentage = self.mlp(v_fused)
        
        return predicted_percentage