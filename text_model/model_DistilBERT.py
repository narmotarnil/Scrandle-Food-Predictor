import torch
import torch.nn as nn
from transformers import DistilBertModel

class TextExtractor(nn.Module):
    def __init__(self, embedding_dim=512):
        """
        embedding_dim: Must be 512 to perfectly match your ConvNeXt output!
        """
        super().__init__()
        
        # 1. Load pre-trained DistilBERT (The NLP Brain)
        self.bert = DistilBertModel.from_pretrained('distilbert-base-uncased')
        
        # 2. Transfer Learning: Freeze most layers to retain general English knowledge
        for param in self.bert.parameters():
            param.requires_grad = False
            
        # Unfreeze ONLY the last 2 layers to learn specific food-related preferences
        for param in self.bert.transformer.layer[-2:].parameters():
            param.requires_grad = True
            
        # 3. Dimensionality Projection
        # DistilBERT naturally outputs a 768-dimensional vector. 
        # We MUST project it down to 512 to match the visual model for Late-Fusion.
        self.projector = nn.Sequential(
            nn.Linear(768, embedding_dim),
            nn.ReLU(),
            nn.Dropout(p=0.3)
        )

    def forward(self, input_ids, attention_mask):
        # Pass the tokenized text through DistilBERT
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        
        # Extract the [CLS] token representation (which summarizes the whole sentence)
        pooled_output = outputs.last_hidden_state[:, 0] 
        
        # Project from 768 down to 512
        return self.projector(pooled_output)