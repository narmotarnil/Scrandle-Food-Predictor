import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import numpy as np

# Import your custom modules
from dataset import ScrandleDataset
from model_convnext import ConvNeXtExtractor

# --- 1. Baseline Model Wrapper ---
# We wrap your feature extractor and add a simple classifier on top for this Baseline test
class BaselineImageModel(nn.Module):
    def __init__(self, extractor, embedding_dim=512):
        super().__init__()
        self.extractor = extractor
        # Add a final linear layer mapping the feature vector to a single value (for binary classification)
        self.classifier = nn.Linear(embedding_dim, 1)

    def forward(self, x):
        features = self.extractor(x)
        output = self.classifier(features)
        return output.squeeze(1) # Squeeze from [Batch, 1] to [Batch]

# --- 2. Configuration & Hyperparameters ---
BATCH_SIZE = 32
NUM_EPOCHS = 5
LEARNING_RATE = 1e-4

# Setup device to use Apple Silicon GPU (MPS)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

# --- 3. Data Preparation ---
# Standard ImageNet preprocessing required for ConvNeXt
transform = transforms.Compose([
    transforms.Resize(236),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

print("Loading dataset and splitting...")
full_dataset = ScrandleDataset(csv_file='master_dataset.csv', transform=transform)

total_size = len(full_dataset)
train_size = int(0.8 * total_size)
val_size = int(0.1 * total_size)
test_size = total_size - train_size - val_size

train_dataset, val_dataset, test_dataset = random_split(
    full_dataset, 
    [train_size, val_size, test_size],
    generator=torch.Generator().manual_seed(42)
)

# Create DataLoaders
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# --- 4. Model, Loss, and Optimizer Setup ---
print("Initializing model...")
base_extractor = ConvNeXtExtractor(embedding_dim=512)
model = BaselineImageModel(extractor=base_extractor, embedding_dim=512).to(device)

# Binary Cross Entropy with Logits (combines Sigmoid and BCE for better numerical stability)
criterion = nn.BCEWithLogitsLoss()
# Only optimize the parameters that require gradients (the unfrozen top layers)
optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE)

# --- 5. Training Loop ---
print("Starting training...")
for epoch in range(NUM_EPOCHS):
    model.train()
    running_loss = 0.0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
    avg_train_loss = running_loss / len(train_loader)
    print(f"Epoch [{epoch+1}/{NUM_EPOCHS}] | Train Loss: {avg_train_loss:.4f}")

# --- 6. Final Evaluation on Test Set ---
print("\n" + "="*40)
print("Running Final Test on locked 10% dataset...")
model.eval()

all_labels = []
all_probs = []
all_preds = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        
        outputs = model(images)
        # Apply Sigmoid to convert logits to probabilities (0.0 to 1.0)
        probs = torch.sigmoid(outputs).cpu().numpy()
        preds = (probs > 0.5).astype(int)
        
        all_labels.extend(labels.numpy())
        all_probs.extend(probs)
        all_preds.extend(preds)

# Calculate final metrics
test_acc = accuracy_score(all_labels, all_preds)
test_f1 = f1_score(all_labels, all_preds)
test_auc = roc_auc_score(all_labels, all_probs)

print("Final Test Results (ConvNeXt Baseline 1):")
print(f"Test Accuracy: {test_acc:.4f}")
print(f"Test F1 Score: {test_f1:.4f}")
print(f"Test ROC-AUC:  {test_auc:.4f}")
print("="*40)