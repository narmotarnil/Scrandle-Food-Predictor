import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from transformers import DistilBertTokenizer
import numpy as np
import ssl

# 1. Bypass SSL verification (To prevent Mac from blocking the Tokenizer download)
ssl._create_default_https_context = ssl._create_unverified_context

# 2. Import your modularized Text Extractor!
from model_DistilBERT import TextExtractor

# --- 1. Text Dataset Builder ---
class ScrandleTextDataset(Dataset):
    def __init__(self, csv_file, tokenizer, max_length=32):
        self.data_frame = pd.read_csv(csv_file)
        self.tokenizer = tokenizer
        self.max_length = max_length

        # Clean data and calculate median (Same logical boundary as the vision model)
        self.data_frame['scran_percentage'] = (
            self.data_frame['scran_percentage']
            .astype(str)
            .str.replace('%', '')
            .astype(float) / 100.0
        )
        self.median_value = self.data_frame['scran_percentage'].median()
        
        # Binarization
        self.data_frame['label'] = (self.data_frame['scran_percentage'] > self.median_value).astype(int)

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        # Extract the caption column
        text = str(self.data_frame.iloc[idx]['caption'])
        label = torch.tensor(self.data_frame.iloc[idx]['label'], dtype=torch.float32)

        # The Translator: Convert words to number tokens
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        input_ids = encoding['input_ids'].flatten()
        attention_mask = encoding['attention_mask'].flatten()

        return input_ids, attention_mask, label

# --- 2. Baseline Text Model Wrapper ---
class BaselineTextModel(nn.Module):
    def __init__(self, extractor, embedding_dim=512):
        super().__init__()
        self.extractor = extractor
        # Final classification head for the binary decision
        self.classifier = nn.Linear(embedding_dim, 1)

    def forward(self, input_ids, attention_mask):
        features = self.extractor(input_ids, attention_mask)
        output = self.classifier(features)
        return output.squeeze(1)

# --- 3. Configuration & Hyperparameters ---
BATCH_SIZE = 32
NUM_EPOCHS = 5
LEARNING_RATE = 5e-5 # NLP models usually need a slightly smaller learning rate than Vision models

# Setup Apple Silicon GPU (MPS)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

# --- 4. Data Preparation ---
print("Downloading Tokenizer and loading dataset...")
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
full_dataset = ScrandleTextDataset(csv_file='master_dataset.csv', tokenizer=tokenizer)

# EXACT same 80/10/10 split logic with seed 42 to ensure fair comparison
total_size = len(full_dataset)
train_size = int(0.8 * total_size)
val_size = int(0.1 * total_size)
test_size = total_size - train_size - val_size

train_dataset, val_dataset, test_dataset = random_split(
    full_dataset, 
    [train_size, val_size, test_size],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# --- 5. Model, Loss, and Optimizer Setup ---
print("Initializing DistilBERT model...")
base_extractor = TextExtractor(embedding_dim=512)
model = BaselineTextModel(extractor=base_extractor, embedding_dim=512).to(device)

criterion = nn.BCEWithLogitsLoss()
optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE)

# --- 6. Training Loop ---
print("Starting NLP training...")
for epoch in range(NUM_EPOCHS):
    model.train()
    running_loss = 0.0
    
    for input_ids, attention_mask, labels in train_loader:
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(input_ids, attention_mask)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
    avg_train_loss = running_loss / len(train_loader)
    print(f"Epoch [{epoch+1}/{NUM_EPOCHS}] | Train Loss: {avg_train_loss:.4f}")

# --- 7. Final Evaluation ---
print("\n" + "="*40)
print("Running Final Test on locked 10% textual dataset...")
model.eval()

all_labels = []
all_probs = []
all_preds = []

with torch.no_grad():
    for input_ids, attention_mask, labels in test_loader:
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        
        outputs = model(input_ids, attention_mask)
        probs = torch.sigmoid(outputs).cpu().numpy()
        preds = (probs > 0.5).astype(int)
        
        all_labels.extend(labels.numpy())
        all_probs.extend(probs)
        all_preds.extend(preds)

test_acc = accuracy_score(all_labels, all_preds)
test_f1 = f1_score(all_labels, all_preds)
test_auc = roc_auc_score(all_labels, all_probs)

print("Final Test Results (DistilBERT Baseline 2):")
print(f"Test Accuracy: {test_acc:.4f}")
print(f"Test F1 Score: {test_f1:.4f}")
print(f"Test ROC-AUC:  {test_auc:.4f}")
print("="*40)