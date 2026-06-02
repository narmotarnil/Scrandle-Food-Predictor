import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import time
from tqdm import tqdm
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

'''
loads a single image
applies MobileNet preprocessing
returns image tensor
returns normalized target (0–1)
'''

class ScranDataset(Dataset):
    """
    Dataset for MobileNet regression.

    Input:
        image

    Target:
        normalized scran score (0-1)

    Example:
        image -> 0.716
    """

    def __init__(self, dataframe):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_path = row["image_path"]
        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)
        target = torch.tensor(row["target"], dtype=torch.float32)
        return {"image": image, "target": target}




''' 
MobileNetV3 Small
Why MobileNet?
- lightweight
- fast
- pretrained on ImageNet

Original MobileNet predicts 1000 ImageNet classes.

Remove the classifier and replace it with: 576 -> 128 -> 1

Final output: single number between 0 and 1 representing predicted Scran percentage.
'''
class MobileNetRegressor(nn.Module):

    def __init__(self):
        super().__init__()

        # ----------------------------------------------------
        # Load pretrained MobileNetV3 Small
        # ----------------------------------------------------

        self.backbone = models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
        )

        # ----------------------------------------------------
        # Remove ImageNet classifier
        # ----------------------------------------------------

        in_features = self.backbone.classifier[0].in_features

        # ----------------------------------------------------
        # New regression head
        # ----------------------------------------------------

        self.backbone.classifier = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(128, 1),

            # constrain output to [0,1]
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.backbone(x)


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    start_time = time.time()

    for batch in tqdm(loader, desc="Training", leave=False):
        images = batch["image"].to(device)
        targets = batch["target"].to(device).unsqueeze(1)

        preds = model(images)
        loss = criterion(preds, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

    epoch_time = time.time() - start_time
    return running_loss / len(loader.dataset), epoch_time


def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    start_time = time.time()

    for batch in tqdm(loader, desc="Validation", leave=False):
        images = batch["image"].to(device)
        targets = batch["target"].to(device).unsqueeze(1)

        preds = model(images)
        loss = criterion(preds, targets)

        running_loss += loss.item() * images.size(0)

    epoch_time = time.time() - start_time
    return running_loss / len(loader.dataset), epoch_time




def main():
    # Load Data
    train_df = pd.read_csv("train.csv")
    val_df = pd.read_csv("val.csv")
    test_df = pd.read_csv("test.csv")

    # Create Datasets
    train_dataset = ScranDataset(train_df)
    val_dataset = ScranDataset(val_df)
    test_dataset = ScranDataset(test_df)

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

    # Create DataLoaders
    BATCH_SIZE = 32
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # Model Setup
    model = MobileNetRegressor()
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(DEVICE)

    '''
    Regression setup

    Loss: Mean Squared Error
    Optimizer: AdamW
    Learning rate:
    1e-4 is conservative and stable
    for transfer learning.
    '''
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)

    print("Model ready.")

    # Training Loop
    best_val_loss = float('inf')
    num_epochs = 10  # You can adjust this

    for epoch in range(num_epochs):
        train_loss, train_time = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE)
        val_loss = evaluate(model, val_loader, criterion, DEVICE)

        print(f"Epoch {epoch+1}/{num_epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Time: {train_time:.2f}s")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "best_model.pt")
            print("Saved best model.")

    # Save final model
    torch.save(model.state_dict(), "final_model.pt")
    print("Saved final model.")

if __name__ == "__main__":
    main()