import os
import re
import json
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from tqdm import tqdm

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import efficientnet_v2_m, EfficientNet_V2_M_Weights

from transformers import DistilBertTokenizerFast, DistilBertModel

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

"""
Multimodal Regression V2 - Tuning Notes

This version was created after comparing the single-modality baselines:

Image-only EfficientNetV2-M:
    R2 = 0.802

Caption-only DistilBERT:
    R2 = 0.523

Price-only Random Forest:
    R2 = 0.150

The first multimodal model used:
    image feature = 256 dimensions
    text feature = 128 dimensions
    price feature = 16 dimensions

Its result was:
    R2 = 0.779

Since the image-only model performed better than the first multimodal model,
I adjusted the fusion architecture to give more weight to image features and
reduce the influence of weaker text and price features.

Main changes in this version:
    1. Increased image feature size from 256 to 512.
    2. Reduced text feature size from 128 to 32.
    3. Reduced price feature size from 16 to 4.
    4. Changed fusion input dimension from 400 to 548.
    5. Lowered the learning rate from 0.0002 to 0.0001.
    6. Increased epochs from 10 to 15.
    7. Reduced dropout slightly in the fusion MLP.
    8. Changed loss function from MSELoss to SmoothL1Loss for more stable regression.

Goal:
    Improve multimodal performance by making image features dominant while still
    allowing caption and price features to provide small complementary signals.
"""

# ============================================================
# 1. Configuration
# ============================================================

CSV_PATH = "master_dataset.csv"
IMAGE_ROOT = "."

TEXT_MODEL_NAME = "distilbert-base-uncased"

BATCH_SIZE = 8
EPOCHS = 15
LR = 0.0001
IMAGE_SIZE = 224
MAX_LENGTH = 32
RANDOM_STATE = 42
NUM_WORKERS = 0

BEST_MODEL_PATH = "best_multimodal_regression_model.pth"
RESULTS_PATH = "multimodal_regression_results.json"
PREDICTIONS_PATH = "multimodal_test_predictions.csv"


# ============================================================
# 2. Cleaning Functions
# ============================================================

def clean_percentage(x):
    """
    Convert percentage strings into floats.

    Example:
        "80.4%" -> 80.4
    """
    if isinstance(x, str):
        return float(x.replace("%", "").strip())
    return float(x)


def extract_price(x):
    """
    Extract the numeric price from a price string.

    Examples:
        "ENG £6.00" -> 6.00
        "USA $7.80" -> 7.80
        "ITA €4.10" -> 4.10
    """
    numbers = re.findall(r"\d+\.?\d*", str(x))
    if len(numbers) == 0:
        return None
    return float(numbers[0])


# ============================================================
# 3. Multimodal Dataset
# ============================================================

class MultimodalFoodDataset(Dataset):
    """
    Dataset for multimodal regression.

    Inputs:
        image
        caption
        normalized price

    Target:
        scran_percentage
    """

    def __init__(self, dataframe, tokenizer, image_transform, max_length):
        self.df = dataframe.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.image_transform = image_transform
        self.max_length = max_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # -----------------------------
        # Image input
        # -----------------------------
        image_path = self.df.loc[idx, "image_path"]
        full_image_path = os.path.join(IMAGE_ROOT, image_path)

        image = Image.open(full_image_path).convert("RGB")

        if self.image_transform:
            image = self.image_transform(image)

        # -----------------------------
        # Text input
        # -----------------------------
        caption = str(self.df.loc[idx, "caption"])

        encoded = self.tokenizer(
            caption,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )

        input_ids = encoded["input_ids"].squeeze(0)
        attention_mask = encoded["attention_mask"].squeeze(0)

        # -----------------------------
        # Price input
        # -----------------------------
        price_scaled = float(self.df.loc[idx, "price_scaled"])
        price_tensor = torch.tensor([price_scaled], dtype=torch.float32)

        # -----------------------------
        # Regression target
        # -----------------------------
        target = float(self.df.loc[idx, "scran_percentage"])
        target = torch.tensor(target, dtype=torch.float32)

        return image, input_ids, attention_mask, price_tensor, target


# ============================================================
# 4. Multimodal Model
# ============================================================

class MultimodalRegressionModel(nn.Module):
    """
    Final multimodal regression model.

    Image branch:
        EfficientNetV2-M extracts visual features.

    Text branch:
        DistilBERT extracts caption features.

    Price branch:
        A small linear layer processes normalized price.

    Fusion:
        Image, text, and price features are concatenated.
        A final MLP predicts Scrandle percentage.
    """

    def __init__(self, text_model_name):
        super().__init__()

        # -----------------------------
        # Image branch: EfficientNetV2-M
        # -----------------------------
        image_weights = EfficientNet_V2_M_Weights.DEFAULT
        self.image_model = efficientnet_v2_m(weights=image_weights)

        # Freeze most EfficientNetV2 feature layers.
        for param in self.image_model.features.parameters():
            param.requires_grad = False

        # Lightly fine-tune the last two feature blocks.
        for block in self.image_model.features[-2:]:
            for param in block.parameters():
                param.requires_grad = True

        image_in_features = self.image_model.classifier[1].in_features

        # Remove the original ImageNet classifier.
        self.image_model.classifier = nn.Identity()

        # Compress image feature vector.
        self.image_projector = nn.Sequential(
            nn.Linear(image_in_features, 512),
            nn.ReLU(),
            nn.Dropout(p=0.2)
        )

        # -----------------------------
        # Text branch: DistilBERT
        # -----------------------------
        self.text_model = DistilBertModel.from_pretrained(text_model_name)

        # Freeze most DistilBERT layers.
        for param in self.text_model.parameters():
            param.requires_grad = False

        # Lightly fine-tune the last transformer layer.
        for param in self.text_model.transformer.layer[-1].parameters():
            param.requires_grad = True

        text_hidden_size = self.text_model.config.hidden_size

        # Compress text feature vector.
        self.text_projector = nn.Sequential(
            nn.Linear(text_hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(p=0.2)
        )

        # -----------------------------
        # Price branch
        # -----------------------------
        self.price_projector = nn.Sequential(
            nn.Linear(1, 4),
            nn.ReLU()
        )

        # -----------------------------
        # Fusion regression head
        # -----------------------------
        fusion_input_dim = 512 + 32 + 4

        self.fusion_mlp = nn.Sequential(
            nn.Linear(fusion_input_dim, 256),
            nn.ReLU(),
            nn.Dropout(p=0.25),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(p=0.15),
            nn.Linear(64, 1)
        )

    def forward(self, images, input_ids, attention_mask, price):
        # -----------------------------
        # Extract image features
        # -----------------------------
        image_features = self.image_model(images)
        image_features = self.image_projector(image_features)

        # -----------------------------
        # Extract text features
        # -----------------------------
        text_outputs = self.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # Use the first token hidden state as sentence representation.
        text_features = text_outputs.last_hidden_state[:, 0, :]
        text_features = self.text_projector(text_features)

        # -----------------------------
        # Process price feature
        # -----------------------------
        price_features = self.price_projector(price)

        # -----------------------------
        # Concatenate all features
        # -----------------------------
        combined_features = torch.cat(
            [image_features, text_features, price_features],
            dim=1
        )

        # Predict one continuous Scrandle percentage.
        prediction = self.fusion_mlp(combined_features)

        return prediction


# ============================================================
# 5. Evaluation Functions
# ============================================================

def evaluate_regression(model, loader, device):
    """
    Evaluate model using MAE, RMSE, and R2.
    """
    model.eval()

    all_targets = []
    all_preds = []

    with torch.no_grad():
        for images, input_ids, attention_mask, price, targets in tqdm(loader, desc="Evaluating"):
            images = images.to(device)
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            price = price.to(device)
            targets = targets.to(device)

            outputs = model(images, input_ids, attention_mask, price).squeeze(1)

            all_targets.extend(targets.cpu().numpy())
            all_preds.extend(outputs.cpu().numpy())

    mae = mean_absolute_error(all_targets, all_preds)
    mse = mean_squared_error(all_targets, all_preds)
    rmse = mse ** 0.5
    r2 = r2_score(all_targets, all_preds)

    return mae, rmse, r2


def predict_dataframe(model, dataframe, tokenizer, image_transform, device):
    """
    Save final test set predictions into a CSV file.
    """
    model.eval()

    dataset = MultimodalFoodDataset(
        dataframe=dataframe,
        tokenizer=tokenizer,
        image_transform=image_transform,
        max_length=MAX_LENGTH
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    predictions = []

    with torch.no_grad():
        for images, input_ids, attention_mask, price, targets in tqdm(loader, desc="Predicting test set"):
            images = images.to(device)
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            price = price.to(device)

            outputs = model(images, input_ids, attention_mask, price).squeeze(1)
            predictions.extend(outputs.cpu().numpy())

    output_df = dataframe.copy()
    output_df["predicted_scran_percentage"] = predictions
    output_df["predicted_scran_percentage"] = output_df["predicted_scran_percentage"].clip(0, 100)
    output_df["absolute_error"] = (
        output_df["scran_percentage"] - output_df["predicted_scran_percentage"]
    ).abs()

    return output_df


# ============================================================
# 6. Main Training Pipeline
# ============================================================

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # -----------------------------
    # Load and clean data
    # -----------------------------
    df = pd.read_csv(CSV_PATH)

    print("Columns:", df.columns.tolist())
    print("Total rows before cleaning:", len(df))

    df["scran_percentage"] = df["scran_percentage"].apply(clean_percentage)
    df["price_numeric"] = df["price"].apply(extract_price)

    df = df.dropna(subset=["image_path", "caption", "price_numeric", "scran_percentage"])

    df = df[df["image_path"].apply(lambda p: os.path.exists(os.path.join(IMAGE_ROOT, p)))]

    df["caption"] = df["caption"].astype(str)

    print("Total rows after cleaning:", len(df))
    print("Target mean:", df["scran_percentage"].mean())
    print("Price mean:", df["price_numeric"].mean())

    # -----------------------------
    # 80/10/10 split
    # -----------------------------
    train_df, temp_df = train_test_split(
        df,
        test_size=0.2,
        random_state=RANDOM_STATE
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        random_state=RANDOM_STATE
    )

    print("Train size:", len(train_df))
    print("Validation size:", len(val_df))
    print("Test size:", len(test_df))

    # -----------------------------
    # Normalize price using training set only
    # -----------------------------
    scaler = StandardScaler()

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()

    train_df["price_scaled"] = scaler.fit_transform(train_df[["price_numeric"]])
    val_df["price_scaled"] = scaler.transform(val_df[["price_numeric"]])
    test_df["price_scaled"] = scaler.transform(test_df[["price_numeric"]])

    # -----------------------------
    # Image transforms
    # -----------------------------
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.15
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # -----------------------------
    # Tokenizer and DataLoaders
    # -----------------------------
    tokenizer = DistilBertTokenizerFast.from_pretrained(TEXT_MODEL_NAME)

    train_loader = DataLoader(
        MultimodalFoodDataset(train_df, tokenizer, train_transform, MAX_LENGTH),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS
    )

    val_loader = DataLoader(
        MultimodalFoodDataset(val_df, tokenizer, eval_transform, MAX_LENGTH),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    test_loader = DataLoader(
        MultimodalFoodDataset(test_df, tokenizer, eval_transform, MAX_LENGTH),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    # -----------------------------
    # Build model
    # -----------------------------
    model = MultimodalRegressionModel(TEXT_MODEL_NAME)
    model = model.to(device)

    criterion = nn.SmoothL1Loss()

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR,
        weight_decay=0.01
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    # -----------------------------
    # Training loop
    # -----------------------------
    best_val_mae = float("inf")

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0

        for images, input_ids, attention_mask, price, targets in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}"):
            images = images.to(device)
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            price = price.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            outputs = model(images, input_ids, attention_mask, price).squeeze(1)
            loss = criterion(outputs, targets)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)

        val_mae, val_rmse, val_r2 = evaluate_regression(model, val_loader, device)

        scheduler.step(val_mae)

        print(f"\nEpoch {epoch + 1}")
        print(f"Train Loss: {avg_loss:.4f}")
        print(f"Val MAE: {val_mae:.4f}")
        print(f"Val RMSE: {val_rmse:.4f}")
        print(f"Val R2: {val_r2:.4f}")

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print("Saved best multimodal regression model.")

    # -----------------------------
    # Final test evaluation
    # -----------------------------
    print("\nLoading best model for final test...")
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))

    test_mae, test_rmse, test_r2 = evaluate_regression(model, test_loader, device)

    print("\nFinal Multimodal Regression Test Results")
    print(f"Test MAE: {test_mae:.4f}")
    print(f"Test RMSE: {test_rmse:.4f}")
    print(f"Test R2: {test_r2:.4f}")

    # -----------------------------
    # Save predictions and metrics
    # -----------------------------
    test_predictions_df = predict_dataframe(
        model=model,
        dataframe=test_df,
        tokenizer=tokenizer,
        image_transform=eval_transform,
        device=device
    )

    test_predictions_df.to_csv(PREDICTIONS_PATH, index=False)

    results = {
        "model": "EfficientNetV2-M + DistilBERT + Price Multimodal Regression",
        "task": "image_caption_price_to_scran_percentage_regression",
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": LR,
        "image_size": IMAGE_SIZE,
        "max_length": MAX_LENGTH,
        "split": "80/10/10",
        "best_validation_mae": best_val_mae,
        "test_mae": test_mae,
        "test_rmse": test_rmse,
        "test_r2": test_r2,
        "model_path": BEST_MODEL_PATH,
        "predictions_path": PREDICTIONS_PATH,
        "price_scaler_mean": float(scaler.mean_[0]),
        "price_scaler_scale": float(scaler.scale_[0])
    }

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=4)

    print(f"\nSaved best model to {BEST_MODEL_PATH}")
    print(f"Saved results to {RESULTS_PATH}")
    print(f"Saved test predictions to {PREDICTIONS_PATH}")


if __name__ == "__main__":
    main()
