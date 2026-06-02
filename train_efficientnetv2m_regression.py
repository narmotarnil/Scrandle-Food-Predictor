import os
import json
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from tqdm import tqdm

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import efficientnet_v2_m, EfficientNet_V2_M_Weights

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# 1. Configuration
# ============================================================

# CSV file containing image_path and scran_percentage.
CSV_PATH = "master_dataset.csv"

# Project root folder. "." means the current folder.
IMAGE_ROOT = "."

# Training hyperparameters.
BATCH_SIZE = 16
EPOCHS = 10
LR = 0.0003
IMAGE_SIZE = 224
RANDOM_STATE = 42

# Keep this as 0 on Windows to avoid DataLoader multiprocessing problems.
NUM_WORKERS = 0

# Output files.
BEST_MODEL_PATH = "best_efficientnetv2_m_regression_model.pth"
RESULTS_PATH = "efficientnetv2_m_regression_results.json"
PREDICTIONS_PATH = "efficientnetv2_m_test_predictions.csv"


# ============================================================
# 2. Custom Dataset
# ============================================================

class FoodRegressionDataset(Dataset):
    """
    Dataset for image-based preference score regression.

    Input:
        One food image.

    Target:
        One continuous scran_percentage value.

    Example:
        image -> 80.4
        image -> 16.3
    """

    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        # Return the number of samples.
        return len(self.df)

    def __getitem__(self, idx):
        # Read image path and target percentage.
        image_path = self.df.loc[idx, "image_path"]
        target = float(self.df.loc[idx, "scran_percentage"])

        # Build the full image path.
        full_image_path = os.path.join(IMAGE_ROOT, image_path)

        # Open image and force it into RGB format.
        image = Image.open(full_image_path).convert("RGB")

        # Apply preprocessing and augmentation.
        if self.transform:
            image = self.transform(image)

        # Regression target must be a float tensor.
        target = torch.tensor(target, dtype=torch.float32)

        return image, target


# ============================================================
# 3. Helper Functions
# ============================================================

def clean_percentage(x):
    """
    Convert scran_percentage values into floats.

    Example:
        "80.4%" -> 80.4
        80.4    -> 80.4
    """
    if isinstance(x, str):
        return float(x.replace("%", "").strip())
    return float(x)


def evaluate_regression(model, loader, device):
    """
    Evaluate the regression model.

    Metrics:
        MAE:
            Mean Absolute Error.
            Lower is better.
            Example: MAE = 8.0 means the prediction is off by about 8 percentage points on average.

        RMSE:
            Root Mean Squared Error.
            Lower is better.
            Penalizes large errors more than MAE.

        R2:
            R-squared.
            Higher is better.
            1.0 means perfect prediction.
            0.0 means about as good as predicting the mean.
    """
    model.eval()

    all_targets = []
    all_preds = []

    # No gradients are needed during evaluation.
    with torch.no_grad():
        for images, targets in tqdm(loader, desc="Evaluating"):
            images = images.to(device)
            targets = targets.to(device)

            # Model outputs one continuous value per image.
            outputs = model(images).squeeze(1)

            all_targets.extend(targets.cpu().numpy())
            all_preds.extend(outputs.cpu().numpy())

    mae = mean_absolute_error(all_targets, all_preds)
    mse = mean_squared_error(all_targets, all_preds)
    rmse = mse ** 0.5
    r2 = r2_score(all_targets, all_preds)

    return mae, rmse, r2


def predict_dataframe(model, dataframe, transform, device):
    """
    Generate predictions for a dataframe.

    This is used to save test set predictions into a CSV file.
    """
    model.eval()

    dataset = FoodRegressionDataset(dataframe, transform)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    predictions = []

    with torch.no_grad():
        for images, targets in tqdm(loader, desc="Predicting test set"):
            images = images.to(device)

            outputs = model(images).squeeze(1)
            predictions.extend(outputs.cpu().numpy())

    output_df = dataframe.copy()
    output_df["predicted_scran_percentage"] = predictions

    # Clamp predictions into a reasonable percentage range.
    # This prevents impossible values such as -5 or 110 from appearing in the saved CSV.
    output_df["predicted_scran_percentage"] = output_df["predicted_scran_percentage"].clip(0, 100)

    return output_df


# ============================================================
# 4. Main Training Pipeline
# ============================================================

def main():
    # Use GPU if available, otherwise use CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # -----------------------------
    # Load and clean dataset
    # -----------------------------

    df = pd.read_csv(CSV_PATH)

    print("Columns:", df.columns.tolist())
    print("Total rows before cleaning:", len(df))

    # Convert scran_percentage into numeric values.
    df["scran_percentage"] = df["scran_percentage"].apply(clean_percentage)

    # Remove rows with missing values in important columns.
    df = df.dropna(subset=["image_path", "scran_percentage"])

    # Remove rows whose image files do not exist.
    df = df[df["image_path"].apply(lambda p: os.path.exists(os.path.join(IMAGE_ROOT, p)))]

    print("Total rows after checking images:", len(df))
    print("Target range:")
    print("Min:", df["scran_percentage"].min())
    print("Max:", df["scran_percentage"].max())
    print("Mean:", df["scran_percentage"].mean())

    # -----------------------------
    # 80/10/10 train/validation/test split
    # -----------------------------

    # Regression does not use binary labels, so we do not use stratify here.
    # First split: 80% train and 20% temporary.
    train_df, temp_df = train_test_split(
        df,
        test_size=0.2,
        random_state=RANDOM_STATE
    )

    # Second split: 10% validation and 10% test.
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        random_state=RANDOM_STATE
    )

    print("Train size:", len(train_df))
    print("Validation size:", len(val_df))
    print("Test size:", len(test_df))

    # -----------------------------
    # Image transformations
    # -----------------------------

    # Training transform includes augmentation to reduce overfitting.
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

    # Validation and test transforms should be deterministic.
    eval_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # -----------------------------
    # DataLoaders
    # -----------------------------

    train_loader = DataLoader(
        FoodRegressionDataset(train_df, train_transform),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS
    )

    val_loader = DataLoader(
        FoodRegressionDataset(val_df, eval_transform),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    test_loader = DataLoader(
        FoodRegressionDataset(test_df, eval_transform),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    # -----------------------------
    # Build EfficientNetV2-M regression model
    # -----------------------------

    # EfficientNetV2-M is stronger than EfficientNetV2-S but slower.
    weights = EfficientNet_V2_M_Weights.DEFAULT
    model = efficientnet_v2_m(weights=weights)

    # Freeze most pretrained feature layers.
    # This keeps ImageNet visual knowledge and reduces overfitting.
    for param in model.features.parameters():
        param.requires_grad = False

    # Unfreeze the last two feature blocks for light fine-tuning.
    # This helps the model adapt to food images.
    for block in model.features[-2:]:
        for param in block.parameters():
            param.requires_grad = True

    # Replace the original classifier with a regression head.
    # Original EfficientNetV2 predicts 1000 ImageNet classes.
    # Our version predicts one continuous percentage score.
    in_features = model.classifier[1].in_features

    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(in_features, 1)
    )

    model = model.to(device)

    # -----------------------------
    # Loss function and optimizer
    # -----------------------------

    # MSELoss is standard for regression tasks.
    criterion = nn.MSELoss()

    # AdamW is a strong optimizer for fine-tuning pretrained models.
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR,
        weight_decay=0.01
    )

    # Reduce learning rate when validation MAE stops improving.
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

        for images, targets in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}"):
            images = images.to(device)
            targets = targets.to(device)

            # Clear old gradients.
            optimizer.zero_grad()

            # Forward pass.
            outputs = model(images).squeeze(1)

            # Compute regression loss.
            loss = criterion(outputs, targets)

            # Backpropagation.
            loss.backward()

            # Update trainable parameters.
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)

        # Evaluate on validation set after each epoch.
        val_mae, val_rmse, val_r2 = evaluate_regression(model, val_loader, device)

        # Update learning rate scheduler.
        scheduler.step(val_mae)

        print(f"\nEpoch {epoch + 1}")
        print(f"Train Loss: {avg_loss:.4f}")
        print(f"Val MAE: {val_mae:.4f}")
        print(f"Val RMSE: {val_rmse:.4f}")
        print(f"Val R2: {val_r2:.4f}")

        # Save the model with the lowest validation MAE.
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print("Saved best regression model.")

    # -----------------------------
    # Final test evaluation
    # -----------------------------

    print("\nLoading best model for final test...")
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))

    test_mae, test_rmse, test_r2 = evaluate_regression(model, test_loader, device)

    print("\nFinal Regression Test Results")
    print(f"Test MAE: {test_mae:.4f}")
    print(f"Test RMSE: {test_rmse:.4f}")
    print(f"Test R2: {test_r2:.4f}")

    # -----------------------------
    # Save test predictions
    # -----------------------------

    test_predictions_df = predict_dataframe(
        model=model,
        dataframe=test_df,
        transform=eval_transform,
        device=device
    )

    test_predictions_df.to_csv(PREDICTIONS_PATH, index=False)

    # Save metrics into a JSON file.
    results = {
        "model": "EfficientNetV2-M Regression",
        "task": "image_to_scran_percentage_regression",
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": LR,
        "image_size": IMAGE_SIZE,
        "split": "80/10/10",
        "best_validation_mae": best_val_mae,
        "test_mae": test_mae,
        "test_rmse": test_rmse,
        "test_r2": test_r2,
        "model_path": BEST_MODEL_PATH,
        "predictions_path": PREDICTIONS_PATH
    }

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=4)

    print(f"\nSaved best model to {BEST_MODEL_PATH}")
    print(f"Saved results to {RESULTS_PATH}")
    print(f"Saved test predictions to {PREDICTIONS_PATH}")


if __name__ == "__main__":
    main()
