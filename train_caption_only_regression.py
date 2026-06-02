import json
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from torch.utils.data import Dataset, DataLoader
from transformers import DistilBertTokenizerFast, DistilBertModel

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# 1. Configuration
# ============================================================

CSV_PATH = "master_dataset.csv"
TEXT_MODEL_NAME = "distilbert-base-uncased"

BATCH_SIZE = 16
EPOCHS = 10
LR = 0.0003
MAX_LENGTH = 32
RANDOM_STATE = 42
NUM_WORKERS = 0

BEST_MODEL_PATH = "best_distilbert_caption_regression_model.pth"
RESULTS_PATH = "distilbert_caption_regression_results.json"
PREDICTIONS_PATH = "distilbert_caption_test_predictions.csv"


# ============================================================
# 2. Dataset
# ============================================================

class CaptionRegressionDataset(Dataset):
    """
    Dataset for caption-only regression.

    Input:
        One text caption.

    Target:
        One continuous scran_percentage value.
    """

    def __init__(self, dataframe, tokenizer, max_length):
        self.df = dataframe.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        caption = str(self.df.loc[idx, "caption"])
        target = float(self.df.loc[idx, "scran_percentage"])

        # Tokenize the caption for DistilBERT.
        encoded = self.tokenizer(
            caption,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )

        # Remove the extra batch dimension from tokenizer output.
        input_ids = encoded["input_ids"].squeeze(0)
        attention_mask = encoded["attention_mask"].squeeze(0)

        target = torch.tensor(target, dtype=torch.float32)

        return input_ids, attention_mask, target


# ============================================================
# 3. Model
# ============================================================

class CaptionRegressionModel(nn.Module):
    """
    DistilBERT-based caption regression model.

    DistilBERT extracts text features from the caption.
    A small MLP regression head predicts the Scrandle percentage.
    """

    def __init__(self, model_name):
        super().__init__()

        self.bert = DistilBertModel.from_pretrained(model_name)

        # Freeze all DistilBERT layers first.
        for param in self.bert.parameters():
            param.requires_grad = False

        # Unfreeze the last transformer layer for light fine-tuning.
        for param in self.bert.transformer.layer[-1].parameters():
            param.requires_grad = True

        hidden_size = self.bert.config.hidden_size

        self.regressor = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(64, 1)
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # Use the first token representation as the sentence-level feature.
        cls_embedding = outputs.last_hidden_state[:, 0, :]

        prediction = self.regressor(cls_embedding)

        return prediction


# ============================================================
# 4. Helper Functions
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


def evaluate_regression(model, loader, device):
    """
    Evaluate the regression model using MAE, RMSE, and R2.
    """
    model.eval()

    all_targets = []
    all_preds = []

    with torch.no_grad():
        for input_ids, attention_mask, targets in tqdm(loader, desc="Evaluating"):
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            targets = targets.to(device)

            outputs = model(input_ids, attention_mask).squeeze(1)

            all_targets.extend(targets.cpu().numpy())
            all_preds.extend(outputs.cpu().numpy())

    mae = mean_absolute_error(all_targets, all_preds)
    mse = mean_squared_error(all_targets, all_preds)
    rmse = mse ** 0.5
    r2 = r2_score(all_targets, all_preds)

    return mae, rmse, r2


def predict_dataframe(model, dataframe, tokenizer, device):
    """
    Generate test predictions and save them into a dataframe.
    """
    model.eval()

    dataset = CaptionRegressionDataset(dataframe, tokenizer, MAX_LENGTH)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    predictions = []

    with torch.no_grad():
        for input_ids, attention_mask, targets in tqdm(loader, desc="Predicting test set"):
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)

            outputs = model(input_ids, attention_mask).squeeze(1)
            predictions.extend(outputs.cpu().numpy())

    output_df = dataframe.copy()
    output_df["predicted_scran_percentage"] = predictions
    output_df["predicted_scran_percentage"] = output_df["predicted_scran_percentage"].clip(0, 100)
    output_df["absolute_error"] = (
        output_df["scran_percentage"] - output_df["predicted_scran_percentage"]
    ).abs()

    return output_df


# ============================================================
# 5. Main Training Pipeline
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

    # Remove rows with missing captions or target values.
    df = df.dropna(subset=["caption", "scran_percentage"])
    df["caption"] = df["caption"].astype(str)

    print("Total rows after cleaning:", len(df))
    print("Target range:")
    print("Min:", df["scran_percentage"].min())
    print("Max:", df["scran_percentage"].max())
    print("Mean:", df["scran_percentage"].mean())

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
    # Tokenizer and DataLoaders
    # -----------------------------

    tokenizer = DistilBertTokenizerFast.from_pretrained(TEXT_MODEL_NAME)

    train_loader = DataLoader(
        CaptionRegressionDataset(train_df, tokenizer, MAX_LENGTH),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS
    )

    val_loader = DataLoader(
        CaptionRegressionDataset(val_df, tokenizer, MAX_LENGTH),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    test_loader = DataLoader(
        CaptionRegressionDataset(test_df, tokenizer, MAX_LENGTH),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    # -----------------------------
    # Build model
    # -----------------------------

    model = CaptionRegressionModel(TEXT_MODEL_NAME)
    model = model.to(device)

    criterion = nn.MSELoss()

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

        for input_ids, attention_mask, targets in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}"):
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            outputs = model(input_ids, attention_mask).squeeze(1)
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
            print("Saved best caption regression model.")

    # -----------------------------
    # Final test evaluation
    # -----------------------------

    print("\nLoading best model for final test...")
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))

    test_mae, test_rmse, test_r2 = evaluate_regression(model, test_loader, device)

    print("\nFinal Caption-only Regression Test Results")
    print(f"Test MAE: {test_mae:.4f}")
    print(f"Test RMSE: {test_rmse:.4f}")
    print(f"Test R2: {test_r2:.4f}")

    test_predictions_df = predict_dataframe(
        model=model,
        dataframe=test_df,
        tokenizer=tokenizer,
        device=device
    )

    test_predictions_df.to_csv(PREDICTIONS_PATH, index=False)

    results = {
        "model": "DistilBERT Caption-only Regression",
        "task": "caption_to_scran_percentage_regression",
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": LR,
        "max_length": MAX_LENGTH,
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
