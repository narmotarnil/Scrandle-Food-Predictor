import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, f1_score, roc_auc_score
from train import ScranDataset
from train import MobileNetRegressor

def sample_predictions(model, loader, device, n=8):
    model.eval()
    batch = next(iter(loader))

    images = batch["image"].to(device)
    targets = batch["target"]

    with torch.no_grad():
        preds = model(images).cpu().squeeze()

    print("Pred vs True")
    for i in range(n):
        print(float(preds[i]), float(targets[i]))

def regression_metrics(model, loader, device):
    model.eval()

    preds_all = []
    targets_all = []

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            targets = batch["target"].cpu().numpy()

            preds = model(images).cpu().squeeze().numpy()

            preds_all.extend(preds)
            targets_all.extend(targets)

    preds_all = np.array(preds_all)
    targets_all = np.array(targets_all)

    mae = mean_absolute_error(targets_all, preds_all)
    r2 = r2_score(targets_all, preds_all)

    return mae, r2

def baseline_mae(loader):
    all_targets = []

    for batch in loader:
        all_targets.append(batch["target"].numpy())

    all_targets = np.concatenate(all_targets)
    baseline = np.mean(all_targets)

    mae = np.mean(np.abs(all_targets - baseline))
    return mae

def plot_predictions(model, loader, device):

    model.eval()

    preds = []
    targets = []

    with torch.no_grad():

        for batch in loader:

            images = batch["image"].to(device)

            pred = (
                model(images)
                .cpu()
                .squeeze()
                .numpy()
            )

            target = batch["target"].numpy()

            preds.extend(np.atleast_1d(pred))
            targets.extend(np.atleast_1d(target))

    plt.figure(figsize=(6, 6))

    plt.scatter(targets, preds)

    plt.plot(
        [min(targets), max(targets)],
        [min(targets), max(targets)]
    )

    plt.xlabel("True Score")
    plt.ylabel("Predicted Score")
    plt.title("Predicted vs True")

    plt.savefig("predicted_vs_true.png")
    plt.close()

def binary_accuracy(preds, targets, threshold=0.5):

    binary_preds = [
        1 if p > threshold else 0
        for p in preds
    ]

    binary_true = [
        1 if t > threshold else 0
        for t in targets
    ]

    correct = sum(
        p == t
        for p, t in zip(
            binary_preds,
            binary_true
        )
    )

    return correct / len(binary_preds)

def error_analysis(model, loader, device):

    model.eval()

    records = []

    with torch.no_grad():

        for batch in loader:

            images = batch["image"].to(device)

            preds = (
                model(images)
                .cpu()
                .squeeze()
                .numpy()
            )

            targets = batch["target"].numpy()

            preds = np.atleast_1d(preds)

            for pred, target in zip(preds, targets):

                records.append({
                    "target": float(target),
                    "prediction": float(pred),
                    "abs_error": abs(pred - target)
                })

    errors_df = pd.DataFrame(records)

    errors_df = errors_df.sort_values(
        "abs_error",
        ascending=False
    )

    errors_df.to_csv(
        "largest_errors.csv",
        index=False
    )

    return errors_df

def main():

    test_df = pd.read_csv("test.csv")

    test_dataset = ScranDataset(test_df)

    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = MobileNetRegressor().to(device)

    model.load_state_dict(
        torch.load(
            "best_model.pt",
            map_location=device
        )
    )

    mae, r2 = regression_metrics( model,test_loader, device)

    baseline = baseline_mae(test_loader)

    print(f"Test MAE: {mae:.4f}")
    print(f"Test R²: {r2:.4f}")
    print(f"Baseline MAE: {baseline:.4f}")

    sample_predictions(
        model,
        test_loader,
        device
    )

    plot_predictions(
        model,
        test_loader,
        device
    )

    errors = error_analysis(
        model,
        test_loader,
        device
    )

    print(errors.head(20))

if __name__ == "__main__":
    main()