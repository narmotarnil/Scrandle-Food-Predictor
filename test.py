import torch
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from torch.utils.data import DataLoader
# Ensure you import your specific model class
from src.models import ScrandleFusionRegressor 
from src.dataset import ScrandleDataset 

def calculate_regression_metrics(all_preds, all_targets):
    mse = mean_squared_error(all_targets, all_preds)
    mae = mean_absolute_error(all_targets, all_preds)
    r2 = r2_score(all_targets, all_preds)
    
    # Accuracy within 5% error (Tolerance)
    abs_diff = np.abs(np.array(all_preds) - np.array(all_targets))
    acc_5 = (np.sum(abs_diff <= 5.0) / len(all_targets)) * 100
    
    return mse, mae, r2, acc_5

def run_tournament_simulation(model, dataset, device):
    model.eval()
    # Create pairs of test samples
    # We use a simple list approach for simulation
    data = [dataset[i] for i in range(len(dataset))]
    if len(data) % 2 != 0: data = data[:-1]
    pairs = zip(data[0::2], data[1::2])
    
    correct_picks = 0
    total_games = 0
    
    print("Running Tournament Simulation...")
    with torch.no_grad():
        for item1, item2 in pairs:
            # Model Inference
            p1 = model(item1['image'].unsqueeze(0).to(device), 
                       item1['input_ids'].unsqueeze(0).to(device), 
                       item1['attention_mask'].unsqueeze(0).to(device), 
                       item1['price'].unsqueeze(0).to(device)).item()
            
            p2 = model(item2['image'].unsqueeze(0).to(device), 
                       item2['input_ids'].unsqueeze(0).to(device), 
                       item2['attention_mask'].unsqueeze(0).to(device), 
                       item2['price'].unsqueeze(0).to(device)).item()
            
            # Winner Logic
            actual_winner = 1 if item1['target'].item() > item2['target'].item() else 2
            model_pick = 1 if p1 > p2 else 2
            
            if model_pick == actual_winner:
                correct_picks += 1
            total_games += 1
            
    return (correct_picks / total_games) * 100

def main():
    device = torch.device("cpu")
    
    # 1. Initialize
    model = ScrandleFusionRegressor() 
    model.load_state_dict(torch.load("best_model.pth"))
    model.to(device)
    model.eval()
    
    test_dataset = ScrandleDataset("data/test_split.csv")
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # 2. Regression Evaluation
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for batch in test_loader:
            outputs = model(batch['image'].to(device), batch['input_ids'].to(device), 
                            batch['attention_mask'].to(device), batch['price'].to(device))
            all_preds.extend(outputs.cpu().numpy().flatten())
            all_targets.extend(batch['target'].cpu().numpy().flatten())
    
    mse, mae, r2, acc_5 = calculate_regression_metrics(all_preds, all_targets)
    win_rate = run_tournament_simulation(model, test_dataset, device)
    
    # 3. Print Results
    print(f"\n--- Statistical Performance (Regression) ---")
    print(f"MSE: {mse:.4f}")
    print(f"MAE: {mae:.4f} (Avg Error: {mae:.2f}%)")
    print(f"R² Score: {r2:.4f}")
    print(f"Accuracy (within 5%): {acc_5:.2f}%")
    
    print(f"\n--- Operational Performance (Tournament) ---")
    print(f"Tournament Win Rate: {win_rate:.2f}%")

if __name__ == "__main__":
    main()