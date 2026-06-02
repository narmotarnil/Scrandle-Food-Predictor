import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# Import your custom modules
from src.dataset import ScrandleDataset
from src.models import ScrandleFusionRegressor

# import src.dataset
# from src.dataset import ScrandleDataset


def main():
    # ==========================================
    # 1. HARDWARE SETUP (WSL2 ROCm / CUDA)
    # ==========================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Initializing Scrandle Training on device: {device}")

    # ==========================================
    # 2. DATA LOADERS & ANTI-LEAKAGE
    # ==========================================
    print("Loading datasets...")
    # Load Train Set (Automatically calculates Min/Max prices)
    train_dataset = ScrandleDataset(csv_file="data/train_split.csv")
    
    # Extract safe scaling parameters to prevent data leakage
    safe_min = train_dataset.price_min
    safe_max = train_dataset.price_max
    
    # Load Validation Set using the training parameters
    val_dataset = ScrandleDataset(csv_file="data/val_split.csv", price_min=safe_min, price_max=safe_max)

    # Create DataLoaders (Batch size 16 is usually safe for 8GB+ VRAM with ConvNeXt-Tiny)
    # train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    train_loader = DataLoader(
    train_dataset, 
    batch_size=16, 
    shuffle=True, 
    num_workers=4, 
    pin_memory=True
    )
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    # ==========================================
    # 3. INITIALIZE MODEL, LOSS, & OPTIMIZER
    # ==========================================
    print("Initializing Multimodal Fusion Model...")
    model = ScrandleFusionRegressor(freeze_vision_base=True, freeze_text_base=True).to(device)
    
    # Since this is a Regression task, we use Mean Squared Error
    criterion = nn.MSELoss()
    
    # AdamW is generally superior for models containing Transformers (like DistilBERT)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)

    # ==========================================
    # 4. THE TRAINING LOOP
    # ==========================================
    epochs = 10
    best_val_loss = float('inf')

    print("Beginning Training...")
    for epoch in range(epochs):
        
        # --- TRAINING PHASE ---
        model.train()
        total_train_loss = 0.0
        
        for batch_idx, batch in enumerate(train_loader):
            # Move data to GPU
            images = batch['image'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            prices = batch['price'].to(device)
            targets = batch['target'].to(device)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward Pass
            predictions = model(images, input_ids, attention_mask, prices)
            
            # Calculate Loss
            loss = criterion(predictions, targets)
            
            # Backward Pass & Optimize
            loss.backward()
            optimizer.step()
            
            total_train_loss += loss.item()
            
            if batch_idx % 50 == 0:
                print(f"Epoch [{epoch+1}/{epochs}] | Batch [{batch_idx}/{len(train_loader)}] | Train MSE: {loss.item():.4f}")

        avg_train_loss = total_train_loss / len(train_loader)

        # --- VALIDATION PHASE ---
        model.eval()
        total_val_loss = 0.0
        
        # No gradients needed for validation (saves memory and speeds up computation)
        with torch.no_grad():
            for batch in val_loader:
                images = batch['image'].to(device)
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                prices = batch['price'].to(device)
                targets = batch['target'].to(device)
                
                predictions = model(images, input_ids, attention_mask, prices)
                loss = criterion(predictions, targets)
                total_val_loss += loss.item()

        avg_val_loss = total_val_loss / len(val_loader)
        print(f"=== Epoch {epoch+1} Summary | Avg Train MSE: {avg_train_loss:.4f} | Avg Val MSE: {avg_val_loss:.4f} ===")

        # --- CHECKPOINTING ---
        if avg_val_loss < best_val_loss:
            print(f"Validation loss improved from {best_val_loss:.4f} to {avg_val_loss:.4f}. Saving model...")
            best_val_loss = avg_val_loss
            # Save the model weights
            torch.save(model.state_dict(), "best_model.pth")

if __name__ == "__main__":
    main()