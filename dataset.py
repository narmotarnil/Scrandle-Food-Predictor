import os
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, random_split

class ScrandleDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        """
        csv_file: Path to master_dataset.csv
        transform: Image preprocessing (Resize, ToTensor, etc.)
        """
        self.data_frame = pd.read_csv(csv_file)
        self.transform = transform

        # 1. Data Cleaning: Remove '%' from string "45.5%" and convert to float 0.455
        self.data_frame['scran_percentage'] = (
            self.data_frame['scran_percentage']
            .astype(str)
            .str.replace('%', '')
            .astype(float) / 100.0
        )

        # 2. Calculate the Median
        self.median_value = self.data_frame['scran_percentage'].median()
        print(f"Dataset loaded successfully! Total records: {len(self.data_frame)}")
        print(f"Calculated overall median: {self.median_value:.4f}")

        # 3. Binarization: Set to 1 if > median, else set to 0
        self.data_frame['label'] = (self.data_frame['scran_percentage'] > self.median_value).astype(int)

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        # Get image path
        img_path = str(self.data_frame.iloc[idx]['image_path'])
        
        try:
            image = Image.open(img_path).convert("RGB")
        except FileNotFoundError:
            # If an image failed to download or is broken, return a black image to prevent crash
            image = Image.new("RGB", (224, 224))
            
        # Get the binarized label (0 or 1)
        label = torch.tensor(self.data_frame.iloc[idx]['label'], dtype=torch.float32)

        # Apply preprocessing
        if self.transform:
            image = self.transform(image)

        return image, label

# --- 80/10/10 Split and Test Block ---
if __name__ == "__main__":
    print("Running 80/10/10 dataset split test...")
    
    # Load the full dataset
    full_dataset = ScrandleDataset(csv_file='master_dataset.csv')
    
    # Calculate exact sizes for each split
    total_size = len(full_dataset)
    train_size = int(0.8 * total_size)
    val_size = int(0.1 * total_size)
    test_size = total_size - train_size - val_size
    
    # Randomly split using PyTorch's built-in function
    # Setting manual_seed(42) is crucial to ensure your splits match your teammate's exactly!
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, 
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42) 
    )
    
    print("-" * 30)
    print("🎯 Split Report:")
    print(f"Training Set (80%) : {len(train_dataset)} samples")
    print(f"Validation Set (10%): {len(val_dataset)} samples")
    print(f"Testing Set (10%)  : {len(test_dataset)} samples")