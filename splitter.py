import pandas as pd
from sklearn.model_selection import train_test_split
import os

def generate_splits():
    # 1. Ensure the 'data' directory exists
    os.makedirs('data', exist_ok=True)
    
    print("Loading master dataset...")
    try:
        # UPDATE THIS PATH to wherever your master CSV is located!
        df = pd.read_csv("data/master_dataset.csv") 
    except FileNotFoundError:
        print("Error: Could not find master_dataset.csv! Please check the file path.")
        return

    print(f"Total images found in master CSV: {len(df)}")

    # 2. Split 1: Isolate the 80% Training Set
    # random_state=42 ensures the split is identical every time you run it
    train_df, temp_df = train_test_split(df, test_size=0.20, random_state=42)

    # 3. Split 2: Divide the remaining 20% exactly in half (10% Val, 10% Test)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=42)

    # 4. Save all three to the 'data/' folder so train.py can find them
    train_df.to_csv("data/train_split.csv", index=False)
    val_df.to_csv("data/val_split.csv", index=False)
    test_df.to_csv("data/test_split.csv", index=False)

    print("\nSuccess! Files generated:")
    print(f" - data/train_split.csv ({len(train_df)} rows)")
    print(f" - data/val_split.csv ({len(val_df)} rows)")
    print(f" - data/test_split.csv ({len(test_df)} rows)")

if __name__ == "__main__":
    generate_splits()