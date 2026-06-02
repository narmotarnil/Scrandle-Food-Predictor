import os
import torch
from torch.utils.data import Dataset
import pandas as pd
from PIL import Image
from torchvision import transforms
from transformers import DistilBertTokenizer
import re  # NEW: Import Regular Expressions for text cleaning

class ScrandleDataset(Dataset):
    def __init__(self, csv_file, price_min=None, price_max=None, max_length=128):
        """
        Args:
            csv_file (str): Path to the split CSV file (e.g., 'data/train_split.csv').
            price_min (float, optional): The minimum price for scaling. If None, it calculates from the CSV.
            price_max (float, optional): The maximum price for scaling. If None, it calculates from the CSV.
            max_length (int): Max token length for DistilBERT.
        """
        # 1. Load the pre-saved split
        self.df = pd.read_csv(csv_file)
        
        # ==========================================
        # NEW: DYNAMIC DATA CLEANING
        # ==========================================
        # This function looks at strings like "ARG • £3.20" and pulls out just the "3.20"
        def extract_number(text):
            # Regex searches for one or more digits, an optional decimal point, and more digits
            match = re.search(r'\d+\.?\d*', str(text))
            return float(match.group()) if match else 0.0
            
        # Apply the cleaner to the entire price column to overwrite the raw text
        self.df['price'] = self.df['price'].apply(extract_number)
        
        # 2. Anti-Data Leakage Logic
        # Now that the column is purely floats, min() and max() will work perfectly!
        if price_min is None or price_max is None:
            self.price_min = float(self.df['price'].min())
            self.price_max = float(self.df['price'].max())
        else:
            self.price_min = price_min
            self.price_max = price_max
            
        self.max_length = max_length
        
        # 3. Initialize DistilBERT Tokenizer
        self.tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
        
        # 4. Image Transformations for ConvNeXt
        self.image_transforms = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                 std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
       
        row = self.df.iloc[idx]
        
        
        # 1. Get the directory where dataset.py lives
        current_dir = os.path.dirname(os.path.abspath(__file__))
        # 2. Go up one level to the project root
        project_root = os.path.dirname(current_dir)
        
        # 3. Handle filename (handles Windows backslashes or Linux forward slashes)
        raw_path = str(row['image_path'])
        filename = os.path.basename(raw_path.replace('\\', '/'))
        
        # 4. Construct path (Now pointing to data/scrandle_images/filename)
        img_path = os.path.join(project_root, 'data', 'scrandle_images', filename)
        
        try:
            image = Image.open(img_path).convert("RGB")
            image = self.image_transforms(image)
        except Exception as e:
            # If this prints, copy the path it failed on and check if that file exists!
            print(f"CRITICAL ERROR: File not found at {img_path}")
            image = torch.zeros((3, 224, 224))
        # B. TOKENIZE TEXT CAPTION
        caption = str(row['caption'])
        text_encoding = self.tokenizer(
            caption,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors="pt"
        )
        input_ids = text_encoding['input_ids'].squeeze(0)
        attention_mask = text_encoding['attention_mask'].squeeze(0)

        # C. NORMALIZE PRICE (Min-Max Scaling)
        # Because we cleaned the column above, row['price'] is now guaranteed to be a float
        raw_price = float(row['price']) 
        
        if self.price_max > self.price_min:
            normalized_price = (raw_price - self.price_min) / (self.price_max - self.price_min)
        else:
            normalized_price = 0.0
            
        price_tensor = torch.tensor([normalized_price], dtype=torch.float32)

        # ==========================================
        # D. GET TARGET (Regression Percentage)
        # ==========================================
        # THE FIX: Convert to string, strip the '%' symbol, then convert to float
        raw_percentage = str(row['scran_percentage']).replace('%', '').strip()
        target_percentage = float(raw_percentage) 
        
        target_tensor = torch.tensor([target_percentage], dtype=torch.float32)

        return {
            'image': image,
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'price': price_tensor,
            'target': target_tensor
        }