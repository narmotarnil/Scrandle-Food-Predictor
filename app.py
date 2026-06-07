import tkinter as tk
from PIL import Image, ImageTk
import os
import json
import time
import re
import requests
import torch
import pandas as pd
import torchvision.transforms as transforms
from transformers import DistilBertTokenizer

# Import your custom architecture from your src folder
from src.models import ScrandleFusionRegressor




# --- CONFIGURATION ---
TARGET_DATE = "2026-06-02"  # Placeholder variable for the day you want to play
TEMP_IMG_DIR = "temp_game_images"
MODEL_WEIGHTS_PATH = "best_model.pth"

# Training dataset mins/maxes (needed to scale the real-time price)
PRICE_MIN = 2.0 
PRICE_MAX = 25.0 

class ScrandleEmulatorApp:
    def __init__(self, root, round_data, model, tokenizer):
        self.root = root
        self.round_data = round_data # List of 20 items (10 rounds * 2 items)
        self.model = model
        self.tokenizer = tokenizer
        self.current_round = 0
        
        self.root.title("Scrandle Eggs - ML Predictor")
        self.root.geometry("1100x650")
        self.root.configure(bg="#f4f4f4")

        # Top Banner
        self.header = tk.Label(root, text=f"Playing Scrandle: {TARGET_DATE} | Round 1/10", font=("Arial", 20, "bold"), bg="#f4f4f4")
        self.header.pack(pady=10)

        # Main Container
        self.main_frame = tk.Frame(root, bg="#f4f4f4")
        self.main_frame.pack(fill=tk.BOTH, expand=True, padx=20)

        # --- LEFT ITEM (Item A) ---
        self.frame_a = tk.Frame(self.main_frame, bg="white", relief=tk.RAISED, borderwidth=2)
        self.frame_a.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.img_label_a = tk.Label(self.frame_a, bg="gray")
        self.img_label_a.pack(pady=10)
        
        self.caption_a = tk.Label(self.frame_a, text="Caption A", font=("Arial", 12), bg="white", wraplength=350)
        self.caption_a.pack(pady=5)
        
        self.pred_label_a = tk.Label(self.frame_a, text="Predicted Scran: --%", font=("Arial", 16, "bold"), fg="blue", bg="white")
        self.pred_label_a.pack(pady=10)

        # --- RIGHT ITEM (Item B) ---
        self.frame_b = tk.Frame(self.main_frame, bg="white", relief=tk.RAISED, borderwidth=2)
        self.frame_b.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.img_label_b = tk.Label(self.frame_b, bg="gray")
        self.img_label_b.pack(pady=10)
        
        self.caption_b = tk.Label(self.frame_b, text="Caption B", font=("Arial", 12), bg="white", wraplength=350)
        self.caption_b.pack(pady=5)
        
        self.pred_label_b = tk.Label(self.frame_b, text="Predicted Scran: --%", font=("Arial", 16, "bold"), fg="blue", bg="white")
        self.pred_label_b.pack(pady=10)

        # Control Button
        self.next_btn = tk.Button(root, text="Next Round", font=("Arial", 14), command=self.load_round)
        self.next_btn.pack(pady=10)
        
        # Load the first round immediately
        self.load_round()

    def run_ml_inference(self, item_data):
        """Passes the downloaded image, text, and price through your PyTorch model."""
        if not self.model:
            print("ERROR: Model not loaded.")
            return 0.0 
            
        # 1. Clean and Scale the Price
        raw_price_str = re.sub(r'[^\d.]', '', item_data['price_text'])
        raw_price = float(raw_price_str) if raw_price_str else 0.0
        scaled_price = (raw_price - PRICE_MIN) / (PRICE_MAX - PRICE_MIN)
        price_tensor = torch.tensor([[scaled_price]], dtype=torch.float32)

        # 2. Tokenize Text
        inputs = self.tokenizer(
            item_data['caption'], 
            return_tensors="pt", 
            truncation=True, 
            padding=True, 
            max_length=128
        )
        
        # 3. Load & Transform Image (Ensure these match your train.py transforms!)
        image = Image.open(item_data['local_img_path']).convert('RGB')
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            # Standard ImageNet normalization (used by ConvNeXt)
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) 
        ])
        
        # Add the batch dimension (from [C, H, W] to [1, C, H, W])
        image_tensor = transform(image).unsqueeze(0)
        
        # 4. Predict
        with torch.no_grad():
            # Pass all 3 modalities into your model
            prediction = self.model(
                image_tensor, 
                inputs['input_ids'], 
                inputs['attention_mask'], 
                price_tensor
            )
            
            # Extract the raw float value from the tensor
            return prediction.item()

    def display_image(self, img_path, label_widget):
        """Resizes and displays the local image safely in Tkinter."""
        try:
            img = Image.open(img_path).convert('RGB')
            img = img.resize((400, 400), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(img)
            label_widget.config(image=photo)
            label_widget.image = photo # Keep reference to prevent garbage collection
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")

    def load_round(self):
        if self.current_round >= 10:
            self.header.config(text="Game Over! All 10 Rounds Played.")
            self.next_btn.config(state=tk.DISABLED)
            return

        # Calculate indices for the two items in this round
        idx_a = self.current_round * 2
        idx_b = idx_a + 1
        
        item_a = self.round_data[idx_a]
        item_b = self.round_data[idx_b]

        # Update Text Labels
        self.header.config(text=f"Playing Scrandle: {TARGET_DATE} | Round {self.current_round + 1}/10")
        self.caption_a.config(text=f"{item_a['caption']}\nPrice: {item_a['price_text']}")
        self.caption_b.config(text=f"{item_b['caption']}\nPrice: {item_b['price_text']}")

        # Load Local Images
        self.display_image(item_a['local_img_path'], self.img_label_a)
        self.display_image(item_b['local_img_path'], self.img_label_b)

        # Run ML Predictions
        pred_a = self.run_ml_inference(item_a)
        pred_b = self.run_ml_inference(item_b)

        self.pred_label_a.config(text=f"Predicted Scran: {pred_a:.1f}%")
        self.pred_label_b.config(text=f"Predicted Scran: {pred_b:.1f}%")

        # Highlight predicted winner
        if pred_a > pred_b:
            self.frame_a.config(bg="#d4edda") # Green
            self.frame_b.config(bg="white")
        else:
            self.frame_b.config(bg="#d4edda")
            self.frame_a.config(bg="white")

        self.current_round += 1


# --- PRE-FLIGHT PREPARATION PIPELINE ---

def background_scrape_day(target_date):
    """Invisibly speedruns the game to get the day's data."""
    from seleniumbase import Driver
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import WebDriverWait
    from selenium.webdriver.support import expected_conditions as EC
    from bs4 import BeautifulSoup

    print(f"\n[1/4] Booting stealth browser to extract {target_date}...")
    driver = Driver(uc=True, headless=True) # Run headless so it doesn't interrupt you
    driver.get("https://scrandle.com/")
    time.sleep(4)
    
    # 1. Open History
    WebDriverWait(driver, 10).until(EC.element_to_be_clickable((By.XPATH, "//button[contains(., 'History')]"))).click()
    time.sleep(2)
    
   # 2. Find Date (With Multi-Month Navigation)
    print(f"      Scanning calendar for {target_date}...")
    date_btn = None
    
    for _ in range(12): # Scan up to 12 months back
        try:
            # Look for the exact date
            date_btn = driver.find_element(By.XPATH, f"//div[@data-iso-date='{target_date}' and not(contains(@class, '-other-month-'))]")
            break # Found it! Break the loop.
        except:
            try:
                # If not found, click the "Previous Month" arrow
                prev_button = driver.find_element(By.CSS_SELECTOR, "nav.air-datepicker-nav div[data-action='prev'], .air-datepicker-nav--action[data-action='prev']")
                driver.execute_script("arguments[0].click();", prev_button)
                time.sleep(1) # Wait for Svelte to render the older month
            except Exception as e:
                print("      Reached the beginning of the calendar.")
                break
                
    if date_btn:
        driver.execute_script("arguments[0].click();", date_btn)
    else:
        print(f"CRITICAL ERROR: Could not find {target_date} on the calendar.")
        driver.quit()
        return []
    
    # 3. Hit Play
    time.sleep(2)
    WebDriverWait(driver, 5).until(EC.element_to_be_clickable((By.XPATH, "//button[text()='Play']"))).click()
    time.sleep(2)

    # 4. Speedrun
    print("      Speedrunning to summary page...")
    for _ in range(10):
        try:
            cards = WebDriverWait(driver, 5).until(EC.presence_of_all_elements_located((By.XPATH, "//div[contains(@class, 'scran') and not(contains(@class, 'locked'))]")))
            driver.execute_script("arguments[0].click();", cards[0])
            time.sleep(1.5)
        except:
            pass

    # 5. Extract Summary Data
    print("      Extracting image URLs and features...")
    day_data = []
    seen_images = set()
    WebDriverWait(driver, 10).until(EC.presence_of_element_located((By.CSS_SELECTOR, "a.page-link")))
    
    for round_num in range(1, 11):
        page_btn = driver.find_element(By.XPATH, f"//a[contains(@class, 'page-link') and text()='{round_num}']")
        driver.execute_script("arguments[0].click();", page_btn)
        time.sleep(0.5)
        
        soup = BeautifulSoup(driver.page_source, 'html.parser')
        cards = soup.find_all('div', class_=lambda x: x and 'scran-card' in x)
        
        for card in cards:
            style = card.get('style', '')
            match = re.search(r'url\([\'"]*([^\'"]+)[\'"]*\)', style)
            if not match: continue
            
            img_url = match.group(1)
            if img_url in seen_images: continue
            seen_images.add(img_url)
            
            day_data.append({
                "round": round_num,
                "caption": card.find('div', class_='title').text.strip() if card.find('div', class_='title') else "",
                "price_text": card.find('div', class_='subtitle').text.strip() if card.find('div', class_='subtitle') else "",
                "image_url": img_url
            })
    driver.quit()
    return day_data

def download_game_images(day_data):
    """Downloads the 20 images to a temp folder for real-time Tkinter display."""
    print(f"\n[2/4] Downloading {len(day_data)} images for real-time play...")
    os.makedirs(TEMP_IMG_DIR, exist_ok=True)
    
    for i, item in enumerate(day_data):
        ext = item['image_url'].split('.')[-1].split('?')[0]
        if len(ext) > 4: ext = 'jpg'
        
        local_path = os.path.join(TEMP_IMG_DIR, f"item_{i}.{ext}")
        item['local_img_path'] = local_path # Save the local path into the dictionary
        
        if not os.path.exists(local_path):
            img_data = requests.get(item['image_url']).content
            with open(local_path, 'wb') as f:
                f.write(img_data)
        print(f"      Downloaded image {i+1}/20")
    return day_data


import pandas as pd # Make sure to add this to your imports at the top!

# =====================================================================
# --- MODULAR DATA MANAGER (CAN BE REMOVED FOR FINAL .EXE BUILD) ---
# =====================================================================

def get_local_or_scrape_data(target_date):
    """
    Checks if the date exists in the local CSV dataset.
    If yes: Loads local files instantly from the CSV.
    If no: Scrapes live, downloads images, and appends to master_dataset.csv.
    """
    # Sanitize input: Converts "2026/05/28" or "2026_05_28" to "2026-05-28"
    target_date = target_date.replace("/", "-").replace("_", "-")
    
    # Format pathways
    image_dir = os.path.join("data", "scrandle_images")
    master_csv_path = os.path.join("data", "master_dataset.csv")
    json_path = os.path.join("data", "scrandle_dataset", f"{target_date.replace('-', '_')}.json")

    # --- PATH A: READ DIRECTLY FROM THE MASTER CSV ---
    if os.path.exists(master_csv_path):
        try:
            # Let Pandas read your existing header naturally
            df = pd.read_csv(master_csv_path)
            
            # Filter the dataframe for rows where the image path contains our target date
            day_df = df[df['image_path'].str.contains(target_date, na=False)]
            
            if not day_df.empty and len(day_df) >= 20:
                print(f"\n[1/4] Date {target_date} found in master CSV! Bypassing scraper.")
                
                day_data = []
                for _, row in day_df.iterrows():
                    filename = os.path.basename(row['image_path'].replace("\\", "/"))
                    local_path = os.path.join(image_dir, filename)
                    
                    if not os.path.exists(local_path):
                         print(f"      Warning: Missing image file at {local_path}.")

                    day_data.append({
                        "caption": row['caption'],
                        "price_text": str(row['price']),
                        "local_img_path": local_path,
                        # FIX: Point exactly to your custom header name
                        "percentage": str(row['scran_percentage']) 
                    })
                
                print("\n[2/4] Local images and CSV data mapped successfully.")
                return day_data
        except Exception as e:
            print(f"Error reading CSV: {e}")

    # --- PATH B: NEW DATE (SCRAPE & UPDATE REPOSITORY) ---
    print(f"\n[1/4] Date {target_date} not found in CSV. Booting stealth scraper...")
    raw_data = background_scrape_day(target_date) 
    
    if not raw_data or len(raw_data) < 20:
        return []

    print(f"\n[2/4] Downloading images and updating master CSV...")
    os.makedirs(image_dir, exist_ok=True)
    new_csv_rows = []

    for i, item in enumerate(raw_data):
        round_num = (i // 2) + 1
        pic_num = (i % 2) + 1
        
        ext = item['image_url'].split('.')[-1].split('?')[0]
        if len(ext) > 4 or not ext: ext = 'jpg'
        
        base_name = f"{target_date}_round{round_num}_{pic_num}"
        local_path = os.path.join(image_dir, f"{base_name}.{ext}")
        
        if not os.path.exists(local_path):
            img_data = requests.get(item['image_url']).content
            with open(local_path, 'wb') as f:
                f.write(img_data)
        
        item['local_img_path'] = local_path
        
        # FIX: Ensure the dictionary key perfectly matches your CSV header when appending
        new_csv_rows.append({
            "image_path": os.path.join("scrandle_images", f"{base_name}.{ext}"), 
            "caption": item['caption'],
            "price": item['price_text'],
            "scran_percentage": item.get('percentage', '0%') 
        })

    # Save JSON backup
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, 'w') as f:
        json.dump(raw_data, f, indent=4)
        
    # Append to CSV safely
    df_new = pd.DataFrame(new_csv_rows)
    if os.path.exists(master_csv_path):
        # We append without headers so it doesn't write the column names into row 3600
        df_new.to_csv(master_csv_path, mode='a', header=False, index=False)
    else:
        df_new.to_csv(master_csv_path, index=False) 
        
    print(f"      Successfully added {target_date} to local directories and CSV!")
    return raw_data
# =====================================================================
def load_ml_pipeline():
    """Initializes PyTorch and HuggingFace assets."""
    print("\n[3/4] Loading ConvNeXt-Tiny and DistilBERT models into memory...")
    
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    
    # Initialize your architecture
    model = ScrandleFusionRegressor() 
    
    # Load your trained weights (ensure MODEL_WEIGHTS_PATH is correct at the top of the file)
    model.load_state_dict(torch.load(MODEL_WEIGHTS_PATH, map_location=torch.device('cpu')))
    
    # Set to evaluation mode (turns off Dropout and gradients)
    model.eval()
    
    print("      Weights loaded successfully.")
    return model, tokenizer

if __name__ == "__main__":
    # --- PRE-FLIGHT CHECKLIST ---
    print(f"=== INITIALIZING SCRANDLE EMULATOR FOR {TARGET_DATE} ===")
    
    # 1 & 2. Get Data (Local or Scrape)
    game_data = get_local_or_scrape_data(TARGET_DATE)
    
    if not game_data or len(game_data) < 20:
        print("CRITICAL ERROR: Failed to load or extract full day data. Aborting.")
        exit()
        
    
    # 3. Load the Machine Learning Models
    model, tokenizer = load_ml_pipeline()
    
    # 4. Launch the Game UI
    print("\n[4/4] Data prepped. Launching UI...")
    root = tk.Tk()
    app = ScrandleEmulatorApp(root, game_data, model, tokenizer)
    root.mainloop()