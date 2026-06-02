import os
import json
import requests
import pandas as pd
import time

# --- Configuration ---
JSON_FOLDER = 'scrandle_dataset'  
IMAGE_FOLDER = 'scrandle_images'  
CSV_FILENAME = 'master_dataset.csv'

os.makedirs(IMAGE_FOLDER, exist_ok=True)
master_data = []

def download_image(img_url, save_path):
    """Downloads an image from a URL and saves it to the local disk."""
    try:
        response = requests.get(img_url, stream=True, timeout=10)
        response.raise_for_status() 
        with open(save_path, 'wb') as file:
            for chunk in response.iter_content(1024):
                file.write(chunk)
        return True
    except Exception as e:
        print(f"Failed to download {img_url}: {e}")
        return False

print(f"Starting extraction from {JSON_FOLDER}...")

# --- Main Extraction Loop ---
for filename in os.listdir(JSON_FOLDER):
    if not filename.endswith('.json'):
        continue
        
    date_id = filename.replace('.json', '') 
    filepath = os.path.join(JSON_FOLDER, filename)
    
    with open(filepath, 'r', encoding='utf-8') as f:
        try:
            daily_data = json.load(f)
        except json.JSONDecodeError:
            print(f"Error reading {filename}. Skipping.")
            continue

    # Loop through the 20 items in the day's JSON
    for index, item in enumerate(daily_data):
        
        # Calculate the round (1-10) and picture (1-2) based on the list index
        round_number = (index // 2) + 1
        picture_number = (index % 2) + 1
        
        img_url = item.get('image_url') 
        caption = item.get('caption', '')
        price = item.get('price_text', '') 
        scran_percentage = item.get('percentage', '')
        
        if not img_url:
            continue 
            
        ext = '.jpg'
        if '.png' in img_url.lower(): ext = '.png'
        if '.webp' in img_url.lower(): ext = '.webp'
            
        # Formats string precisely as YYYY-MM-DD_roundX_Y.jpg
        local_filename = f"{date_id}_round{round_number}_{picture_number}{ext}"
        local_filepath = os.path.join(IMAGE_FOLDER, local_filename)
        
        print(f"Downloading {local_filename}...")
        success = download_image(img_url, local_filepath)
        
        if success:
            master_data.append({
                'image_path': local_filepath,
                'caption': caption,
                'price': price,
                'scran_percentage': scran_percentage
            })
            
        time.sleep(0.5)

    # AUTOSAVING
  
    df = pd.DataFrame(master_data)
    df.to_csv(CSV_FILENAME, index=False, encoding='utf-8')
    print(f"--> Autosaved {len(df)} rows to {CSV_FILENAME}")

print(f"\nSuccess! Finished processing all files.")