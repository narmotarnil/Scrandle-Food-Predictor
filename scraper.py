from seleniumbase import Driver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from bs4 import BeautifulSoup
import time
import json
import os
import re

def open_history_menu(driver):
    """Helper function to click the 'History' button on the main SPA page"""
    try:
        history_btn_xpath = "//button[contains(., 'History') and contains(@class, 'main-button')]"
        history_btn = WebDriverWait(driver, 10).until(
            EC.element_to_be_clickable((By.XPATH, history_btn_xpath))
        )
        history_btn.click()
        time.sleep(2) 
        return True
    except Exception as e:
        print("Failed to find or click the History button.")
        return False

def collect_all_playable_dates(driver, base_url, max_months_back=12):
    """Navigates backwards through the calendar to gather all playable dates."""
    print("Loading Scrandle to build date blueprint...")
    driver.get(base_url)
    time.sleep(8) 
    
    if not open_history_menu(driver):
        return []
    
    all_iso_dates = set()
    
    for month_idx in range(max_months_back):
        print(f"Scanning calendar page {month_idx + 1}...")
        
        try:
            WebDriverWait(driver, 5).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, "div.air-datepicker-cell.-day-"))
            )
        except:
            print("Calendar cells not found, stopping scan.")
            break
            
        day_cells = driver.find_elements(By.CSS_SELECTOR, "div.air-datepicker-cell.-day-")
        new_dates_found = 0
        
        for cell in day_cells:
            iso_date = cell.get_attribute("data-iso-date")
            classes = cell.get_attribute("class")
            
            if iso_date and "-disabled-" not in classes and "-other-month-" not in classes:
                if iso_date not in all_iso_dates:
                    all_iso_dates.add(iso_date)
                    new_dates_found += 1
                    
        print(f"Found {new_dates_found} playable dates in this month view.")
        
        try:
            prev_button = driver.find_element(By.CSS_SELECTOR, "nav.air-datepicker-nav div[data-action='prev'], .air-datepicker-nav--action[data-action='prev']")
            prev_button.click()
            time.sleep(1.5) 
        except:
            print("Reached the beginning of the calendar. Stopping scan.")
            break
            
    return sorted(list(all_iso_dates), reverse=True)


def scrape_all_scrandles():
    output_dir = "scrandle_dataset"
    blueprint_file = "scrandle_blueprint.json"
    os.makedirs(output_dir, exist_ok=True)
    
    print("Booting up SeleniumBase Stealth Driver...")
    driver = Driver(uc=True)
    base_url = "https://scrandle.com/"
    
    try:
        # --- THE BLUEPRINT CACHE ---
        playable_dates = []
        if os.path.exists(blueprint_file):
            print(f"Found existing {blueprint_file}! Skipping calendar scan.")
            with open(blueprint_file, 'r') as f:
                playable_dates = json.load(f)
        else:
            print(f"No blueprint found. Scanning calendar history...")
            playable_dates = collect_all_playable_dates(driver, base_url, max_months_back=12)
            with open(blueprint_file, 'w') as f:
                json.dump(playable_dates, f, indent=4)
            print(f"Saved {len(playable_dates)} dates to {blueprint_file}.")
        
        # Step 2: Execution Loop
        for iso_date in playable_dates:
            file_path = os.path.join(output_dir, f"{iso_date}.json")
            
            if os.path.exists(file_path):
                print(f"Skipping {iso_date}: Already scraped.")
                continue
                
            print(f"\n--- Launching Round for Date: {iso_date} ---")
            
            driver.get(base_url)
            time.sleep(3)
            
            if not open_history_menu(driver):
                continue
            
            target_visible = False
            for _ in range(12):
                try:
                    xpath = f"//div[@data-iso-date='{iso_date}' and not(contains(@class, '-other-month-'))]"
                    date_button = driver.find_element(By.XPATH, xpath)
                    driver.execute_script("arguments[0].scrollIntoView();", date_button)
                    WebDriverWait(driver, 5).until(EC.element_to_be_clickable((By.XPATH, xpath)))
                    date_button.click()
                    target_visible = True
                    break
                except:
                    try:
                        prev_button = driver.find_element(By.CSS_SELECTOR, "nav.air-datepicker-nav div[data-action='prev'], .air-datepicker-nav--action[data-action='prev']")
                        prev_button.click()
                        time.sleep(1)
                    except:
                        break
            
            if not target_visible:
                print(f"Could not locate date cell for {iso_date}. Skipping.")
                continue
                
            try:
                play_btn_xpath = "//button[contains(@class, 'btn-primary') and text()='Play']"
                play_btn = WebDriverWait(driver, 5).until(
                    EC.element_to_be_clickable((By.XPATH, play_btn_xpath))
                )
                play_btn.click()
                print("Play button clicked! Initializing game...")
            except Exception as e:
                print(f"Could not find or click the Play button for {iso_date}. Skipping this day.")
                continue
                
            time.sleep(2)
            
            # Step 3: Bulletproof Speedrun
            print("Speedrunning game...")
            for i in range(10):
                clicked_successfully = False
                for attempt in range(3): 
                    try:
                        unlocked_cards_xpath = "//div[contains(@class, 'scran') and @role='button' and not(contains(@class, 'locked'))]"
                        cards = WebDriverWait(driver, 8).until(
                            EC.presence_of_all_elements_located((By.XPATH, unlocked_cards_xpath))
                        )
                        driver.execute_script("arguments[0].click();", cards[0])
                        clicked_successfully = True
                        time.sleep(2) 
                        break
                    except Exception:
                        time.sleep(1) 
                
                if not clicked_successfully:
                    print(f"Warning: Could not find fresh cards on round {i+1}.")
                    break 
                    
            print("Waiting for summary page pagination to render...")
            try:
                # Wait until the pagination block appears
                WebDriverWait(driver, 12).until(
                    EC.presence_of_element_located((By.CSS_SELECTOR, "a.page-link"))
                )
            except Exception as e:
                print("Summary page did not load in time. Moving to next date.")
                continue
            
            # --- THE FIX: SUMMARY PAGINATION EXTRACTION ---
            print("Extracting summary data page by page...")
            day_data = []
            seen_images = set() # Duplicate protection tracker
            
            # Loop through all 10 summary pages
            for round_num in range(1, 11):
                try:
                    # Target the specific pagination number
                    page_btn_xpath = f"//a[contains(@class, 'page-link') and text()='{round_num}']"
                    page_btn = WebDriverWait(driver, 5).until(
                        EC.presence_of_element_located((By.XPATH, page_btn_xpath))
                    )
                    
                    # JavaScript click to avoid Svelte animation intercepts
                    driver.execute_script("arguments[0].click();", page_btn)
                    time.sleep(0.5) # Quick pause for Svelte to swap the food cards
                    
                    # Parse the DOM for this specific round
                    soup = BeautifulSoup(driver.page_source, 'html.parser')
                    summary_cards = soup.find_all('div', class_=lambda x: x and 'scran-card' in x)
                    
                    for card in summary_cards:
                        style_attr = card.get('style', '')
                        
                        # Only process cards that actually have a background image set
                        # (This filters out empty wrapper divs)
                        if not style_attr or 'url(' not in style_attr:
                            continue
                            
                        img_url = None
                        match = re.search(r'url\([&quot;\'"]*([^&"\')]+)[&quot;\'"]*\)', style_attr)
                        if match: 
                            img_url = match.group(1)
                        
                        # Skip if we already scraped this exact image 
                        # (prevents Svelte DOM caching issues)
                        if img_url in seen_images:
                            continue
                        seen_images.add(img_url)
                                
                        title_tag = card.find('div', class_='title')
                        caption = title_tag.text.strip() if title_tag else None
                        
                        subtitle_tag = card.find('div', class_='subtitle')
                        price = subtitle_tag.text.strip() if subtitle_tag else None
                        
                        footer_tag = card.find('div', class_=lambda x: x and 'footer' in x)
                        percentage = footer_tag.text.strip() if footer_tag else None
                    
                        day_data.append({
                            "round": round_num,
                            "caption": caption,
                            "price_text": price,
                            "image_url": img_url,
                            "percentage": percentage
                        })
                except Exception as e:
                    print(f"Failed to scrape summary page {round_num}: {e}")
                    continue
                
            if day_data:
                with open(file_path, 'w', encoding='utf-8') as f:
                    json.dump(day_data, f, indent=4)
                print(f"Success! Extracted {len(day_data)} items to {iso_date}.json")
            else:
                print(f"Data extraction failed on {iso_date}. No valid summary cards found.")
                
    except Exception as e:
        print(f"An unexpected interrupt occurred: {e}")
    finally:
        print("\nShutting down driver...")
        driver.quit()
        print("All tasks completed.")

if __name__ == "__main__":
    scrape_all_scrandles()