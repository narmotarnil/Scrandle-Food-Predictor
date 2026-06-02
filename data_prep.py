"""
dataset_cleaning.py

Cleans master_dataset.csv, creates train/validation/test splits,
and generates a distribution plot.
"""

import os
import re

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split


def clean_price_column(price_str):
    """
    Extract country and numeric price from strings such as:
    'USA | $12.50'
    'USA, $12.50'
    'USA: $12.50'
    """

    if pd.isna(price_str):
        return "", 0.0

    price_str = str(price_str).strip()

    for delimiter in ["|", ",", ":"]:
        if delimiter in price_str:
            parts = price_str.split(delimiter, 1)

            if len(parts) == 2:
                country = parts[0].strip()
                price_part = parts[1].strip()

                clean_num = re.sub(r"[^\d.]", "", price_part)

                try:
                    price_val = float(clean_num)
                except ValueError:
                    price_val = 0.0

                return country, price_val

    match = re.match(r"^([A-Z]{3})\s+(.*)", price_str)

    if match:
        country = match.group(1)
        price_part = match.group(2)

        clean_num = re.sub(r"[^\d.]", "", price_part)

        try:
            return country, float(clean_num)
        except ValueError:
            pass

    return "", 0.0


def clean_percentage(pct_str):
    """
    Convert strings like '56.5%' to float 56.5.
    """

    if pd.isna(pct_str):
        return 0.0

    clean_val = re.sub(r"[^\d.]", "", str(pct_str))

    return float(clean_val) if clean_val else 0.0


def extract_date_round(image_path):
    """
    Extract date and round from image path.

    Example:
    scrandle_images/2025-06-01_round1_1.webp
    """

    if pd.isna(image_path):
        return "", 0

    filename = os.path.basename(str(image_path))

    match = re.search(
        r"(\d{4}-\d{2}-\d{2})_round(\d+)_",
        filename
    )

    if match:
        return match.group(1), int(match.group(2))

    return "", 0


def create_clean_dataset(input_csv, output_csv):
    """
    Creates feature dataset only (no label).
    """

    df = pd.read_csv(input_csv)

    df[["country", "price_float"]] = df["price"].apply(
        lambda x: pd.Series(clean_price_column(x))
    )

    df["scran_value"] = df["scran_percentage"].apply(clean_percentage)

    df[["date", "round_num"]] = df["image_path"].apply(
        lambda x: pd.Series(extract_date_round(x))
    )

    df_final = df[
        [
            "image_path",
            "caption",
            "date",
            "round_num",
            "country",
            "price_float",
            "scran_value",
        ]
    ].dropna().reset_index(drop=True)

    df_final.to_csv(output_csv, index=False)

    print(f"Saved: {output_csv}")
    print(f"Rows: {len(df_final)}")

    return df_final


def create_splits(df):
    """
    Train/val/test using image_path + target only.
    """

    split_df = df[["image_path", "scran_value"]].dropna().reset_index(drop=True)

    split_df["target"] = split_df["scran_value"] / 100.0

    split_df = split_df[["image_path", "target"]]

    train_df, temp_df = train_test_split(
        split_df,
        test_size=0.20,
        random_state=42,
        shuffle=True
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=42,
        shuffle=True
    )

    train_df.to_csv("train.csv", index=False)
    val_df.to_csv("val.csv", index=False)
    test_df.to_csv("test.csv", index=False)

    print(len(train_df), len(val_df), len(test_df))

    return train_df, val_df, test_df


def verify_image_paths(splits):
    """
    Check for missing image files.
    """

    for name, split_df in splits.items():

        missing = split_df[
            ~split_df["image_path"].apply(os.path.exists)
        ]

        print(f"{name}: {len(missing)} missing files")


def create_distribution_plot(df):
    """
    Uses target derived from scran_value.
    """

    df = df.copy()
    df["target"] = df["scran_value"] / 100.0

    plt.figure(figsize=(8, 5))
    plt.hist(df["target"], bins=30)

    plt.title("Target Distribution")
    plt.xlabel("Target")
    plt.ylabel("Count")

    plt.tight_layout()
    plt.savefig("distribution.png")
    plt.close()


def main():

    input_csv = "master_dataset.csv"
    output_csv = "cleaned_dataset.csv"

    df = create_clean_dataset(input_csv, output_csv)

    train_df, val_df, test_df = create_splits(df)

    verify_image_paths({
        "train": train_df,
        "val": val_df,
        "test": test_df
    })

    create_distribution_plot(df)


if __name__ == "__main__":
    main()