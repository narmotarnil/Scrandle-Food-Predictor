import json
import re
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score


# ==========================================
# Load dataset
# ==========================================

df = pd.read_csv("master_dataset.csv")


# ==========================================
# Clean percentage
# ==========================================

def clean_percentage(x):
    if isinstance(x, str):
        return float(x.replace("%", "").strip())
    return float(x)


# ==========================================
# Extract numeric price
# ==========================================

def extract_price(price_text):

    numbers = re.findall(r"\d+\.?\d*", str(price_text))

    if len(numbers) == 0:
        return None

    return float(numbers[0])


df["scran_percentage"] = df["scran_percentage"].apply(clean_percentage)

df["price"] = df["price"].apply(extract_price)

df = df.dropna(subset=["price", "scran_percentage"])

print("Rows:", len(df))


# ==========================================
# Features and target
# ==========================================

X = df[["price"]]

y = df["scran_percentage"]


# ==========================================
# 80/10/10 split
# ==========================================

train_df, temp_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    random_state=42
)

X_train = train_df[["price"]]
y_train = train_df["scran_percentage"]

X_test = test_df[["price"]]
y_test = test_df["scran_percentage"]


# ==========================================
# Train model
# ==========================================

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)


# ==========================================
# Evaluate
# ==========================================

preds = model.predict(X_test)

mae = mean_absolute_error(y_test, preds)

rmse = mean_squared_error(
    y_test,
    preds
) ** 0.5

r2 = r2_score(
    y_test,
    preds
)

print("\nPrice-only Results")
print("MAE :", mae)
print("RMSE:", rmse)
print("R2  :", r2)


# ==========================================
# Save results
# ==========================================

results = {
    "model": "RandomForest Price-only Regression",
    "test_mae": float(mae),
    "test_rmse": float(rmse),
    "test_r2": float(r2)
}

with open(
    "price_only_results.json",
    "w"
) as f:
    json.dump(results, f, indent=4)
    