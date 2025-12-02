import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
import joblib

# -----------------------------
# LOAD DATASET (PLACE CSV IN SAME FOLDER)
# -----------------------------
df = pd.read_csv("air_quality.csv")   # ← YOUR DATASET GOES HERE

# Select features
FEATURE_COLS = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3"]
TARGET_COL = "AQI"

df = df[FEATURE_COLS + [TARGET_COL]].dropna()

X = df[FEATURE_COLS]
y = df[TARGET_COL]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = RandomForestRegressor()
model.fit(X_train, y_train)

# Evaluate
preds = model.predict(X_test)
print("R2 score:", r2_score(y_test, preds))
print("MAE:", mean_absolute_error(y_test, preds))

# Save model
joblib.dump(model, "aq_model.pkl")
joblib.dump(FEATURE_COLS, "aq_features.pkl")

print("Model saved successfully!")
