import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# 1. Load dataset and artifacts
df = pd.read_csv('housing.csv')
model = joblib.load('housing_model.pkl')
scaler = joblib.load('scaler.pkl')
imputer = joblib.load('imputer.pkl')

# 2. Visual 1: Price Distribution Plot
plt.figure(figsize=(10, 5))
sns.histplot(df['median_house_value'], kde=True, bins=50, color='skyblue')
plt.title('House Price Distribution (Median House Value)')
plt.xlabel('Median House Value ($)')
plt.ylabel('Frequency')
plt.tight_layout()
plt.savefig('price_distribution.png')
plt.close()

# 3. Visual 2: Actual vs Predicted Prices Plot
# Prepare features like in main.py
if 'ocean_proximity' in df.columns:
    df_encoded = pd.get_dummies(df, columns=['ocean_proximity'], drop_first=True)
else:
    df_encoded = df.copy()

target_col = 'median_house_value' if 'median_house_value' in df_encoded.columns else df_encoded.columns[-1]
X = df_encoded.drop(columns=[target_col])
y = df_encoded[target_col]

X_imputed = pd.DataFrame(imputer.transform(X), columns=X.columns)
X_scaled = scaler.transform(X_imputed)
y_pred = model.predict(X_scaled)

plt.figure(figsize=(8, 6))
plt.scatter(y, y_pred, alpha=0.3, color='purple')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
plt.title('Actual vs Predicted House Prices')
plt.xlabel('Actual Price ($)')
plt.ylabel('Predicted Price ($)')
plt.tight_layout()
plt.savefig('actual_vs_predicted.png')
plt.close()

print("Visualizations created: 'price_distribution.png' and 'actual_vs_predicted.png'")
