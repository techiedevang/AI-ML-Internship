import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score
import xgboost as xgb

# 1. Load Dataset from your local CSV file
print("Loading dataset from housing.csv...")
df = pd.read_csv('housing.csv')

# Handle categorical text columns if present (e.g., 'ocean_proximity' in standard housing datasets)
if 'ocean_proximity' in df.columns:
    df = pd.get_dummies(df, columns=['ocean_proximity'], drop_first=True)

# Define features (X) and target (y)
# (Assuming the target column is 'median_house_value' or the last column)
target_column = 'median_house_value' if 'median_house_value' in df.columns else df.columns[-1]
X = df.drop(columns=[target_column])
y = df[target_column]

# 2. Handle Missing Data (crucial for housing datasets like median_house_hold values)
print("Handling missing data...")
imputer = SimpleImputer(strategy='median')
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

# 3. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X_imputed, y, test_size=0.2, random_state=42)

# 4. Feature Normalization / Scaling
print("Scaling input features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Train XGBoost Regressor with Hyperparameter Tuning
print("Training XGBoost regression model...")
model = xgb.XGBRegressor(objective='reg:squarederror', random_state=42)

param_grid = {
    'max_depth': [3, 5],
    'learning_rate': [0.05, 0.1],
    'n_estimators': [100, 200]
}

grid = GridSearchCV(model, param_grid, cv=3, scoring='neg_mean_squared_error', n_jobs=-1)
grid.fit(X_train_scaled, y_train)

# 6. Evaluate Model Performance
best_model = grid.best_estimator_
y_pred = best_model.predict(X_test_scaled)

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n--- Model Evaluation ---")
print(f"Best Parameters: {grid.best_params_}")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"R-Squared Score (R2): {r2:.4f}")

# 7. Save Artifacts for Production Deployment
joblib.dump(best_model, 'housing_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(imputer, 'imputer.pkl')
print("\nTraining complete. Model, scaler, and imputer saved successfully.")