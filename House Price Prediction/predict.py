import joblib
import pandas as pd
import numpy as np

# Load saved production artifacts
model = joblib.load('housing_model.pkl')
scaler = joblib.load('scaler.pkl')
imputer = joblib.load('imputer.pkl')

# Example input matching the exact column names from your housing.csv dataset
sample_data = pd.DataFrame([[
    3.5,    # housing_median_age
    500.0,  # total_rooms
    120.0,  # total_bedrooms
    300.0,  # population
    110.0,  # households
    4.5,    # median_income
    37.88,  # latitude
    -122.23 # longitude
]], columns=[
    'housing_median_age', 
    'total_rooms', 
    'total_bedrooms', 
    'population', 
    'households', 
    'median_income', 
    'latitude', 
    'longitude'
])

# If your dataset included the 'ocean_proximity' column (one-hot encoded), 
# make sure the sample data contains those columns too, or drop them during training.
# To handle any column mismatch automatically, we align columns with the imputer:
sample_data = sample_data.reindex(columns=imputer.feature_names_in_, fill_value=0)

# Apply preprocessing steps used during training
imputed_input = imputer.transform(sample_data)
scaled_input = scaler.transform(imputed_input)

# Predict price
predicted_price = model.predict(scaled_input)[0]

print("--- House Price Prediction ---")
print(f"Estimated Median House Value: ${predicted_price:,.2f}")