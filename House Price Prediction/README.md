# House Price Prediction using XGBoost

## 1. Project Overview
This project constructs a robust machine learning regression pipeline to predict real estate property prices based on various numerical demographic and structural attributes (such as median income, average rooms, and geographical location). By utilizing an optimized **XGBoost Regressor**, the model achieves high predictive precision.

## 2. Technical Stack
* **Language:** Python 3.x
* **Libraries:** 
    * `XGBoost`: Advanced gradient boosting regression framework.
    * `Scikit-Learn`: Data pipelines, imputation, scaling, and metrics evaluation.
    * `Pandas/NumPy`: Tabular data processing.
    * `Joblib`: Model serialization.

## 3. Methodology & Pipeline
1. **Data Imputation:** Addressed potential missing values using `SimpleImputer` configured with the median strategy to protect against dataset anomalies.
2. **Feature Scaling:** Applied `StandardScaler` normalization to standardize numerical features, ensuring uniform variance across inputs.
3. **Model Optimization:** Trained an `XGBRegressor` through 3-fold cross-validation (`GridSearchCV`) targeting parameters like `max_depth` and `learning_rate` to control variance and prevent overfitting.
4. **Serialization:** Saved the trained model, feature scaler, and imputer into independent `.pkl` files to build a reproducible inference workflow.

## 4. Challenges & Solutions
* **Feature Scale Discrepancies:** Real estate features often operate on completely different scales (e.g., room counts vs. population values). Handled this via standard score transformation (`StandardScaler`) to stabilize gradient updates.
* **Outlier Sensitivity:** Housing datasets are prone to extreme price valuations. Using tree-based gradient boosting via XGBoost provided inherent resilience against isolated outliers compared to traditional linear modeling techniques.

## 5. How to Run
1. Install requirements: `pip install pandas numpy scikit-learn xgboost joblib`
2. Run training: Execute `main.py` to generate the regression artifacts.
3. Run predictions: Execute `predict.py` to calculate valuations for custom input data.