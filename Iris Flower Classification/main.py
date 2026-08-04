import pandas as pd
import xgboost as xgb
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

# 1. Load and prepare
df = pd.read_csv('iris.csv')
X = df.drop('Species', axis=1)
le = LabelEncoder()
y = le.fit_transform(df['Species'])

# 2. Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Train with Tuning
model = xgb.XGBClassifier(objective='multi:softmax', num_class=3, eval_metric='mlogloss')
param_grid = {'max_depth': [3, 4], 'learning_rate': [0.1, 0.05], 'n_estimators': [50, 100]}

grid = GridSearchCV(model, param_grid, cv=3)
grid.fit(X_train, y_train)

# 4. Save artifacts
joblib.dump(grid.best_estimator_, 'model.pkl')
joblib.dump(le, 'encoder.pkl')

print(f"Training Complete. Best Params: {grid.best_params_}")
print(f"Accuracy: {accuracy_score(y_test, grid.predict(X_test)):.4f}")