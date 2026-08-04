import os
os.environ['NLTK_DISABLE_IMPORT_SECURITY'] = '1'

import pandas as pd
import numpy as np
import re
import joblib
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import xgboost as xgb

# Download NLTK stopwords if not already present
nltk.download('stopwords')
stop_words = set(stopwords.lower_words('english')) if hasattr(stopwords, 'lower_words') else set(stopwords.words('english'))

# 1. Load Dataset
print("Loading dataset...")
if os.path.exists('SMSSpamCollection'):
    df = pd.read_csv('SMSSpamCollection', sep='\t', names=['label', 'message'], encoding='utf-8')
else:
    df = pd.read_csv('spam.csv', encoding='latin-1', on_bad_lines='skip')
    df = df[['v1', 'v2']]
    df.columns = ['label', 'message']

# 2. Text Preprocessing Function
def preprocess_text(text):
    # Lowercase
    text = text.lower()
    # Remove punctuation and numbers
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    # Tokenize and remove stopwords
    tokens = text.split()
    filtered_tokens = [word for word in tokens if word not in stop_words]
    return " ".join(filtered_tokens)

print("Preprocessing text data...")
df['clean_message'] = df['message'].apply(preprocess_text)

# 3. Target Encoding (Ham = 0, Spam = 1)
le = LabelEncoder()
y = le.fit_transform(df['label'])

# 4. Feature Extraction using TF-IDF
print("Extracting features using TF-IDF...")
vectorizer = TfidfVectorizer(max_features=3000) # Limit features to prevent extreme dimensionality
X = vectorizer.fit_transform(df['clean_message'])

# 5. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 6. Train XGBoost Model with Grid Search
print("Training XGBoost model (with hyperparameter tuning)...")
model = xgb.XGBClassifier(objective='binary:logistic', eval_metric='logloss')

param_grid = {
    'max_depth': [4, 6],
    'learning_rate': [0.1, 0.2],
    'n_estimators': [100, 150]
}

grid = GridSearchCV(model, param_grid, cv=3, scoring='f1', n_jobs=-1)
grid.fit(X_train, y_train)

# 7. Evaluate Performance
best_model = grid.best_estimator_
y_pred = best_model.predict(X_test)

print("\n--- Model Evaluation ---")
print(f"Best Parameters: {grid.best_params_}")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=le.classes_))

# 8. Save Artifacts for Production
joblib.dump(best_model, 'spam_model.pkl')
joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')
joblib.dump(le, 'label_encoder.pkl')
print("\nTraining complete. Model, vectorizer, and encoder saved successfully.")