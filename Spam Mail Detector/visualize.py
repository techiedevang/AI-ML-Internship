import os
os.environ['NLTK_DISABLE_IMPORT_SECURITY'] = '1'

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import confusion_matrix

# 1. Load dataset & saved model artifacts
if os.path.exists('SMSSpamCollection'):
    df = pd.read_csv('SMSSpamCollection', sep='\t', names=['label', 'message'], encoding='utf-8')
else:
    df = pd.read_csv('spam.csv', encoding='latin-1', on_bad_lines='skip')
    df = df[['v1', 'v2']]
    df.columns = ['label', 'message']

model = joblib.load('spam_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')
le = joblib.load('label_encoder.pkl')

# 2. Visual 1: Class Distribution
plt.figure(figsize=(6, 4))
sns.countplot(x='label', data=df, hue='label', legend=False, palette='viridis')
plt.title('Spam vs Ham Class Distribution')
plt.xlabel('Message Label')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('class_distribution.png')
plt.close()

# 3. Visual 2: Confusion Matrix Evaluation
import re
import nltk
from nltk.corpus import stopwords
try:
    stop_words = set(stopwords.words('english'))
except Exception:
    stop_words = set()

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    tokens = text.split()
    filtered_tokens = [word for word in tokens if word not in stop_words]
    return " ".join(filtered_tokens)

df['clean_message'] = df['message'].apply(preprocess_text)
X_tfidf = vectorizer.transform(df['clean_message'])
y_true = le.transform(df['label'])
y_pred = model.predict(X_tfidf)

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', xticklabels=le.classes_, yticklabels=le.classes_)
plt.title('Spam Detector Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
plt.close()

print("Visualizations created: 'class_distribution.png' and 'confusion_matrix.png'")
