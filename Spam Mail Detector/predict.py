import os
os.environ['NLTK_DISABLE_IMPORT_SECURITY'] = '1'

import joblib
import re
import nltk
from nltk.corpus import stopwords

# Load NLTK stopwords
try:
    stop_words = set(stopwords.words('english'))
except Exception:
    stop_words = set()

# Load saved production artifacts
model = joblib.load('spam_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')
le = joblib.load('label_encoder.pkl')

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    tokens = text.split()
    filtered_tokens = [word for word in tokens if word not in stop_words]
    return " ".join(filtered_tokens)

def predict_email(text_message):
    clean_text = preprocess_text(text_message)
    vec_input = vectorizer.transform([clean_text])
    prediction = model.predict(vec_input)
    predicted_label = le.inverse_transform(prediction)[0]
    return predicted_label

# Test samples
test_messages = [
    "WINNER!! As a valued network customer you have been selected to receive a £900 prize reward! To claim call 09061701461.",
    "FreeMsg Hey there darling it's been 3 weeks now and no word back! Text back for fun!",
    "Hey, are we still meeting for lunch at 2 PM today?",
    "Can you please send me the report when you get a chance?"
]

print("--- Testing Inference Pipeline ---")
for msg in test_messages:
    result = predict_email(msg)
    print(f"Message: '{msg}'\nPrediction: --> **{result.upper()}** <--\n")