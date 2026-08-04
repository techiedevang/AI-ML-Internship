# Spam Mail Detector using XGBoost

## 1. Project Overview
This project builds an automated Natural Language Processing (NLP) pipeline to classify messages/emails as either **Spam** or **Ham** (legitimate). By pairing TF-IDF text vectorization with an optimized **XGBoost** gradient-boosting classifier, the system accurately detects unwanted communications.

## 2. Technical Stack
* **Language:** Python 3.x
* **Libraries:** 
    * `XGBoost`: Gradient boosting classification framework.
    * `Scikit-Learn`: Pipeline utilities, metric evaluations, and TF-IDF extraction.
    * `NLTK`: Stopword removal and text cleaning.
    * `Pandas/NumPy`: Data manipulation.
    * `Joblib`: Model and vectorizer serialization.

## 3. Methodology & Pipeline
1. **Data Preprocessing:** Cleaned raw text by stripping punctuation, transforming strings to lowercase, and eliminating common English stop-words via NLTK.
2. **Feature Extraction:** Converted raw textual tokens into weighted numerical representations using **TF-IDF (Term Frequency-Inverse Document Frequency)**, capped at 3,000 features.
3. **Model Optimization:** Trained an `XGBClassifier` using `GridSearchCV` across parameters like `max_depth` and `learning_rate` with 3-fold cross-validation to maximize classification F1-score.
4. **Serialization:** Saved the trained model, TF-IDF vectorizer, and label encoder separately to guarantee reliable real-time inference.

## 4. Challenges & Solutions
* **Text Sparsity:** Text datasets yield high-dimensional, sparse matrices. Limited the max feature space in `TfidfVectorizer` to avoid memory overhead while preserving informative word frequencies.
* **Class Imbalance:** Spam datasets often contain more ham than spam. Handled this by utilizing stratified data splitting and prioritizing the **F1-score** metric rather than raw accuracy during grid search.

## 5. How to Run
1. Place your dataset file named `spam.csv` in the root directory.
2. Install dependencies: `pip install pandas scikit-learn xgboost nltk joblib`
3. Execute training: Run `main.py` to generate `.pkl` artifact files.
4. Test predictions: Run `predict.py` to classify custom text prompts.