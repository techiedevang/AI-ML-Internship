import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import joblib

# 1. Load the data first
df = pd.read_csv('iris.csv')

# 2. Visual 1: Pairplot
sns.pairplot(df, hue='Species', markers=["o", "s", "D"])
plt.savefig('pairplot.png')
plt.show()

# 3. Visual 2: Confusion Matrix
# We need to load the model and test data to get the confusion matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Re-prepare X and y so we can generate predictions for the matrix
X = df.drop('Species', axis=1)
le = LabelEncoder()
y = le.fit_transform(df['Species'])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Load your trained model
model = joblib.load('model.pkl')
y_pred = model.predict(X_test)

# Generate and save the heatmap
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('confusion_matrix.png')
plt.show()