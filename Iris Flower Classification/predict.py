import joblib
import pandas as pd

model = joblib.load('model.pkl')
le = joblib.load('encoder.pkl')

# Example input
sample = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]],
                      columns=['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm'])

prediction = model.predict(sample)
print(f"Predicted Species: {le.inverse_transform(prediction)[0]}")