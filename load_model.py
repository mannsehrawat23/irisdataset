import joblib
import numpy as np

# Load trained model
model = joblib.load("iris_model.pkl")

# Sample input (sepal & petal measurements)
sample = np.array([[5.1, 3.5, 1.4, 0.2]])

prediction = model.predict(sample)

print("Predicted class:", prediction)

