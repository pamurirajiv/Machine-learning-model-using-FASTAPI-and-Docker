import pandas as pd
import requests
import os

df = pd.read_csv(os.path.join(os.path.dirname(__file__), "heart.csv"))

x = df.drop('target', axis=1)

sample_input = x.iloc[0].tolist()

single_data = { "features": sample_input }

try:
    single_response = requests.post("http://localhost:8000/predict",
        json=single_data,
        timeout=5
    )
    single_response.raise_for_status()
except requests.exceptions.RequestException as e:
    print("API request failed:", e)
    exit()


label = "Heart Disease Detected" if single_response.json()["prediction"] == 1 else "No Heart Disease"

print("SINGLE PREDICTION")
print("Sent features:", sample_input)
print("Prediction:", single_response.json())
print("Diagnosis:", label)

batch_inputs = x.iloc[0:10].values.tolist()  

batch_data = {
    "instances": batch_inputs
    }
try:
    batch_response = requests.post("http://localhost:8000/predict-batch",
        json=batch_data,
        timeout=5
    )
    batch_response.raise_for_status()
except requests.exceptions.RequestException as e:
    print("API request failed:", e)
    exit()

print("\nBATCH PREDICTION")
print("Number of samples:", len(batch_inputs))
print("Predictions:", batch_response.json())
