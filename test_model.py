import os
import pickle
import pandas as pd

LOCAL_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(LOCAL_DIR, "model.pkl")
with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)

DATA_PATH = os.path.join(LOCAL_DIR, "heart.csv")
df = pd.read_csv(DATA_PATH)
x = df.drop('target', axis=1)

sample_input = x.iloc[0].tolist()

prediction = model.predict([sample_input])

print("Prediction:", prediction)