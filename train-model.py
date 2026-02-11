import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import pickle
import os

LOCAL_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(LOCAL_DIR, "heart.csv")
MODEL_PATH = os.path.join(LOCAL_DIR, "model.pkl")

data = pd.read_csv(DATA_PATH)

data = data.drop_duplicates()

x = data.drop('target', axis=1)
y = data['target']

x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.2, random_state=42)

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

model = LogisticRegression(max_iter=1000)
model.fit(x_train_scaled, y_train)

with open(MODEL_PATH, "wb") as file:
    pickle.dump((model, scaler), file)