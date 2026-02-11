
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
from fastapi import HTTPException
import joblib
import numpy as np
import pickle
import os
import logging


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


app = FastAPI()

model = None

@app.on_event("startup")
def load_model():
    global model
    try:
        model_path = os.getenv("MODEL_PATH", "model.pkl")
        model = joblib.load(model_path)
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error("Failed to load model", exc_info=True)
        raise e


class PredictionInput(BaseModel):
    features: List[float]


class BatchPredictInput(BaseModel):
    instances: List[List[float]]

@app.post("/predict")
def predict(input_data: PredictionInput):
    features = np.array(input_data.features).reshape(1, -1)
    prediction = model.predict(features)[0]
    return {"prediction": int(prediction)}

@app.post("/predict-batch")
def predict_batch(data: BatchPredictInput):
    X = np.array(data.instances)
    predictions = model.predict(X)

    return {
        "num_samples": len(predictions),
        "predictions": predictions.tolist()
    }

@app.get("/health")
def health_check():
    if model is None:
        return {"status": "model not loaded"}
    return {"status": "ok"}

