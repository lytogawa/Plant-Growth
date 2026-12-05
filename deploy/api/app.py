"""REST API: uvicorn deploy.api.app:app --reload   (setelah menjalankan export.py)"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI
from pydantic import BaseModel

M = Path(__file__).resolve().parents[2] / "models"
meta = json.loads((M / "model_meta.json").read_text())
sess = ort.InferenceSession(str(M / "plant_growth.onnx"))
app = FastAPI(title="Plant Growth Predictor")


class Input(BaseModel):
    Blue: float
    Red: float
    White: float
    Far_red: float
    Sucrose: float


@app.get("/meta")
def info():
    return meta


@app.post("/predict")
def predict(x: Input):
    v = np.array([[x.Blue, x.Red, x.White, x.Far_red, x.Sucrose]], dtype=np.float32)
    y = sess.run(None, {"input": v})[0][0]
    return dict(zip(meta["targets"], map(float, y)))
