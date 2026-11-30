from pathlib import Path
import pickle

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .model_utils import normalize_text


ROOT = Path(__file__).resolve().parents[1]
with open(ROOT / "models" / "best_model.pkl", "rb") as file:
    model = pickle.load(file)
with open(ROOT / "models" / "tfidf_vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)

app = FastAPI(title="Cyberbullying Message Detection API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    message: str = Field(min_length=1, max_length=5000)


@app.get("/api/health")
def health():
    return {"status": "ok", "model": "regularized-logistic-regression"}


@app.post("/api/predict")
def predict(request: PredictionRequest):
    message = request.message.strip()
    normalized = normalize_text(message)
    if not normalized:
        raise HTTPException(status_code=422, detail="Please enter a message with letters.")
    features = vectorizer.transform([normalized])
    probabilities = model.predict_proba(features)[0]
    label = int(model.classes_[probabilities.argmax()])
    return {
        "label": label,
        "prediction": "Cyberbullying" if label == 1 else "Not Cyberbullying",
        "confidence": round(float(probabilities.max()) * 100, 2),
        "probabilities": {
            "not_cyberbullying": round(float(probabilities[0]) * 100, 2),
            "cyberbullying": round(float(probabilities[1]) * 100, 2),
        },
        "characters": len(message),
        "words": len(message.split()),
    }
