from fastapi import FastAPI
from pydantic import BaseModel
from datetime import datetime
from typing import List, Optional
import uvicorn
from realtime_engine import RealTimePredictionEngine
import os

app = FastAPI(title="Smart Building Energy Prediction API", version="1.0")

# Ініціалізація engine при старті
engine = None

@app.on_event("startup")
async def startup():
    global engine
    if os.path.exists('models/lstm_energy.keras'):
        engine = RealTimePredictionEngine()
        print("Prediction engine loaded")
    else:
        print("WARNING: Model not found. Run main.py first.")

class SensorReading(BaseModel):
    energy_kwh: float
    temp_indoor: float
    temp_outdoor: float
    light_level: float
    occupancy: float
    weather: str = "sunny"
    timestamp: Optional[str] = None

class PredictionResponse(BaseModel):
    predictions_24h: List[float]
    anomaly_detected: bool
    anomaly_score: float
    message: str

@app.get("/")
def root():
    return {
        "status": "running",
        "model_loaded": engine is not None,
        "endpoints": ["/predict", "/health", "/docs"]
    }

@app.get("/health")
def health():
    return {"status": "ok", "model": engine is not None}

@app.post("/predict", response_model=PredictionResponse)
def predict(reading: SensorReading):
    if engine is None:
        return PredictionResponse(
            predictions_24h=[],
            anomaly_detected=False,
            anomaly_score=0,
            message="Model not loaded. Train first."
        )
    
    obs = reading.dict()
    if not obs.get('timestamp'):
        obs['timestamp'] = datetime.now().isoformat()
    
    engine.add_observation(obs)
    
    preds, err = engine.predict_next_24h()
    is_anom, score = engine.detect_anomaly(reading.energy_kwh)
    
    return PredictionResponse(
        predictions_24h=preds if preds else [],
        anomaly_detected=is_anom,
        anomaly_score=round(score, 2),
        message=err or "OK"
    )

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
