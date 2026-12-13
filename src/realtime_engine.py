import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import load_model
from datetime import datetime, timedelta
import os

class RealTimePredictionEngine:
    """Real-time prediction engine для IoT системи."""
    
    def __init__(self, model_dir='models'):
        self.model = load_model(f'{model_dir}/lstm_energy.keras')
        self.scaler = joblib.load(f'{model_dir}/scaler.pkl')
        self.le = joblib.load(f'{model_dir}/label_encoder.pkl')
        self.seq_length = 48
        self.pred_horizon = 24
        self.feature_cols = ['energy_kwh', 'temp_indoor', 'temp_outdoor', 
                            'light_level', 'occupancy', 'hour', 'day_of_week', 
                            'weather_encoded', 'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos']
        self.buffer = []  # буфер останніх спостережень
        self.anomaly_threshold = 15.0  # kWh відхилення
        
    def add_observation(self, obs: dict):
        """Додати нове спостереження з датчиків."""
        ts = obs.get('timestamp', datetime.now())
        if isinstance(ts, str):
            ts = pd.to_datetime(ts)
        
        row = {
            'energy_kwh': obs['energy_kwh'],
            'temp_indoor': obs['temp_indoor'],
            'temp_outdoor': obs['temp_outdoor'],
            'light_level': obs['light_level'],
            'occupancy': obs['occupancy'],
            'hour': ts.hour,
            'day_of_week': ts.weekday(),
            'weather': obs.get('weather', 'sunny'),
        }
        row['weather_encoded'] = self.le.transform([row['weather']])[0]
        row['hour_sin'] = np.sin(2 * np.pi * row['hour'] / 24)
        row['hour_cos'] = np.cos(2 * np.pi * row['hour'] / 24)
        row['dow_sin'] = np.sin(2 * np.pi * row['day_of_week'] / 7)
        row['dow_cos'] = np.cos(2 * np.pi * row['day_of_week'] / 7)
        
        self.buffer.append(row)
        if len(self.buffer) > self.seq_length + 10:
            self.buffer = self.buffer[-self.seq_length:]
    
    def predict_next_24h(self):
        """Прогноз споживання на наступні 24 години."""
        if len(self.buffer) < self.seq_length:
            return None, "Недостатньо історії (потрібно мінімум 48 годин)"
        
        recent = pd.DataFrame(self.buffer[-self.seq_length:])
        scaled = self.scaler.transform(recent[self.feature_cols].values)
        X = scaled.reshape(1, self.seq_length, -1)
        
        pred_scaled = self.model.predict(X, verbose=0)[0]
        
        # Inverse transform
        dummy = np.zeros((self.pred_horizon, len(self.feature_cols)))
        dummy[:, 0] = pred_scaled
        predictions = self.scaler.inverse_transform(dummy)[:, 0]
        
        return predictions.tolist(), None
    
    def detect_anomaly(self, current_energy: float, predicted_energy: float = None):
        """Проста детекція аномалій на основі відхилення."""
        if predicted_energy is None and len(self.buffer) >= 2:
            predicted_energy = self.buffer[-2]['energy_kwh']  # попереднє значення як baseline
        
        if predicted_energy is None:
            return False, 0.0
        
        error = abs(current_energy - predicted_energy)
        is_anomaly = error > self.anomaly_threshold
        return is_anomaly, error

def simulate_realtime_sensors(engine, n_steps=5):
    """Демонстрація real-time симуляції."""
    print("\n=== Real-time Simulation ===")
    
    # Заповнюємо буфер історичними даними (спрощено)
    base_time = datetime.now() - timedelta(hours=50)
    for i in range(50):
        ts = base_time + timedelta(hours=i)
        obs = {
            'timestamp': ts,
            'energy_kwh': 25 + 15 * np.sin(2 * np.pi * ts.hour / 24) + np.random.normal(0, 2),
            'temp_indoor': 22 + np.random.normal(0, 0.5),
            'temp_outdoor': 10 + np.random.normal(0, 2),
            'light_level': max(0, 400 * np.sin(np.pi * (ts.hour - 6) / 12)),
            'occupancy': 60 if 8 <= ts.hour <= 18 else 10,
            'weather': np.random.choice(['sunny', 'cloudy', 'rainy'])
        }
        engine.add_observation(obs)
    
    # Симуляція нових спостережень
    for step in range(n_steps):
        current_ts = datetime.now() + timedelta(hours=step)
        current_energy = 28 + np.random.normal(0, 3)
        
        # Аномалія на кроці 3
        if step == 3:
            current_energy += 25
        
        obs = {
            'timestamp': current_ts,
            'energy_kwh': current_energy,
            'temp_indoor': 22.5,
            'temp_outdoor': 11.0,
            'light_level': 300,
            'occupancy': 70,
            'weather': 'cloudy'
        }
        engine.add_observation(obs)
        
        preds, err = engine.predict_next_24h()
        is_anom, error = engine.detect_anomaly(current_energy)
        
        print(f"\nКрок {step+1} | Energy: {current_energy:.1f} kWh")
        if is_anom:
            print(f"  ⚠️  АНОМАЛІЯ виявлена! Відхилення: {error:.1f} kWh")
        if preds:
            print(f"  Прогноз 24г: {[round(p, 1) for p in preds[:6]]}... (перші 6 год)")
        else:
            print(f"  {err}")

if __name__ == "__main__":
    engine = RealTimePredictionEngine()
    simulate_realtime_sensors(engine)
