import os
import sys
import time
from data_generator import generate_historical_data
from train_model import train_model
from realtime_engine import RealTimePredictionEngine, simulate_realtime_sensors

def main():
    print("="*60)
    print("Smart Building Energy Prediction System")
    print("IoT + Machine Learning")
    print("="*60)
    
    data_path = 'data/historical_energy.csv'
    model_path = 'models/lstm_energy.keras'
    
    # 1. Генерація даних (завжди перегенеровуємо для чистоти)
    print("\n[STEP 1] Генерація історичних даних IoT-датчиків...")
    generate_historical_data(days=365, output_path=data_path)
    
    # 2. Навчання моделі
    if not os.path.exists(model_path):
        print("\n[STEP 2] Навчання LSTM моделі...")
        train_model(data_path=data_path)
    else:
        print("\n[STEP 2] Модель вже навчена, пропускаємо.")
    
    # 3. Real-time engine demo
    print("\n[STEP 3] Запуск Real-time Prediction Engine...")
    try:
        engine = RealTimePredictionEngine()
        simulate_realtime_sensors(engine, n_steps=6)
    except Exception as e:
        print(f"Помилка в real-time: {e}")
        print("Переконайтеся, що модель навчена.")
    
    print("\n" + "="*60)
    print("Система готова. Для API запустіть:")
    print("  uvicorn src.api:app --host 0.0.0.0 --port 8000")
    print("="*60)

if __name__ == "__main__":
    main()
