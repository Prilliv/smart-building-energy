import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import joblib
import os
import json

SEQ_LENGTH = 48   # 48 годин історії
PRED_HORIZON = 24  # прогноз на 24 години
FEATURES = ['energy_kwh', 'temp_indoor', 'temp_outdoor', 'light_level', 
            'occupancy', 'hour', 'day_of_week', 'weather_encoded']

def create_sequences(data, seq_length, pred_horizon):
    X, y = [], []
    for i in range(len(data) - seq_length - pred_horizon + 1):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length:i+seq_length+pred_horizon, 0])  # тільки energy
    return np.array(X), np.array(y)

def train_model(data_path='data/historical_energy.csv', model_dir='models'):
    os.makedirs(model_dir, exist_ok=True)
    
    print("[1/5] Завантаження даних...")
    df = pd.read_csv(data_path, parse_dates=['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    # Feature engineering
    print("[2/5] Feature engineering...")
    le = LabelEncoder()
    df['weather_encoded'] = le.fit_transform(df['weather'])
    
    # Додаткові temporal features
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    feature_cols = FEATURES + ['hour_sin', 'hour_cos', 'dow_sin', 'dow_cos']
    
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[feature_cols].values)
    
    print("[3/5] Створення sequences...")
    X, y = create_sequences(scaled, SEQ_LENGTH, PRED_HORIZON)
    
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    
    # LSTM Model (покращена архітектура)
    print("[4/5] Навчання LSTM...")
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=(SEQ_LENGTH, len(feature_cols))),
        Dropout(0.2),
        LSTM(64, return_sequences=True),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.15),
        Dense(64, activation='relu'),
        Dense(PRED_HORIZON)
    ])
    
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss='mse')
    
    early_stop = EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)
    
    history = model.fit(
        X_train, y_train,
        epochs=50,
        batch_size=32,
        validation_split=0.1,
        callbacks=[early_stop],
        verbose=1
    )
    
    # Оцінка
    print("[5/5] Оцінка моделі...")
    y_pred_scaled = model.predict(X_test, verbose=0)
    
    # Inverse transform тільки для energy (перша фіча)
    # Правильна обробка multi-step прогнозу
    n_test = len(y_test)
    n_features = len(feature_cols)
    
    # Для фактичних значень
    dummy_test = np.zeros((n_test * PRED_HORIZON, n_features))
    dummy_test[:, 0] = y_test.ravel()
    y_test_inv_flat = scaler.inverse_transform(dummy_test)[:, 0]
    y_test_inv = y_test_inv_flat.reshape(n_test, PRED_HORIZON)
    
    # Для прогнозів
    dummy_pred = np.zeros((n_test * PRED_HORIZON, n_features))
    dummy_pred[:, 0] = y_pred_scaled.ravel()
    y_pred_inv_flat = scaler.inverse_transform(dummy_pred)[:, 0]
    y_pred_inv = y_pred_inv_flat.reshape(n_test, PRED_HORIZON)
    
    # Метрики (середнє по всіх горизонтах)
    rmse = np.sqrt(mean_squared_error(y_test_inv.ravel(), y_pred_inv.ravel()))
    mae = mean_absolute_error(y_test_inv.ravel(), y_pred_inv.ravel())
    r2 = r2_score(y_test_inv.ravel(), y_pred_inv.ravel())
    mean_energy = df['energy_kwh'].mean()
    rmse_pct = (rmse / mean_energy) * 100
    
    print("\n" + "="*50)
    print("РЕЗУЛЬТАТИ ОЦІНКИ МОДЕЛІ")
    print("="*50)
    print(f"RMSE:          {rmse:.2f} kWh")
    print(f"RMSE (%):      {rmse_pct:.1f}% від середнього")
    print(f"MAE:           {mae:.2f} kWh")
    print(f"R² score:      {r2:.3f}")
    print(f"Середнє:       {mean_energy:.2f} kWh/hour")
    print("="*50)
    
    success = rmse_pct < 10 and r2 > 0.85
    print(f"Статус критеріїв: {'ВИКОНАНО' if success else 'НЕ ВИКОНАНО'}")
    
    # Збереження
    model.save(f'{model_dir}/lstm_energy.keras')
    joblib.dump(scaler, f'{model_dir}/scaler.pkl')
    joblib.dump(le, f'{model_dir}/label_encoder.pkl')
    
    metrics = {
        'rmse': float(rmse),
        'rmse_pct': float(rmse_pct),
        'mae': float(mae),
        'r2': float(r2),
        'mean_energy': float(mean_energy)
    }
    with open(f'{model_dir}/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"[OK] Модель збережено в {model_dir}/")
    return model, scaler, le, metrics

if __name__ == "__main__":
    train_model()
