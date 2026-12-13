# Smart Building Energy Prediction System

**IoT + Machine Learning система для прогнозування споживання електроенергії будівлі на 24 години вперед та детекції аномалій.**

## Структура проєкту

```
smart-building-energy/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── README.md
├── src/
│   ├── data_generator.py      # Симулятор IoT-датчиків
│   ├── train_model.py         # Навчання LSTM
│   ├── realtime_engine.py     # Real-time inference + anomaly detection
│   ├── main.py                # Головний скрипт (генерація + навчання + демо)
│   └── api.py                 # FastAPI сервер
├── data/                      # Згенеровані дані (створюється автоматично)
└── models/                    # Збережені моделі
```

## Що встановлювати (локально, якщо без Docker)

- Python 3.10+
- Docker Desktop (рекомендовано)

Якщо хочете запускати без Docker:
```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Запуск через Docker (рекомендовано)

### Крок 1. Встановлення Docker

1. Завантажте та встановіть **Docker Desktop**:
   - Windows/Mac: https://www.docker.com/products/docker-desktop
   - Linux: https://docs.docker.com/engine/install/

2. Переконайтеся, що Docker запущений:
   ```bash
   docker --version
   docker compose version
   ```

### Крок 2. Розпакування архіву

```bash
unzip smart-building-energy.zip
cd smart-building-energy
```

### Крок 3. Запуск системи

```bash
docker compose up --build
```

Перший запуск займе кілька хвилин (встановлення TensorFlow).

**Що відбувається автоматично:**
1. Генерація історичних даних IoT-датчиків (365 днів, погодинно)
2. Навчання LSTM моделі (multi-step 24h forecast)
3. Виведення метрик (RMSE, MAE, R²)
4. Демонстрація real-time prediction + anomaly detection

### Крок 4. Використання API (опціонально)

Після навчання моделі можна запустити API окремо:

```bash
# В іншому терміналі або змінити CMD
docker compose run --rm energy-ml uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Документація API: http://localhost:8000/docs

**Приклад запиту:**
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "energy_kwh": 35.5,
    "temp_indoor": 22.1,
    "temp_outdoor": 8.5,
    "light_level": 450,
    "occupancy": 85,
    "weather": "cloudy"
  }'
```

## Запуск без Docker (для розробки)

```bash
# Генерація даних
python src/data_generator.py

# Навчання моделі
python src/train_model.py

# Real-time демо
python src/realtime_engine.py

# Або все разом
python src/main.py

# API
uvicorn src.api:app --reload --port 8000
```

## Метрики успіху

Система націлена на:
- **RMSE < 10%** від середнього споживання
- **R² > 0.85**
- **MAE** для оцінки точності

Результати виводяться після навчання в консоль та зберігаються в `models/metrics.json`.

## Датчики, що симулюються

| Датчик              | Одиниця     | Опис                          |
|---------------------|-------------|-------------------------------|
| energy_kwh          | kWh/hour    | Споживання електроенергії     |
| temp_indoor         | °C          | Температура всередині         |
| temp_outdoor        | °C          | Температура зовні             |
| light_level         | lux         | Рівень освітленості           |
| occupancy           | люди        | Кількість людей               |
| weather             | -           | sunny / cloudy / rainy        |
| hour, day_of_week   | -           | Темпоральні ознаки            |

## Компетенції, що розвиваються

- Data preprocessing та feature engineering для IoT
- Time series forecasting (LSTM)
- Real-time inference
- Anomaly detection
- Docker-контейнеризація ML-систем
