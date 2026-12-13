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

## Метрики успіху

Система націлена на:
- **RMSE < 10%** від середнього споживання
- **R² > 0.85**
- **MAE** для оцінки точності
Повністю метрики успіху покрити не вдалося
- **RMSE 17.2%** від середнього споживання
- **R² > 0.709**
- **MAE** 3.83 Kwh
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
