import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

def generate_historical_data(days=365, output_path='data/historical_energy.csv'):
    """Генерація синтетичних історичних даних IoT-датчиків будівлі."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    start = datetime(2024, 1, 1)
    timestamps = [start + timedelta(hours=i) for i in range(days * 24)]
    n = len(timestamps)
    
    hour = np.array([t.hour for t in timestamps])
    day_of_week = np.array([t.weekday() for t in timestamps])  # 0=Monday
    day_of_year = np.array([t.timetuple().tm_yday for t in timestamps])
    
    # Occupancy: робочі дні 8-18, вихідні нижче
    base_occ = np.where((hour >= 8) & (hour <= 18) & (day_of_week < 5), 
                        np.random.normal(80, 25, n), 
                        np.random.normal(15, 8, n))
    occupancy = np.clip(base_occ, 0, 250)
    
    # Outdoor temperature (сезонність)
    seasonal = 10 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
    temp_outdoor = 12 + seasonal + 5 * np.sin(2 * np.pi * hour / 24) + np.random.normal(0, 1.5, n)
    
    # Indoor temperature (залежить від outdoor + HVAC)
    temp_indoor = 0.4 * temp_outdoor + 21 + np.random.normal(0, 0.8, n)
    temp_indoor = np.clip(temp_indoor, 18, 26)
    
    # Light level (lux)
    daylight = np.maximum(0, 800 * np.sin(np.pi * (hour - 6) / 12))
    light_level = daylight * np.where((hour > 6) & (hour < 19), 1, 0.1) + np.random.normal(0, 30, n)
    light_level = np.clip(light_level, 0, 1200)
    
    # Weather
    weather_options = ['sunny', 'cloudy', 'rainy']
    weather = np.random.choice(weather_options, n, p=[0.45, 0.40, 0.15])
    
    # Energy consumption (kWh/hour)
    # База + occupancy + HVAC (різниця температур) + освітлення + погода
    hvac_effect = np.abs(temp_indoor - 22) * 2.2
    light_effect = light_level * 0.004
    weather_effect = np.where(weather == 'rainy', 4.0, 
                              np.where(weather == 'cloudy', 1.5, 0))
    occupancy_effect = occupancy * 0.25
    
    energy = (12 + occupancy_effect + hvac_effect + light_effect + weather_effect 
              + np.random.normal(0, 0.4, n))  # ще менше шуму
    energy = np.clip(energy, 5, 120)
    
    df = pd.DataFrame({
        'timestamp': timestamps,
        'energy_kwh': np.round(energy, 2),
        'temp_indoor': np.round(temp_indoor, 2),
        'temp_outdoor': np.round(temp_outdoor, 2),
        'light_level': np.round(light_level, 1),
        'occupancy': np.round(occupancy, 0),
        'weather': weather,
        'hour': hour,
        'day_of_week': day_of_week
    })
    
    df.to_csv(output_path, index=False)
    print(f"[OK] Згенеровано {len(df)} записів → {output_path}")
    print(f"Середнє споживання: {df['energy_kwh'].mean():.2f} kWh/hour")
    return df

if __name__ == "__main__":
    generate_historical_data()
