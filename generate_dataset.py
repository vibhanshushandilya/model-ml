"""
Rainfall Prediction Dataset Generator
Simulates realistic meteorological observations with physical meteorological correlations:
- Diurnal temperature cycles
- Atmospheric pressure drops preceding rain fronts
- Humidity and dew point thermodynamics
- Cloud cover in oktas (0-8)
- Seasonal weather patterns
"""

import numpy as np
import pandas as pd
from typing import Tuple


def generate_meteorological_dataset(n_samples: int = 5000, random_state: int = 42) -> pd.DataFrame:
    np.random.seed(random_state)

    # 1. Seasons & Base ambient conditions
    seasons = ["Winter", "Spring", "Summer", "Autumn"]
    season_probs = [0.25, 0.25, 0.25, 0.25]
    assigned_seasons = np.random.choice(seasons, size=n_samples, p=season_probs)

    # Season temperature offsets & rain tendencies
    season_temp_base = {"Winter": 12.0, "Spring": 22.0, "Summer": 30.0, "Autumn": 20.0}
    season_rain_bias = {"Winter": 0.35, "Spring": 0.20, "Summer": 0.30, "Autumn": 0.15}

    temp_bases = np.array([season_temp_base[s] for s in assigned_seasons])
    rain_biases = np.array([season_rain_bias[s] for s in assigned_seasons])

    # 2. Temperature (Min, Max, 9am, 3pm)
    temp_variation = np.random.normal(0, 4.0, size=n_samples)
    min_temp = np.round(temp_bases + temp_variation - np.random.uniform(4.0, 9.0, size=n_samples), 1)
    max_temp = np.round(min_temp + np.random.uniform(7.0, 16.0, size=n_samples), 1)

    temp_9am = np.round(min_temp + (max_temp - min_temp) * np.random.uniform(0.2, 0.45, size=n_samples), 1)
    temp_3pm = np.round(min_temp + (max_temp - min_temp) * np.random.uniform(0.75, 0.98, size=n_samples), 1)

    # 3. Barometric Pressure (hPa)
    # Average sea-level pressure is ~1013 hPa
    # Pressure drops before rainy low-pressure fronts
    # Latent atmospheric state (0 = high pressure ridge / clear, 1 = low pressure storm system)
    storm_system = np.random.binomial(1, rain_biases + 0.1)

    base_pressure = np.random.normal(1016.0, 4.5, size=n_samples) - (storm_system * np.random.uniform(8.0, 18.0, size=n_samples))
    pressure_9am = np.round(base_pressure + np.random.normal(0, 1.2, size=n_samples), 1)
    # Diurnal & frontal pressure changes
    pressure_drop = np.where(storm_system == 1, np.random.uniform(2.0, 6.5, size=n_samples), np.random.normal(0.5, 1.0, size=n_samples))
    pressure_3pm = np.round(pressure_9am - pressure_drop, 1)

    # 4. Relative Humidity (%)
    # In storm systems, humidity is significantly higher
    humidity_9am = np.clip(
        np.round(np.where(storm_system == 1, np.random.normal(82, 10, size=n_samples), np.random.normal(55, 15, size=n_samples))),
        15, 100
    )
    humidity_3pm = np.clip(
        np.round(np.where(storm_system == 1, np.random.normal(76, 12, size=n_samples), np.random.normal(42, 15, size=n_samples))),
        10, 100
    )

    # 5. Cloud Cover (in Oktas: 0 = clear sky, 8 = completely overcast)
    cloud_9am = np.clip(
        np.round(np.where(storm_system == 1, np.random.normal(6.5, 1.2, size=n_samples), np.random.normal(2.5, 2.0, size=n_samples))).astype(int),
        0, 8
    )
    cloud_3pm = np.clip(
        np.round(np.where(storm_system == 1, np.random.normal(7.0, 1.0, size=n_samples), np.random.normal(3.0, 2.2, size=n_samples))).astype(int),
        0, 8
    )

    # 6. Wind Speed (km/h) & Direction
    wind_speed_9am = np.clip(np.round(np.random.gamma(shape=3.0, scale=4.0, size=n_samples) + (storm_system * 6)), 2, 70)
    wind_speed_3pm = np.clip(np.round(wind_speed_9am * np.random.uniform(1.1, 1.6, size=n_samples) + (storm_system * 8)), 4, 90)
    wind_gust_speed = np.clip(np.round(np.maximum(wind_speed_3pm, wind_speed_9am) + np.random.uniform(10, 35, size=n_samples)), 15, 120)

    wind_directions = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    wind_dir = np.random.choice(wind_directions, size=n_samples)

    # 7. Today's Rainfall (mm)
    rain_today_prob = np.clip(0.1 + (storm_system * 0.5) + (humidity_9am / 250), 0.05, 0.90)
    rained_today = np.random.binomial(1, rain_today_prob)
    rainfall_today = np.where(
        rained_today == 1,
        np.round(np.random.exponential(scale=9.0, size=n_samples) + 0.4, 1),
        0.0
    )
    rain_today_cat = np.where(rainfall_today >= 1.0, "Yes", "No")

    # 8. Physical Probability of Tomorrow's Rain
    # Based on meteorological thermodynamics:
    # High humidity at 3pm + falling pressure + heavy cloud cover + strong gusts + rain today
    z = (
        -5.8
        + 0.042 * humidity_3pm
        + 0.015 * humidity_9am
        - 0.060 * (pressure_3pm - 1012.0)
        - 0.25 * (pressure_3pm - pressure_9am)   # Strong negative delta P = storm front
        + 0.32 * cloud_3pm
        + 0.12 * cloud_9am
        + 0.015 * wind_gust_speed
        + 0.60 * (rainfall_today >= 1.0).astype(float)
        - 0.035 * (max_temp - min_temp)          # High diurnal swing usually means dry/clear weather
    )
    prob_rain_tomorrow = 1.0 / (1.0 + np.exp(-z))
    # Add minor stochastic perturbation
    prob_rain_tomorrow = np.clip(prob_rain_tomorrow + np.random.normal(0, 0.04, size=n_samples), 0.01, 0.99)
    rain_tomorrow = (np.random.uniform(0, 1, size=n_samples) < prob_rain_tomorrow).astype(int)

    # 9. Rainfall amount tomorrow (mm)
    rain_amount_tomorrow = np.where(
        rain_tomorrow == 1,
        np.round(np.random.gamma(shape=1.8, scale=6.5, size=n_samples) * (1.0 + (humidity_3pm / 100)), 1),
        0.0
    )

    df = pd.DataFrame({
        "MinTemp": min_temp,
        "MaxTemp": max_temp,
        "Rainfall": rainfall_today,
        "WindGustSpeed": wind_gust_speed,
        "WindDir": wind_dir,
        "WindSpeed9am": wind_speed_9am,
        "WindSpeed3pm": wind_speed_3pm,
        "Humidity9am": humidity_9am,
        "Humidity3pm": humidity_3pm,
        "Pressure9am": pressure_9am,
        "Pressure3pm": pressure_3pm,
        "Cloud9am": cloud_9am,
        "Cloud3pm": cloud_3pm,
        "Temp9am": temp_9am,
        "Temp3pm": temp_3pm,
        "RainToday": rain_today_cat,
        "Season": assigned_seasons,
        "RainTomorrow": rain_tomorrow,
        "RainfallTomorrow": rain_amount_tomorrow
    })

    return df


if __name__ == "__main__":
    df = generate_meteorological_dataset(5000)
    output_path = "rainfall_dataset.csv"
    df.to_csv(output_path, index=False)
    print(f"Generated dataset successfully with {len(df)} rows and {df.shape[1]} columns.")
    print(f"RainTomorrow distribution:\n{df['RainTomorrow'].value_counts(normalize=True)}")
    print(f"Saved to: {output_path}")
