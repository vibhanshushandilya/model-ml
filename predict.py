"""
Rainfall Prediction Inference Module
Loads serialized ML pipeline bundle and provides real-time rainfall prediction:
- Probability of rain tomorrow (%)
- Binary decision (Rain / No Rain)
- Estimated rainfall amount (mm)
- Meteorological risk classification (None, Slight, Moderate, Heavy)
"""

import os
import sys
import joblib
import pandas as pd
from typing import Dict, Any, Union
from train import engineer_features


class RainfallPredictor:
    def __init__(self, model_path: str = "artifacts/rainfall_model_bundle.joblib"):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model bundle not found at {model_path}. Run 'python train.py' first.")
        
        self.bundle = joblib.load(model_path)
        self.cls_pipeline = self.bundle["classification_pipeline"]
        self.reg_pipeline = self.bundle["regression_pipeline"]
        self.feature_cols = self.bundle["feature_cols"]
        self.best_model_name = self.bundle["best_model_name"]
        
    def predict(self, weather_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Accepts raw weather observations dictionary and produces rainfall prediction.
        
        Expected keys:
            MinTemp, MaxTemp, Rainfall, WindGustSpeed, WindDir,
            WindSpeed9am, WindSpeed3pm, Humidity9am, Humidity3pm,
            Pressure9am, Pressure3pm, Cloud9am, Cloud3pm,
            Temp9am, Temp3pm, RainToday, Season
        """
        df_raw = pd.DataFrame([weather_data])
        df_feat = engineer_features(df_raw)
        
        X = df_feat[self.feature_cols]
        
        # Classification prediction
        rain_prob = float(self.cls_pipeline.predict_proba(X)[0, 1])
        rain_pred = bool(rain_prob >= 0.5)
        
        # Regression prediction (expected rainfall volume)
        if rain_prob >= 0.35:
            # Predict intensity using regressor
            predicted_amount = float(max(0.0, self.reg_pipeline.predict(X)[0]))
        else:
            predicted_amount = 0.0
            
        # Determine rain intensity category
        if rain_prob < 0.30:
            category = "Dry / Sunny (Low chance)"
            advisory = "No rain expected. Outdoor activities safe."
        elif rain_prob < 0.60:
            category = "Light Showers Possible"
            advisory = "Scattered rain possible. Consider carrying an umbrella."
        elif rain_prob < 0.80:
            category = "Moderate Rainfall Likely"
            advisory = "High likelihood of steady rain. Wet roads and delays expected."
        else:
            category = "Heavy Rainfall Alert"
            advisory = "Severe wet weather / thunderstorms likely. Take appropriate weather precautions."

        return {
            "model_used": self.best_model_name,
            "rain_tomorrow": "Yes" if rain_pred else "No",
            "rain_probability_pct": round(rain_prob * 100, 1),
            "expected_amount_mm": round(predicted_amount, 1),
            "category": category,
            "advisory": advisory,
            "key_factors": {
                "humidity_3pm": weather_data.get("Humidity3pm"),
                "pressure_change": round(float(weather_data.get("Pressure3pm", 0)) - float(weather_data.get("Pressure9am", 0)), 1),
                "cloud_cover_3pm": weather_data.get("Cloud3pm")
            }
        }


def sample_scenarios() -> list:
    return [
        {
            "name": "Approaching Low Pressure Front (High Rain Probability)",
            "data": {
                "MinTemp": 16.5,
                "MaxTemp": 22.0,
                "Rainfall": 4.5,
                "WindGustSpeed": 55.0,
                "WindDir": "SE",
                "WindSpeed9am": 22.0,
                "WindSpeed3pm": 30.0,
                "Humidity9am": 88.0,
                "Humidity3pm": 84.0,
                "Pressure9am": 1012.0,
                "Pressure3pm": 1005.5,  # Significant 6.5 hPa drop!
                "Cloud9am": 7,
                "Cloud3pm": 8,          # Fully overcast
                "Temp9am": 18.0,
                "Temp3pm": 20.5,
                "RainToday": "Yes",
                "Season": "Summer"
            }
        },
        {
            "name": "Clear High Pressure Ridge (Sunny / Dry Weather)",
            "data": {
                "MinTemp": 14.0,
                "MaxTemp": 29.5,
                "Rainfall": 0.0,
                "WindGustSpeed": 26.0,
                "WindDir": "NE",
                "WindSpeed9am": 9.0,
                "WindSpeed3pm": 13.0,
                "Humidity9am": 45.0,
                "Humidity3pm": 28.0,
                "Pressure9am": 1022.0,
                "Pressure3pm": 1020.8,  # Stable high pressure
                "Cloud9am": 1,
                "Cloud3pm": 0,          # Clear skies
                "Temp9am": 20.0,
                "Temp3pm": 28.5,
                "RainToday": "No",
                "Season": "Spring"
            }
        }
    ]


if __name__ == "__main__":
    predictor = RainfallPredictor()
    scenarios = sample_scenarios()
    
    print("\n" + "=" * 65)
    print("DEMO PREDICTIONS ON METEOROLOGICAL SCENARIOS")
    print("=" * 65)
    
    for sc in scenarios:
        print(f"\nScenario: {sc['name']}")
        res = predictor.predict(sc["data"])
        print(f"  • Will it rain tomorrow? : {res['rain_tomorrow']} ({res['rain_probability_pct']}%)")
        print(f"  • Expected Rainfall      : {res['expected_amount_mm']} mm")
        print(f"  • Advisory Category      : {res['category']}")
        print(f"  • Recommendations        : {res['advisory']}")
        print(f"  • Pressure Trend         : {res['key_factors']['pressure_change']} hPa")
    print("\n" + "=" * 65)
