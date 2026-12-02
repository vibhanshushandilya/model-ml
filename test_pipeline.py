"""
Automated Test Suite for Rainfall Prediction System
Validates data generation, feature engineering, model inference, and web API.
"""

import os
import unittest
import numpy as np
import pandas as pd
from generate_dataset import generate_meteorological_dataset
from train import engineer_features
from predict import RainfallPredictor
from app import app


class TestRainfallPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictor = RainfallPredictor(model_path="artifacts/rainfall_model_bundle.joblib")
        cls.app_client = app.test_client()

    def test_01_dataset_generation(self):
        """Test dataset shape and column existence."""
        df = generate_meteorological_dataset(n_samples=100, random_state=123)
        self.assertEqual(len(df), 100)
        expected_cols = ["MinTemp", "MaxTemp", "Rainfall", "Humidity3pm", "Pressure3pm", "RainTomorrow"]
        for col in expected_cols:
            self.assertIn(col, df.columns)

    def test_02_feature_engineering(self):
        """Test derived feature calculations."""
        sample_df = pd.DataFrame([{
            "MinTemp": 10.0,
            "MaxTemp": 25.0,
            "Pressure9am": 1015.0,
            "Pressure3pm": 1010.0,
            "Humidity9am": 80.0,
            "Humidity3pm": 60.0,
            "Cloud9am": 4,
            "Cloud3pm": 6,
            "Temp9am": 15.0,
            "Temp3pm": 22.0
        }])
        df_feat = engineer_features(sample_df)
        self.assertEqual(df_feat["TempRange"].iloc[0], 15.0)
        self.assertEqual(df_feat["PressureChange"].iloc[0], -5.0)
        self.assertEqual(df_feat["HumidityAvg"].iloc[0], 70.0)
        self.assertEqual(df_feat["CloudAvg"].iloc[0], 5.0)

    def test_03_inference_scenarios(self):
        """Test physical directional correctness of predictions."""
        storm_scenario = {
            "MinTemp": 15.0, "MaxTemp": 20.0, "Rainfall": 8.0,
            "WindGustSpeed": 65.0, "WindDir": "S",
            "WindSpeed9am": 25.0, "WindSpeed3pm": 35.0,
            "Humidity9am": 92.0, "Humidity3pm": 88.0,
            "Pressure9am": 1012.0, "Pressure3pm": 1003.0, # -9 hPa drop
            "Cloud9am": 8, "Cloud3pm": 8,
            "Temp9am": 16.0, "Temp3pm": 18.0,
            "RainToday": "Yes", "Season": "Summer"
        }
        res_storm = self.predictor.predict(storm_scenario)
        self.assertGreater(res_storm["rain_probability_pct"], 75.0)
        self.assertEqual(res_storm["rain_tomorrow"], "Yes")

        dry_scenario = {
            "MinTemp": 12.0, "MaxTemp": 30.0, "Rainfall": 0.0,
            "WindGustSpeed": 20.0, "WindDir": "N",
            "WindSpeed9am": 10.0, "WindSpeed3pm": 12.0,
            "Humidity9am": 35.0, "Humidity3pm": 20.0,
            "Pressure9am": 1025.0, "Pressure3pm": 1023.0,
            "Cloud9am": 0, "Cloud3pm": 0,
            "Temp9am": 18.0, "Temp3pm": 28.0,
            "RainToday": "No", "Season": "Spring"
        }
        res_dry = self.predictor.predict(dry_scenario)
        self.assertLess(res_dry["rain_probability_pct"], 25.0)
        self.assertEqual(res_dry["rain_tomorrow"], "No")

    def test_04_api_prediction(self):
        """Test REST API /api/predict."""
        payload = {
            "MinTemp": 18.0, "MaxTemp": 26.0, "Rainfall": 2.0,
            "WindGustSpeed": 40.0, "WindDir": "W",
            "Humidity9am": 75.0, "Humidity3pm": 70.0,
            "Pressure9am": 1013.0, "Pressure3pm": 1009.0,
            "Cloud9am": 5, "Cloud3pm": 6,
            "RainToday": "Yes", "Season": "Summer"
        }
        response = self.app_client.post("/api/predict", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertTrue(data["success"])
        self.assertIn("rain_probability_pct", data["data"])
        self.assertIn("rain_tomorrow", data["data"])

    def test_05_web_dashboard(self):
        """Test web dashboard index route."""
        response = self.app_client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Rainfall AI Predictor", response.data)


if __name__ == "__main__":
    unittest.main()
