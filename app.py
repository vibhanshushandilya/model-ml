"""
Rainfall Prediction Web Application
Serves interactive prediction dashboard and REST API.
"""

import os
import json
from flask import Flask, render_template, request, jsonify, send_from_directory
from predict import RainfallPredictor

app = Flask(__name__, template_folder="templates", static_folder="artifacts")

# Initialize predictor
predictor = None

def get_predictor():
    global predictor
    if predictor is None:
        predictor = RainfallPredictor(model_path="artifacts/rainfall_model_bundle.joblib")
    return predictor


@app.route("/")
def index():
    # Load metrics summary if exists
    metrics = {}
    metrics_path = "artifacts/metrics_summary.json"
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            metrics = json.load(f)
    return render_template("index.html", metrics=metrics)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        data = request.get_json(force=True)
        # Parse and type-cast features
        payload = {
            "MinTemp": float(data.get("MinTemp", 15.0)),
            "MaxTemp": float(data.get("MaxTemp", 25.0)),
            "Rainfall": float(data.get("Rainfall", 0.0)),
            "WindGustSpeed": float(data.get("WindGustSpeed", 35.0)),
            "WindDir": str(data.get("WindDir", "W")),
            "WindSpeed9am": float(data.get("WindSpeed9am", 15.0)),
            "WindSpeed3pm": float(data.get("WindSpeed3pm", 20.0)),
            "Humidity9am": float(data.get("Humidity9am", 65.0)),
            "Humidity3pm": float(data.get("Humidity3pm", 50.0)),
            "Pressure9am": float(data.get("Pressure9am", 1015.0)),
            "Pressure3pm": float(data.get("Pressure3pm", 1012.0)),
            "Cloud9am": int(data.get("Cloud9am", 3)),
            "Cloud3pm": int(data.get("Cloud3pm", 4)),
            "Temp9am": float(data.get("Temp9am", 18.0)),
            "Temp3pm": float(data.get("Temp3pm", 23.5)),
            "RainToday": str(data.get("RainToday", "No")),
            "Season": str(data.get("Season", "Summer"))
        }
        pred_engine = get_predictor()
        result = pred_engine.predict(payload)
        return jsonify({"success": True, "data": result})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


@app.route("/artifacts/<path:filename>")
def serve_artifact(filename):
    return send_from_directory("artifacts", filename)


if __name__ == "__main__":
    print("Starting Rainfall Prediction Web Dashboard on http://127.0.0.1:5000 ...")
    app.run(host="127.0.0.1", port=5000, debug=False)
