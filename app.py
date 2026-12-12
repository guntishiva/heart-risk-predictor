"""Heart Disease Risk Predictor - Flask web app.

Run:  python train.py   (once)
      python app.py     (then open http://127.0.0.1:5000)
"""
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)
bundle = joblib.load("model.joblib")
model, FEATURES = bundle["model"], bundle["features"]

# (name, label, min, max) for validating numeric input
RANGES = {
    "age": (1, 120), "trestbps": (60, 250), "chol": (80, 700),
    "thalach": (50, 250), "oldpeak": (0, 10),
}
CHOICES = {
    "sex": {0, 1}, "cp": {0, 1, 2, 3}, "fbs": {0, 1}, "restecg": {0, 1, 2},
    "exang": {0, 1}, "slope": {0, 1, 2}, "ca": {0, 1, 2, 3, 4}, "thal": {0, 1, 2, 3},
}


def parse(form):
    """Convert form data into a validated dict; raise ValueError on bad input."""
    values = {}
    for f in FEATURES:
        raw = form.get(f, "").strip()
        if raw == "":
            raise ValueError(f"Please fill in '{f}'.")
        v = float(raw)
        if f in RANGES and not (RANGES[f][0] <= v <= RANGES[f][1]):
            raise ValueError(f"'{f}' must be between {RANGES[f][0]} and {RANGES[f][1]}.")
        if f in CHOICES and int(v) not in CHOICES[f]:
            raise ValueError(f"'{f}' has an invalid choice.")
        values[f] = v
    return values


def risk_band(p):
    if p < 0.33:
        return "Lower"
    if p < 0.66:
        return "Moderate"
    return "Higher"


@app.get("/")
def index():
    return render_template("index.html", accuracy=round(bundle["test_accuracy"] * 100, 1),
                           model_name=bundle["name"])


@app.post("/predict")
def predict():
    try:
        values = parse(request.form)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    prob = float(model.predict_proba(pd.DataFrame([values])[FEATURES])[0][1])
    return jsonify(probability=round(prob * 100, 1), band=risk_band(prob))


if __name__ == "__main__":
    app.run(debug=True)
