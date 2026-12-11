"""Flask web app for the heart disease model."""
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request

from features import CATEGORICAL, FEATURES, NUMERIC, OPTIONAL

MODEL_PATH = Path(__file__).parent / "model.joblib"


def parse_form(form):
    """Return (values, errors) for a submitted form."""
    values, errors = {}, []
    for name, (label, low, high, _) in NUMERIC.items():
        try:
            number = float(form.get(name, ""))
        except ValueError:
            errors.append(f"{label}: enter a number.")
            continue
        if not low <= number <= high:
            errors.append(f"{label}: must be between {low} and {high}.")
        values[name] = number

    for name, (label, choices) in CATEGORICAL.items():
        raw = form.get(name, "")
        if raw == "" and name in OPTIONAL:
            values[name] = float("nan")
        elif raw in {str(key) for key in choices}:
            values[name] = float(raw)
        else:
            errors.append(f"{label}: choose an option.")
    return values, errors


def create_app(model=None):
    app = Flask(__name__)
    if model is None:
        if not MODEL_PATH.exists():
            raise SystemExit("model.joblib not found. Run: python train.py")
        model = joblib.load(MODEL_PATH)

    @app.route("/", methods=["GET", "POST"])
    def index():
        errors, result = [], None
        if request.method == "POST":
            values, errors = parse_form(request.form)
            if not errors:
                row = pd.DataFrame([values], columns=FEATURES)
                probability = float(model.predict_proba(row)[0, 1])
                result = {"percent": round(probability * 100),
                          "high": probability >= 0.5}
        return render_template("index.html", numeric=NUMERIC,
                               categorical=CATEGORICAL, optional=OPTIONAL,
                               form=request.form, errors=errors, result=result)

    return app


if __name__ == "__main__":
    create_app().run()
