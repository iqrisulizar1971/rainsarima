"""
RainSARIMA - Dashboard Prediksi Curah Hujan berbasis SARIMA
Backend Flask. Menjalankan ulang pipeline dari SARIMA_MODEL.ipynb:
load data -> ADF test -> split train/test -> fit SARIMA(1,0,1)(1,0,1)12
-> evaluasi (MAE, RMSE, MAPE, R2) -> fit final model -> forecast 12 bulan.

Jalankan:
    pip install -r requirements.txt
    python app.py
Lalu buka http://127.0.0.1:5000
"""

import os
import json
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from flask import Flask, render_template, jsonify

from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error, mean_absolute_error

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "CHPasuruanBLN.xlsx")

# Order model diambil dari SARIMA_MODEL.ipynb (hasil identifikasi ACF/PACF)
ORDER = (1, 0, 1)
SEASONAL_ORDER = (1, 0, 1, 12)

app = Flask(__name__)
app.jinja_env.globals.update(zip=zip)

# Cache hasil analisis di memori supaya model tidak di-fit ulang setiap request
_CACHE = {}


def run_sarima_pipeline():
    """Menjalankan seluruh pipeline SARIMA_MODEL.ipynb dan mengembalikan
    semua hasil (data aktual, hasil uji ADF, evaluasi model, forecast)."""

    # ---------- 1. LOAD DATA ----------
    data = pd.read_excel(DATA_PATH, usecols=["Bulan", "Curah Hujan"])
    data["Bulan"] = pd.to_datetime(data["Bulan"], format="%Y-%m")
    data = data.set_index("Bulan").asfreq("MS")

    # ---------- 2. UJI STASIONERITAS (ADF TEST) ----------
    adf_result = adfuller(data["Curah Hujan"].dropna())
    adf = {
        "statistic": round(float(adf_result[0]), 4),
        "pvalue": round(float(adf_result[1]), 4),
        "crit_1pct": round(float(adf_result[4]["1%"]), 4),
        "crit_5pct": round(float(adf_result[4]["5%"]), 4),
        "crit_10pct": round(float(adf_result[4]["10%"]), 4),
        "stationary": bool(adf_result[1] < 0.05),
    }

    # ---------- 3. SPLIT DATA (80% train / 20% test) ----------
    train_size = int(len(data) * 0.8)
    train, test = data.iloc[:train_size], data.iloc[train_size:]

    # ---------- 4. FIT MODEL PADA DATA TRAINING ----------
    model = SARIMAX(train, order=ORDER, seasonal_order=SEASONAL_ORDER,
                     enforce_stationarity=False, enforce_invertibility=False)
    model_fit = model.fit(disp=False)
    forecast_test = model_fit.forecast(steps=len(test))

    # ---------- 5. EVALUASI MODEL ----------
    y_true = test["Curah Hujan"].values
    y_pred = forecast_test.values

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))

    # sMAPE (symmetric MAPE) dipakai karena banyak bulan kemarau dengan
    # curah hujan mendekati 0 mm, yang membuat MAPE biasa tidak stabil.
    denom = np.abs(y_true) + np.abs(y_pred)
    denom = np.where(denom == 0, 1, denom)
    mape = float(np.mean(2 * np.abs(y_true - y_pred) / denom) * 100)

    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot != 0 else 0.0

    metrics = {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "mape": round(mape, 2),
        "r2": round(r2, 4),
    }

    # ---------- 6. FIT MODEL FINAL (SELURUH DATA) + FORECAST 12 BULAN ----------
    final_model = SARIMAX(data, order=ORDER, seasonal_order=SEASONAL_ORDER,
                           enforce_stationarity=False, enforce_invertibility=False)
    final_fit = final_model.fit(disp=False)

    future_steps = 12
    future_forecast = final_fit.forecast(steps=future_steps)
    future_dates = pd.date_range(start=data.index[-1], periods=future_steps + 1, freq="MS")[1:]

    model_info = {
        "order_text": f"SARIMA({ORDER[0]},{ORDER[1]},{ORDER[2]})({SEASONAL_ORDER[0]},{SEASONAL_ORDER[1]},{SEASONAL_ORDER[2]})[{SEASONAL_ORDER[3]}]",
        "aic": round(float(final_fit.aic), 2),
        "bic": round(float(final_fit.bic), 2),
        "llf": round(float(final_fit.llf), 2),
        "n_obs": int(len(data)),
        "period_start": data.index.min().strftime("%b %Y"),
        "period_end": data.index.max().strftime("%b %Y"),
        "n_years": data.index.max().year - data.index.min().year,
        "train_start": train.index.min().strftime("%b %Y"),
        "train_end": train.index.max().strftime("%b %Y"),
        "test_start": test.index.min().strftime("%b %Y"),
        "test_end": test.index.max().strftime("%b %Y"),
    }

    result = {
        "generated_at": datetime.now().strftime("%d %b %Y %H:%M:%S"),
        "labels_actual": [d.strftime("%Y-%m") for d in data.index],
        "values_actual": [round(float(v), 2) for v in data["Curah Hujan"].values],
        "labels_test": [d.strftime("%Y-%m") for d in test.index],
        "values_test_actual": [round(float(v), 2) for v in y_true],
        "values_test_pred": [round(float(v), 2) for v in y_pred],
        "labels_future": [d.strftime("%Y-%m") for d in future_dates],
        "values_future": [round(float(v), 2) for v in future_forecast.values],
        "adf": adf,
        "metrics": metrics,
        "model_info": model_info,
    }
    return result


def get_results(force=False):
    if force or "result" not in _CACHE:
        _CACHE["result"] = run_sarima_pipeline()
    return _CACHE["result"]


@app.route("/")
def dashboard():
    result = get_results()
    return render_template("dashboard.html", r=result, active="dashboard")


@app.route("/forecast")
def forecast_page():
    result = get_results()
    return render_template("forecast.html", r=result, active="forecast")


@app.route("/evaluasi")
def evaluasi_page():
    result = get_results()
    return render_template("evaluasi.html", r=result, active="evaluasi")


@app.route("/stasioneritas")
def stasioneritas_page():
    result = get_results()
    return render_template("stasioneritas.html", r=result, active="stasioneritas")


@app.route("/analisis")
def analisis_page():
    result = get_results()
    return render_template("analisis.html", r=result, active="analisis")


@app.route("/api/data")
def api_data():
    """Endpoint JSON, berguna kalau ingin dipakai front-end lain."""
    return jsonify(get_results())


@app.route("/api/refresh")
def api_refresh():
    """Menjalankan ulang pipeline (fit ulang model) dan mengembalikan hasil terbaru."""
    return jsonify(get_results(force=True))


if __name__ == "__main__":
    # Fit model sekali di awal supaya request pertama tidak lambat
    print("Menjalankan pipeline SARIMA pertama kali, mohon tunggu...")
    get_results()
    print("Selesai. Dashboard siap diakses.")
    port = int(os.environ.get("PORT", 5000))
    debug_mode = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug_mode)
