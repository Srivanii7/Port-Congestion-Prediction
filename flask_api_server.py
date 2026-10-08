from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import os

# =========================
# APP INITIALIZATION (MUST BE FIRST)
# =========================
app = Flask(__name__)
CORS(app)


# =========================
# HOME ROUTE
# =========================
@app.route("/")
def home():
    return jsonify({
        "status": "success",
        "message": "Port Traffic Forecasting API Running"
    })


# =========================
# PREDICTION ROUTE
# =========================
@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json()

        scenario = data.get("scenario", "normal")
        horizon = int(data.get("horizon", 5))

        csv_file = f"predictions_next_{horizon}_days.csv"

        if not os.path.exists(csv_file):
            return jsonify({
                "status": "error",
                "message": f"{csv_file} not found"
            }), 404

        df = pd.read_csv(csv_file)

        predictions = df["predicted_ships"].tolist()
        timestamps = df["timestamp"].tolist()

        # =========================
        # APPLY SCENARIO
        # =========================
        if scenario == "peak":
            predictions = [round(x * 1.25, 2) for x in predictions]

        elif scenario == "weekend":
            predictions = [round(x * 0.75, 2) for x in predictions]

        elif scenario == "monsoon":
            adjusted = []
            for i, x in enumerate(predictions):
                if i % 12 < 6:
                    adjusted.append(round(x * 1.15, 2))
                else:
                    adjusted.append(round(x * 0.90, 2))
            predictions = adjusted

        # =========================
        # METRICS
        # =========================
        current_congestion = round(predictions[0], 2)

        if current_congestion >= 28:
            risk_level = "🔴 Critical"
        elif current_congestion >= 20:
            risk_level = "🟠 High"
        elif current_congestion >= 10:
            risk_level = "🟡 Medium"
        else:
            risk_level = "🟢 Low"

        if scenario == "peak":
            alert_threshold = 25
        elif scenario == "weekend":
            alert_threshold = 15
        else:
            alert_threshold = 20

        alerts = len([x for x in predictions if x >= alert_threshold])

        trend = (
            "Increasing" if predictions[-1] > predictions[0]
            else "Decreasing" if predictions[-1] < predictions[0]
            else "Stable"
        )

        avg_prediction = round(sum(predictions) / len(predictions), 2)
        max_prediction = round(max(predictions), 2)
        min_prediction = round(min(predictions), 2)

        mean = avg_prediction
        std_prediction = round(
            (sum((x - mean) ** 2 for x in predictions) / len(predictions)) ** 0.5,
            2
        )

        # =========================
        # DAILY BREAKDOWN (FIXED)
        # =========================
        daily_breakdown = []

        hours_per_day = 24
        total_days = len(predictions) // hours_per_day

        for d in range(total_days):
            chunk = predictions[d * hours_per_day:(d + 1) * hours_per_day]

            if len(chunk) == 0:
                continue

            daily_breakdown.append({
                "day": f"Day {d + 1}",
                "avg": round(sum(chunk) / len(chunk), 2),
                "min": round(min(chunk), 2),
                "max": round(max(chunk), 2)
            })

        # =========================
        # RESPONSE
        # =========================
        return jsonify({
            "status": "success",

            "scenario": scenario,
            "horizon": horizon,

            "current_congestion": current_congestion,
            "risk_level": risk_level,
            "alerts": alerts,
            "trend": trend,

            "average_prediction": avg_prediction,
            "max_prediction": max_prediction,
            "min_prediction": min_prediction,
            "std_prediction": std_prediction,

            "chart_labels": timestamps,
            "chart_values": predictions,

            # 🔥 IMPORTANT FIX
            "daily_breakdown": daily_breakdown
        })

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500


# =========================
# RUN SERVER
# =========================
if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )