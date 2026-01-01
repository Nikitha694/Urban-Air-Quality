from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import numpy as np
import pickle
from datetime import timedelta

# ==================================================
# FASTAPI APP
# ==================================================
app = FastAPI(title="City Air Watch Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================================================
# LOAD TRAINED MODEL
# ==================================================
model = pickle.load(open("aqi_model.pkl", "rb"))

# ==================================================
# LOAD & PREPROCESS DATASET
# ==================================================
df = pd.read_csv("AirQuality.csv", sep=";", decimal=",")

# Remove empty columns if present
df = df.drop(columns=[c for c in df.columns if "Unnamed" in c], errors="ignore")

# Replace sensor error values
df.replace(-200, np.nan, inplace=True)

# Create datetime column (FIX FOR YOUR ERROR)
df["datetime"] = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    format="%d/%m/%Y %H.%M.%S"
)

# Rename columns
df.rename(columns={
    "C6H6(GT)": "pm25",
    "NO2(GT)": "no2",
    "T": "temperature",
    "RH": "humidity"
}, inplace=True)

# Convert numeric columns
for col in ["pm25", "no2", "temperature", "humidity"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Create AQI (simple mapping)
def calculate_aqi(pm25):
    if pm25 <= 12: return 50
    elif pm25 <= 35: return 100
    elif pm25 <= 55: return 150
    elif pm25 <= 150: return 200
    else: return 300

df["AQI"] = df["pm25"].apply(calculate_aqi)

# Time features
df["hour"] = df["datetime"].dt.hour
df["day"] = df["datetime"].dt.day
df["month"] = df["datetime"].dt.month
df["pm25_lag1"] = df["pm25"].shift(1)

# Fill missing values
df.fillna(method="ffill", inplace=True)
df.fillna(method="bfill", inplace=True)

# ==================================================
# SIMULATED CITIES (DATA SEGMENTATION)
# ==================================================
df = df.sort_values("datetime").reset_index(drop=True)
n = len(df)

cities = {
    "delhi": df.iloc[: n//3],
    "mumbai": df.iloc[n//3 : 2*n//3],
    "bangalore": df.iloc[2*n//3 :]
}

# ==================================================
# HELPER FUNCTION
# ==================================================
def aqi_category(aqi):
    if aqi <= 50: return "Good"
    elif aqi <= 100: return "Moderate"
    elif aqi <= 200: return "Poor"
    else: return "Very Poor"

# ==================================================
# API ENDPOINTS
# ==================================================

@app.get("/")
def home():
    return {"status": "Backend running successfully"}

# -------------------------------
# GET CITIES
# -------------------------------
@app.get("/cities")
def get_cities():
    return [{"id": k, "name": k.title()} for k in cities.keys()]

# -------------------------------
# CITY AIR QUALITY
# -------------------------------
@app.get("/city/{city}")
def city_air_quality(city: str):
    city = city.lower()
    if city not in cities:
        return None

    city_df = cities[city]
    latest = city_df.iloc[-1]

    return {
        "city": city.title(),
        "aqi": {
            "current": int(latest["AQI"]),
            "category": aqi_category(latest["AQI"])
        },
        "weather": {
            "temperature": round(latest["temperature"], 1),
            "humidity": round(latest["humidity"], 1)
        },
        "historical": {
            "aqi": [
                {
                    "timestamp": row["datetime"].isoformat(),
                    "value": int(row["AQI"]),
                    "isForecast": False
                }
                for _, row in city_df.tail(48).iterrows()
            ]
        }
    }

# -------------------------------
# AQI FORECAST
# -------------------------------
@app.get("/forecast")
def forecast(city: str, hours: int = 12):
    city = city.lower()
    if city not in cities:
        return []

    city_df = cities[city]
    last = city_df.iloc[-1]

    forecasts = []
    current_time = last["datetime"]
    pm25_lag = last["pm25"]

    for _ in range(hours):
        current_time += timedelta(hours=1)

        X = [[
            pm25_lag,
            last["no2"],
            last["temperature"],
            last["humidity"],
            current_time.hour,
            current_time.day,
            current_time.month,
            pm25_lag
        ]]

        pred_aqi = int(model.predict(X)[0])
        pm25_lag *= 0.98  # decay effect

        forecasts.append({
            "timestamp": current_time.isoformat(),
            "value": min(500, pred_aqi),
            "isForecast": True
        })

    return forecasts

# -------------------------------
# EVENT IMPACT
# -------------------------------
@app.post("/event-impact")
def event_impact(data: dict):
    city = data["cityId"].lower()
    event = data["eventId"]
    hours = data.get("forecastHours", 12)

    impact_map = {
        "traffic": 1.15,
        "festival": 1.25,
        "construction": 1.2,
        "none": 1.0
    }

    multiplier = impact_map.get(event, 1.0)
    base_forecast = forecast(city, hours)

    for point in base_forecast:
        point["value"] = min(500, int(point["value"] * multiplier))

    return base_forecast

# -------------------------------
# CITY COMPARISON
# -------------------------------
@app.get("/compare")
def compare(city1: str, city2: str):
    city1 = city1.lower()
    city2 = city2.lower()

    if city1 not in cities or city2 not in cities:
        return None

    df1 = cities[city1]
    df2 = cities[city2]

    return {
        "city1": city_air_quality(city1),
        "city2": city_air_quality(city2),
        "comparison": {
            "currentDiff": int(df1.iloc[-1]["AQI"] - df2.iloc[-1]["AQI"]),
            "avgDiff": int(df1["AQI"].mean() - df2["AQI"].mean()),
            "maxDiff": int(df1["AQI"].max() - df2["AQI"].max())
        }
    }
