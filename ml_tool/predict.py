from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).parent / "models" / "pm25_model.joblib"
_model = None

RANGES = {
    "temp":(-30,50),
    "pressure":(900,1100),
    "dew_point":(-40,40),
    "rain":(0,100),
    "wind_speed":(0,50),
    "hour":(0,23),
    "month":(1,12)
}

def _get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Please train the model first.")
        _model = joblib.load(MODEL_PATH)
    return _model


def predict_pm25(temp, pressure, dew_point, rain, wind_speed,
                 wind_direction="NE", hour=12, month=1, station="Dongsi") -> dict:

    inputs = {
        "temp": temp, "pressure": pressure, "dew_point": dew_point,
        "rain": rain, "wind_speed": wind_speed, "hour": hour, "month": month,
    }

    for name, value in inputs.items():
        try:
            number = float(value)
        except (ValueError, TypeError):
            return {"status": "error", "message": f"'{name}' must be a number, got {value!r}"}
        low, high = RANGES[name]
        if not low <= number <= high:
            return {"status": "error", "message": f"'{name}' must be between {low} and {high}, got {number}"}

    row = pd.DataFrame([{
        "TEMP": temp, "PRES": pressure, "DEWP": dew_point, "RAIN": rain,
        "WSPM": wind_speed, "hour": int(hour), "month": int(month),
        "wd": str(wind_direction).upper(), "station": station,
    }])

    try:
        value = float(_get_model().predict(row)[0])
    except Exception as e:
        return {"status": "error", "message": f"Prediction failed: {e}"}

    return {
        "status": "ok",
        "pm25": round(max(value, 0.0), 1),
        "unit": "ug/m3",
        "inputs": {**inputs, "wind_direction": wind_direction, "station": station},
    }


if __name__ == "__main__":
    print(predict_pm25(temp=30, pressure=1005, dew_point=15, rain=0, wind_speed=1.2, hour=7, month=7))
    print(predict_pm25(temp=999, pressure=1005, dew_point=15, rain=0, wind_speed=1.2))