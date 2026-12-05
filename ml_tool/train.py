import glob
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_squared_error, r2_score

data_dir="data/PRSA_Data_20130301-20170228"
model_path=Path("models/pm25_model.joblib")

numerical_features = ["DEWP", "TEMP", "PRES", "RAIN", "WSPM", "hour", "month"]
categorical_features = ["wd", "station"]
target="PM2.5"


def load_data() -> pd.DataFrame:
    csv_files = glob.glob(f"{data_dir}/*.csv")
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in directory: {data_dir}")
    return pd.concat((pd.read_csv(file) for file in csv_files), ignore_index=True)

def main() -> None:

    df = load_data()

    df=df.dropna(subset=[target])

    x = df[numerical_features + categorical_features]
    y = df[target]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)   

    preprocessor = ColumnTransformer(
        
        transformers=[
            ("num", "passthrough", numerical_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", HistGradientBoostingRegressor(max_iter=100, random_state=42)),
        ]
    )

    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    print(f"Mean Squared Error: {mse}")
    print(f"R^2 Score: {r2}")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    main()