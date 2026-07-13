from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Union

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold


CURRENT_YEAR = date.today().year
FEATURE_COLUMNS = [
    "Present_Price",
    "Kms_Driven",
    "Owner",
    "car_age",
    "Fuel_Type_Diesel",
    "Fuel_Type_Petrol",
    "Seller_Type_Individual",
    "Transmission_Manual",
    "kmperyear",
]


@dataclass
class PredictionResult:
    selling_price: float
    lower_estimate: float
    upper_estimate: float
    inputs: dict[str, Any]
    features: dict[str, Any]


class CarPriceModel:
    def __init__(self, dataset_path: Union[str, Path]) -> None:
        self.dataset_path = Path(dataset_path)
        self.model = LinearRegression()
        self.feature_columns = FEATURE_COLUMNS
        self.metrics: dict[str, float] = {}
        self.dataset_summary: dict[str, Any] = {}
        self._train()

    def _prepare_dataframe(self) -> pd.DataFrame:
        df = pd.read_csv(self.dataset_path)
        cleaned = df.copy().drop_duplicates()
        cleaned = cleaned.drop("Car_Name", axis=1)

        cleaned["Kms_Driven"] = cleaned["Kms_Driven"].fillna(cleaned["Kms_Driven"].median())
        cleaned["Present_Price"] = cleaned["Present_Price"].fillna(cleaned["Present_Price"].median())
        cleaned["Fuel_Type"] = cleaned["Fuel_Type"].fillna(cleaned["Fuel_Type"].mode()[0])
        cleaned["Seller_Type"] = cleaned["Seller_Type"].fillna(cleaned["Seller_Type"].mode()[0])
        cleaned["Transmission"] = cleaned["Transmission"].fillna(cleaned["Transmission"].mode()[0])
        cleaned["Owner"] = cleaned["Owner"].fillna(cleaned["Owner"].mode()[0])

        cleaned["car_age"] = (CURRENT_YEAR - cleaned["Year"]).clip(lower=1)
        cleaned = pd.get_dummies(
            cleaned,
            columns=["Fuel_Type", "Seller_Type", "Transmission"],
            drop_first=True,
        )
        cleaned["kmperyear"] = cleaned["Kms_Driven"] / cleaned["car_age"]
        cleaned = cleaned.drop("Year", axis=1)

        for column in self.feature_columns:
            if column not in cleaned.columns:
                cleaned[column] = 0

        cleaned[self.feature_columns] = cleaned[self.feature_columns].astype(float)

        for col in ["Kms_Driven", "Present_Price"]:
            q1 = cleaned[col].quantile(0.25)
            q3 = cleaned[col].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            cleaned = cleaned[(cleaned[col] >= lower) & (cleaned[col] <= upper)]

        self.dataset_summary = {
            "rows": int(len(df)),
            "rows_after_cleaning": int(len(cleaned)),
            "price_min": float(cleaned["Selling_Price"].min()),
            "price_max": float(cleaned["Selling_Price"].max()),
            "present_price_min": float(cleaned["Present_Price"].min()),
            "present_price_max": float(cleaned["Present_Price"].max()),
            "kms_min": int(cleaned["Kms_Driven"].min()),
            "kms_max": int(cleaned["Kms_Driven"].max()),
            "current_year": CURRENT_YEAR,
        }
        return cleaned

    def _train(self) -> None:
        cleaned = self._prepare_dataframe()
        y = cleaned["Selling_Price"]
        x = cleaned[self.feature_columns]

        kfold = KFold(n_splits=5, shuffle=True, random_state=42)
        r2_scores: list[float] = []
        mae_scores: list[float] = []
        rmse_scores: list[float] = []

        for train_index, test_index in kfold.split(x):
            x_train, x_test = x.iloc[train_index], x.iloc[test_index]
            y_train, y_test = y.iloc[train_index], y.iloc[test_index]
            fold_model = LinearRegression()
            fold_model.fit(x_train, y_train)
            y_pred = fold_model.predict(x_test)
            r2_scores.append(float(r2_score(y_test, y_pred)))
            mae_scores.append(float(mean_absolute_error(y_test, y_pred)))
            rmse_scores.append(float(np.sqrt(mean_squared_error(y_test, y_pred))))

        self.model.fit(x, y)
        self.metrics = {
            "r2": float(np.mean(r2_scores)),
            "mae": float(np.mean(mae_scores)),
            "rmse": float(np.mean(rmse_scores)),
        }

    def predict(self, payload: dict[str, Any]) -> PredictionResult:
        present_price = self._as_float(payload.get("present_price"), "Present price")
        kms_driven = self._as_int(payload.get("kms_driven"), "Kilometers driven")
        owner = self._as_int(payload.get("owner"), "Owner")
        model_year = self._as_int(payload.get("model_year"), "Model year")
        fuel_type = self._as_choice(payload.get("fuel_type"), "Fuel type", ["Petrol", "Diesel", "CNG"])
        seller_type = self._as_choice(payload.get("seller_type"), "Seller type", ["Dealer", "Individual"])
        transmission = self._as_choice(payload.get("transmission"), "Transmission", ["Manual", "Automatic"])

        if present_price <= 0:
            raise ValueError("Present price must be greater than zero.")
        if kms_driven < 0:
            raise ValueError("Kilometers driven cannot be negative.")
        if owner < 0:
            raise ValueError("Owner count cannot be negative.")
        if model_year < 1980 or model_year > CURRENT_YEAR:
            raise ValueError(f"Model year must be between 1980 and {CURRENT_YEAR}.")

        car_age = max(CURRENT_YEAR - model_year, 1)
        features = {
            "Present_Price": present_price,
            "Kms_Driven": kms_driven,
            "Owner": owner,
            "car_age": car_age,
            "Fuel_Type_Diesel": 1 if fuel_type == "Diesel" else 0,
            "Fuel_Type_Petrol": 1 if fuel_type == "Petrol" else 0,
            "Seller_Type_Individual": 1 if seller_type == "Individual" else 0,
            "Transmission_Manual": 1 if transmission == "Manual" else 0,
            "kmperyear": kms_driven / car_age,
        }
        frame = pd.DataFrame([features], columns=self.feature_columns)
        predicted = max(float(self.model.predict(frame)[0]), 0.0)
        margin = max(self.metrics.get("mae", 0.0), 0.25)

        normalized_inputs = {
            "present_price": present_price,
            "kms_driven": kms_driven,
            "owner": owner,
            "model_year": model_year,
            "fuel_type": fuel_type,
            "seller_type": seller_type,
            "transmission": transmission,
        }
        return PredictionResult(
            selling_price=predicted,
            lower_estimate=max(predicted - margin, 0.0),
            upper_estimate=predicted + margin,
            inputs=normalized_inputs,
            features=features,
        )

    @staticmethod
    def _as_float(value: Any, label: str) -> float:
        try:
            return float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} must be a number.") from exc

    @staticmethod
    def _as_int(value: Any, label: str) -> int:
        try:
            return int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} must be a whole number.") from exc

    @staticmethod
    def _as_choice(value: Any, label: str, choices: list[str]) -> str:
        text = str(value or "").strip()
        for choice in choices:
            if text.lower() == choice.lower():
                return choice
        raise ValueError(f"{label} must be one of: {', '.join(choices)}.")

