"""Data validation, preprocessing, training, evaluation, and prediction helpers
for the Car Price Simulator Streamlit app.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

REQUIRED_COLUMNS = [
    "Car_Name",
    "Year",
    "Selling_Price",
    "Present_Price",
    "Kms_Driven",
    "Fuel_Type",
    "Seller_Type",
    "Transmission",
    "Owner",
]

NUMERIC_TRAINING_COLUMNS = ["Year", "Present_Price", "Kms_Driven", "Owner", "Selling_Price"]
CATEGORICAL_COLUMNS = ["Fuel_Type", "Seller_Type", "Transmission"]

NUMERIC_FEATURES = ["Present_Price", "Kms_Driven", "Owner", "car_age", "kmperyear"]
CATEGORICAL_FEATURES = CATEGORICAL_COLUMNS

FUEL_TYPES = ["Petrol", "Diesel", "CNG"]
SELLER_TYPES = ["Dealer", "Individual"]
TRANSMISSIONS = ["Manual", "Automatic"]

MIN_MODEL_YEAR = 1980


class DatasetValidationError(Exception):
    """Raised when an uploaded/loaded dataset is missing required columns."""


class PredictionInputError(Exception):
    """Raised when user-supplied prediction inputs are invalid."""


@dataclass
class CleaningStats:
    rows_before: int
    duplicates_removed: int
    invalid_rows_removed: int
    outlier_rows_removed: int
    rows_after: int


@dataclass
class TrainingResult:
    pipeline: Pipeline
    cleaned_df: pd.DataFrame
    fold_results: pd.DataFrame
    avg_r2: float
    avg_mae: float
    avg_rmse: float
    cleaning_stats: CleaningStats


def current_year() -> int:
    return datetime.now().year


def load_dataset(source: Any) -> pd.DataFrame:
    """Load a CSV or Excel dataset from a path or an uploaded file-like object."""
    name = getattr(source, "name", str(source))
    suffix = Path(name).suffix.lower()

    if hasattr(source, "seek"):
        source.seek(0)

    if suffix == ".csv":
        return pd.read_csv(source)
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(source)
    raise DatasetValidationError(
        f"Unsupported file type '{suffix or 'unknown'}'. Please upload a CSV, XLSX, or XLS file."
    )


def find_missing_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in REQUIRED_COLUMNS if col not in df.columns]


def validate_required_columns(df: pd.DataFrame) -> None:
    missing = find_missing_columns(df)
    if missing:
        raise DatasetValidationError(
            "The dataset is missing required column(s): " + ", ".join(missing)
        )


def _normalize_category(value: Any, canonical_values: list[str]) -> str:
    """Match a raw category value to its canonical spelling regardless of case/whitespace."""
    text = str(value).strip()
    for canonical in canonical_values:
        if text.lower() == canonical.lower():
            return canonical
    return text


def clean_dataset(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningStats]:
    """Clean a raw, validated dataset and engineer the features used for training."""
    validate_required_columns(raw_df)

    working_df = raw_df.copy()
    rows_before = len(working_df)

    working_df = working_df.drop_duplicates()
    duplicates_removed = rows_before - len(working_df)

    for column in NUMERIC_TRAINING_COLUMNS:
        working_df[column] = pd.to_numeric(working_df[column], errors="coerce")

    # Rows without a target value cannot be used for training.
    working_df = working_df.dropna(subset=["Selling_Price"])

    for column in ["Year", "Present_Price", "Kms_Driven", "Owner"]:
        if working_df[column].isna().any():
            working_df[column] = working_df[column].fillna(working_df[column].median())

    for column in CATEGORICAL_COLUMNS:
        if working_df[column].isna().any():
            working_df[column] = working_df[column].fillna(working_df[column].mode()[0])

    working_df["Fuel_Type"] = working_df["Fuel_Type"].apply(_normalize_category, args=(FUEL_TYPES,))
    working_df["Seller_Type"] = working_df["Seller_Type"].apply(_normalize_category, args=(SELLER_TYPES,))
    working_df["Transmission"] = working_df["Transmission"].apply(_normalize_category, args=(TRANSMISSIONS,))

    this_year = current_year()
    invalid_mask = (
        (working_df["Present_Price"] < 0)
        | (working_df["Kms_Driven"] < 0)
        | (working_df["Selling_Price"] < 0)
        | (working_df["Owner"] < 0)
        | (working_df["Year"] < MIN_MODEL_YEAR)
        | (working_df["Year"] > this_year)
    )
    invalid_rows_removed = int(invalid_mask.sum())
    working_df = working_df[~invalid_mask]

    # Conservative outlier removal: only on the two heavy-tailed numeric columns,
    # and only after invalid rows are already gone so the IQR isn't skewed by them.
    outlier_rows_removed = 0
    for column in ["Kms_Driven", "Present_Price"]:
        q1 = working_df[column].quantile(0.25)
        q3 = working_df[column].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        keep_mask = working_df[column].between(lower, upper)
        outlier_rows_removed += int((~keep_mask).sum())
        working_df = working_df[keep_mask]

    working_df["car_age"] = (this_year - working_df["Year"]).replace(0, 1)
    working_df["kmperyear"] = working_df["Kms_Driven"] / working_df["car_age"]

    rows_after = len(working_df)
    stats = CleaningStats(
        rows_before=rows_before,
        duplicates_removed=duplicates_removed,
        invalid_rows_removed=invalid_rows_removed,
        outlier_rows_removed=outlier_rows_removed,
        rows_after=rows_after,
    )
    return working_df, stats


def build_pipeline() -> Pipeline:
    """Build a fresh preprocessing + linear regression pipeline (untrained)."""
    numeric_transformer = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, NUMERIC_FEATURES),
            ("categorical", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", LinearRegression())])


def train_and_evaluate(raw_df: pd.DataFrame) -> TrainingResult:
    """Clean the dataset, run 5-fold CV, then fit a final pipeline on all cleaned rows."""
    cleaned_df, cleaning_stats = clean_dataset(raw_df)

    if len(cleaned_df) < 10:
        raise DatasetValidationError(
            "Not enough valid rows remain after cleaning to train a reliable model "
            f"(only {len(cleaned_df)} rows). Please provide a larger dataset."
        )

    feature_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    x = cleaned_df[feature_columns]
    y = cleaned_df["Selling_Price"]

    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    fold_rows: list[dict[str, Any]] = []

    for fold_number, (train_index, test_index) in enumerate(kfold.split(x), start=1):
        x_train, x_test = x.iloc[train_index], x.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]

        fold_pipeline = build_pipeline()
        fold_pipeline.fit(x_train, y_train)
        y_pred = fold_pipeline.predict(x_test)

        fold_rows.append(
            {
                "Fold": fold_number,
                "R2 Score": r2_score(y_test, y_pred),
                "MAE": mean_absolute_error(y_test, y_pred),
                "RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),
            }
        )

    fold_results = pd.DataFrame(fold_rows)

    # Refit on all valid cleaned rows; this is the pipeline used for website predictions.
    final_pipeline = build_pipeline()
    final_pipeline.fit(x, y)

    return TrainingResult(
        pipeline=final_pipeline,
        cleaned_df=cleaned_df,
        fold_results=fold_results,
        avg_r2=float(fold_results["R2 Score"].mean()),
        avg_mae=float(fold_results["MAE"].mean()),
        avg_rmse=float(fold_results["RMSE"].mean()),
        cleaning_stats=cleaning_stats,
    )


def validate_prediction_inputs(
    present_price: float,
    kms_driven: int,
    model_year: int,
) -> None:
    this_year = current_year()
    if present_price is None or present_price <= 0:
        raise PredictionInputError("Present price must be greater than zero.")
    if kms_driven is None or kms_driven < 0:
        raise PredictionInputError("Kilometres driven cannot be negative.")
    if model_year is None:
        raise PredictionInputError("Model year is required.")
    if model_year > this_year:
        raise PredictionInputError(f"Model year cannot be in the future (later than {this_year}).")
    if model_year < MIN_MODEL_YEAR:
        raise PredictionInputError(f"Model year must be {MIN_MODEL_YEAR} or later.")


def predict_price(
    pipeline: Pipeline,
    present_price: float,
    kms_driven: int,
    owner: int,
    model_year: int,
    fuel_type: str,
    seller_type: str,
    transmission: str,
) -> float:
    """Predict a car's selling price from raw form inputs using the fitted pipeline."""
    validate_prediction_inputs(present_price, kms_driven, model_year)

    this_year = current_year()
    car_age = this_year - model_year
    if car_age == 0:
        car_age = 1
    kmperyear = kms_driven / car_age

    input_row = pd.DataFrame(
        [
            {
                "Present_Price": present_price,
                "Kms_Driven": kms_driven,
                "Owner": owner,
                "car_age": car_age,
                "kmperyear": kmperyear,
                "Fuel_Type": _normalize_category(fuel_type, FUEL_TYPES),
                "Seller_Type": _normalize_category(seller_type, SELLER_TYPES),
                "Transmission": _normalize_category(transmission, TRANSMISSIONS),
            }
        ]
    )

    prediction = pipeline.predict(input_row)
    predicted_price = float(np.asarray(prediction).reshape(-1)[0])
    return max(predicted_price, 0.0)
