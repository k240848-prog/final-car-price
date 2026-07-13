# Car Price Simulator

A Streamlit website that trains a linear regression model on a used-car
dataset and estimates a car's selling price from details entered in a form.

## Purpose

Predicting the resale value of a used car from attributes such as its age,
mileage, fuel type, and original price. The app trains on historical data
each time a dataset is loaded, so predictions reflect the patterns present
in whichever dataset is being used.

## Features

- Upload a dataset in CSV, XLSX, or XLS format, or use the bundled
  `cardekho_data.csv` sample dataset by default.
- Friendly validation of required columns and data values instead of raw
  error tracebacks.
- A scikit-learn pipeline (`ColumnTransformer` + `SimpleImputer` +
  `OneHotEncoder` + `LinearRegression`) that handles preprocessing and
  prediction consistently, with no manual dummy-column construction.
- 5-fold cross-validated model performance (R², MAE, RMSE), plus a summary
  of how many rows were removed during cleaning.
- A prediction form with input validation (positive price, non-negative
  mileage, realistic model year).
- Dataset overview with charts: selling price distribution, present vs.
  selling price, fuel type counts, and actual vs. predicted price.

## Installation

```bash
python -m venv .venv
```

Activate the environment (Windows CMD):

```bat
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the website

```bash
streamlit run app.py
```

Streamlit will open the app in your browser (typically at
`http://localhost:8501`).

## Required dataset columns

Any dataset you upload must contain these columns:

- `Car_Name`
- `Year`
- `Selling_Price`
- `Present_Price`
- `Kms_Driven`
- `Fuel_Type`
- `Seller_Type`
- `Transmission`
- `Owner`

## Understanding the metrics

- **R² Score** - the fraction of the variation in selling price that the
  model explains, from 0 to 1 (higher is better). It is a regression
  quality measure, not a classification accuracy.
- **MAE (Mean Absolute Error)** - the average absolute difference between
  predicted and actual selling price, in the same unit as `Selling_Price`.
- **RMSE (Root Mean Squared Error)** - similar to MAE but penalizes larger
  errors more heavily, also in the same unit as `Selling_Price`.

## A note on predictions

Predicted prices are statistical estimates based on patterns in the
uploaded dataset - they are not a guarantee of real market value. Estimate
quality depends entirely on the quality, size, and representativeness of
the dataset used to train the model.

## Project files

- `app.py` - Streamlit interface (upload, form, metrics, charts).
- `model_utils.py` - data validation, cleaning, pipeline, training,
  evaluation, and prediction logic.
- `cardekho_data.csv` - bundled sample dataset.
- `project1.py` - the original terminal-based script this app was
  refactored from (kept for reference).
