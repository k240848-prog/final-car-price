"""Car Price Simulator - a Streamlit website for exploring and predicting
used car selling prices with a scikit-learn linear regression pipeline.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import model_utils

st.set_page_config(page_title="Car Price Predictor", page_icon="🚗", layout="wide")

CUSTOM_CSS = """
<style>
    .block-container {padding-top: 2rem; padding-bottom: 2rem;}
    .app-header {
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        background: linear-gradient(90deg, #1f2a44 0%, #33507a 100%);
        color: #ffffff;
        margin-bottom: 1.25rem;
    }
    .app-header h1 {margin-bottom: 0.25rem;}
    .app-header p {margin: 0; opacity: 0.9;}
    div[data-testid="stForm"] {
        border: 1px solid #e3e6ec;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        background-color: rgba(127, 127, 127, 0.04);
    }
    div[data-testid="stMetric"] {
        background-color: rgba(127, 127, 127, 0.06);
        border-radius: 10px;
        padding: 0.75rem 0.5rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

st.markdown(
    """
    <div class="app-header">
        <h1>🚗 Car Price Predictor</h1>
        <p>Estimate a used car's selling price from historical dataset patterns.
        Results are statistical estimates, not a market valuation.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def _train_cached(raw_df: pd.DataFrame) -> model_utils.TrainingResult:
    return model_utils.train_and_evaluate(raw_df)


with st.sidebar:
    st.header("Dataset")
    st.caption("Upload a CSV, XLSX, or XLS dataset to train the model.")
    uploaded_file = st.file_uploader("Upload dataset", type=["csv", "xlsx", "xls"])
    st.divider()
    st.caption(
        "Required columns: " + ", ".join(model_utils.REQUIRED_COLUMNS)
    )

raw_df: pd.DataFrame | None = None
dataset_label = ""

if uploaded_file is None:
    st.info("Upload a dataset from the sidebar to start training the model.")
    st.stop()

try:
    raw_df = model_utils.load_dataset(uploaded_file)
    dataset_label = uploaded_file.name
except model_utils.DatasetValidationError as exc:
    st.error(str(exc))
    st.stop()
except Exception:
    st.error(
        "The dataset file could not be read. Please confirm it is a valid "
        "CSV, XLSX, or XLS file and try again."
    )
    st.stop()

missing_columns = model_utils.find_missing_columns(raw_df)
if missing_columns:
    st.error(
        "The dataset is missing required column(s): " + ", ".join(missing_columns)
    )
    st.stop()

try:
    with st.spinner(f"Training model on '{dataset_label}'..."):
        training_result = _train_cached(raw_df)
except model_utils.DatasetValidationError as exc:
    st.error(str(exc))
    st.stop()
except Exception:
    st.error(
        "Something went wrong while cleaning the data or training the model. "
        "Please check that the dataset values look reasonable and try again."
    )
    st.stop()

st.success(
    f"Model trained on '{dataset_label}' "
    f"({training_result.cleaning_stats.rows_after} valid rows used)."
)

tab_predict, tab_performance, tab_overview = st.tabs(
    ["🔮 Price Prediction", "📊 Model Performance", "🗂️ Dataset Overview"]
)

# ---------------------------------------------------------------------------
# Tab 1: Price Prediction
# ---------------------------------------------------------------------------
with tab_predict:
    st.subheader("Enter car details")
    this_year = model_utils.current_year()

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            present_price = st.number_input(
                "Present / original price", min_value=0.01, value=5.0, step=0.1, format="%.2f"
            )
            kms_driven = st.number_input("Kilometres driven", min_value=0, value=30000, step=500)
            owner = st.selectbox("Number of previous owners", [0, 1, 2, 3])
            model_year = st.selectbox(
                "Model year", list(range(this_year, model_utils.MIN_MODEL_YEAR - 1, -1))
            )
        with col2:
            fuel_type = st.selectbox("Fuel type", model_utils.FUEL_TYPES)
            seller_type = st.selectbox("Seller type", model_utils.SELLER_TYPES)
            transmission = st.selectbox("Transmission", model_utils.TRANSMISSIONS)

        submitted = st.form_submit_button("Predict selling price", width="stretch")

    if submitted:
        try:
            predicted_price = model_utils.predict_price(
                pipeline=training_result.pipeline,
                present_price=present_price,
                kms_driven=int(kms_driven),
                owner=int(owner),
                model_year=int(model_year),
                fuel_type=fuel_type,
                seller_type=seller_type,
                transmission=transmission,
            )
            st.metric("Estimated selling price", f"{predicted_price:.2f}")
            st.caption(
                "The figure uses the same monetary unit as the 'Selling_Price' column "
                "in the training dataset. This is a statistical estimate based on "
                "historical patterns, not a guaranteed market price."
            )
        except model_utils.PredictionInputError as exc:
            st.warning(str(exc))
        except Exception:
            st.error("Could not generate a prediction with the values provided. Please try again.")

# ---------------------------------------------------------------------------
# Tab 2: Model Performance
# ---------------------------------------------------------------------------
with tab_performance:
    st.subheader("Cross-validated performance (5-fold)")
    metric_col1, metric_col2, metric_col3 = st.columns(3)
    metric_col1.metric("Average R² Score", f"{training_result.avg_r2:.3f}")
    metric_col2.metric("Average MAE", f"{training_result.avg_mae:.3f}")
    metric_col3.metric("Average RMSE", f"{training_result.avg_rmse:.3f}")

    st.caption(
        "R² Score measures how well the model explains variation in selling price "
        "(closer to 1 is better). MAE and RMSE measure average prediction error "
        "in the same unit as Selling_Price (lower is better)."
    )

    st.markdown("**Individual fold results**")
    st.dataframe(training_result.fold_results, width="stretch")

    st.markdown("**Dataset cleaning summary**")
    stats = training_result.cleaning_stats
    stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4)
    stat_col1.metric("Rows before cleaning", stats.rows_before)
    stat_col2.metric("Rows after cleaning", stats.rows_after)
    stat_col3.metric("Duplicate rows removed", stats.duplicates_removed)
    stat_col4.metric("Invalid/outlier rows removed", stats.invalid_rows_removed + stats.outlier_rows_removed)
    st.caption(
        f"Of the removed invalid/outlier rows, {stats.invalid_rows_removed} failed basic "
        f"validity checks (e.g. negative values, impossible years) and "
        f"{stats.outlier_rows_removed} were removed by conservative IQR outlier filtering."
    )

# ---------------------------------------------------------------------------
# Tab 3: Dataset Overview
# ---------------------------------------------------------------------------
with tab_overview:
    st.subheader("Raw dataset preview")
    st.dataframe(raw_df.head(), width="stretch")
    st.write(f"Shape: {raw_df.shape[0]} rows x {raw_df.shape[1]} columns")
    st.write("Columns:", ", ".join(raw_df.columns.astype(str)))

    st.markdown("**Missing values per column**")
    st.dataframe(raw_df.isnull().sum().rename("Missing values"), width="stretch")

    st.markdown("**Numeric summary statistics**")
    st.dataframe(raw_df.select_dtypes(include="number").describe(), width="stretch")

    cleaned_df = training_result.cleaned_df
    st.subheader("Charts")

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("Selling price distribution")
        fig, ax = plt.subplots()
        ax.hist(cleaned_df["Selling_Price"], bins=20, color="#33507a")
        ax.set_xlabel("Selling Price")
        ax.set_ylabel("Count")
        st.pyplot(fig)
        plt.close(fig)

    with chart_col2:
        st.markdown("Present price vs selling price")
        fig, ax = plt.subplots()
        ax.scatter(cleaned_df["Present_Price"], cleaned_df["Selling_Price"], alpha=0.6, color="#1f2a44")
        ax.set_xlabel("Present Price")
        ax.set_ylabel("Selling Price")
        st.pyplot(fig)
        plt.close(fig)

    chart_col3, chart_col4 = st.columns(2)

    with chart_col3:
        st.markdown("Fuel type counts")
        fig, ax = plt.subplots()
        cleaned_df["Fuel_Type"].value_counts().plot(kind="bar", ax=ax, color="#33507a")
        ax.set_xlabel("Fuel Type")
        ax.set_ylabel("Count")
        st.pyplot(fig)
        plt.close(fig)

    with chart_col4:
        st.markdown("Actual vs predicted selling price")
        feature_columns = model_utils.NUMERIC_FEATURES + model_utils.CATEGORICAL_FEATURES
        predicted_values = training_result.pipeline.predict(cleaned_df[feature_columns])
        fig, ax = plt.subplots()
        ax.scatter(cleaned_df["Selling_Price"], predicted_values, alpha=0.6, color="#1f2a44")
        min_val = min(cleaned_df["Selling_Price"].min(), predicted_values.min())
        max_val = max(cleaned_df["Selling_Price"].max(), predicted_values.max())
        ax.plot([min_val, max_val], [min_val, max_val], color="#c0392b", linestyle="--")
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        st.pyplot(fig)
        plt.close(fig)
