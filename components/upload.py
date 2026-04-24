"""
Screen 1 — Data Upload & Validation.
"""

import streamlit as st
import pandas as pd

from utils.data_utils import validate_dataframe, prepare_series


def render_upload_screen():
    """Render the upload & validation screen. Returns True when ready to proceed."""

    # ── Hero ────────────────────────────────────────────────────────────────
    st.markdown(
        """
        <div class="hero-block">
            <div class="hero-ticker">₿ BTC</div>
            <h1 class="hero-title">Price Forecasting Portal</h1>
            <p class="hero-sub">
                Upload your Kaggle BTC CSV, validate the data, and configure
                your forecast — all in one place.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Upload widget ────────────────────────────────────────────────────────
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### 📂 Upload Dataset")
    uploaded = st.file_uploader(
        "Drop your Bitcoin CSV file here",
        type=["csv"],
        help="Supported: any Kaggle-style BTC CSV with a date/timestamp column and OHLC or price columns.",
    )
    st.markdown("</div>", unsafe_allow_html=True)

    if uploaded is None:
        _render_format_hint()
        return False

    # ── Parse ────────────────────────────────────────────────────────────────
    try:
        df = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"❌ Failed to read CSV: {e}")
        return False

    # ── Validate ─────────────────────────────────────────────────────────────
    result = validate_dataframe(df)

    # Display warnings
    for w in result.warnings:
        st.warning(f"⚠️ {w}")

    if not result.success:
        for err in result.errors:
            st.error(f"❌ {err}")
        return False

    info = result.info

    # ── Dataset summary card ─────────────────────────────────────────────────
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### ✅ Dataset Validated")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows",         f"{info['n_rows']:,}")
    col2.metric("Timestamp Col", info["ts_col"])
    col3.metric("Frequency",    info["freq"])
    col4.metric("Price Columns", len(info["price_cols"]))
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Column selection ─────────────────────────────────────────────────────
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### ⚙️ Column Configuration")

    price_col = st.selectbox(
        "Select the price column to train and forecast on:",
        options=info["price_cols"],
        index=0,
        help="Typically 'Close' is used for forecasting.",
    )

    # Resample hint for sub-daily data
    resample_daily = False
    if "minute" in info["freq"] or "second" in info["freq"] or "hour" in info["freq"]:
        st.info(
            "ℹ️ Sub-daily data detected. Prophet and ARIMA work best with daily or coarser data. "
            "We recommend resampling."
        )
        resample_daily = st.checkbox(
            "Resample to daily frequency (OHLC → last value per day)",
            value=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)

    # ── Proceed button ───────────────────────────────────────────────────────
    if st.button("🚀 Proceed to Forecasting →", type="primary", width='stretch'):
        # Prepare and store the clean series
        series = prepare_series(df, info["ts_col"], price_col)
        if resample_daily:
            series = (
                series.set_index("ds")["y"]
                .resample("D").last()
                .dropna()
                .reset_index()
                .rename(columns={"ds": "ds", "y": "y"})
            )
        st.session_state["series"]        = series
        st.session_state["price_col"]     = price_col
        st.session_state["dataset_freq"]  = "daily" if resample_daily else info["freq"]
        st.session_state["screen"]        = "forecast"
        st.rerun()

    return False


# ── Private helpers ──────────────────────────────────────────────────────────

def _render_format_hint():
    st.markdown('<div class="card hint-card">', unsafe_allow_html=True)
    st.markdown(
        """
        #### 📋 Expected CSV Format

        | Column | Description | Example values |
        |--------|-------------|---------------|
        | `Date` / `Timestamp` | Date or datetime of the record | `2023-01-01`, `2023-01-01 00:00:00` |
        | `Open` | Opening price (USD) | `16530.21` |
        | `High` | Highest price (USD) | `16741.83` |
        | `Low` | Lowest price (USD)  | `16477.50` |
        | `Close` | Closing price (USD) | `16625.08` |

        Compatible with the [Kaggle BTC/USD dataset](https://www.kaggle.com/datasets/imranbukhari/comprehensive-btcusd-1m-data).
        """
    )
    st.markdown("</div>", unsafe_allow_html=True)
