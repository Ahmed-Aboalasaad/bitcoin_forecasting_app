import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from components.upload import render_upload_screen
from components.sidebar import render_sidebar
from config import MODEL_REGISTRY
from utils.data_utils import train_test_split
from utils.colors import HISTORICAL_COLOR, TRAIN_SPLIT_COLOR


def main():
    st.set_page_config(
        page_title="Bitcoin Price Forecasting Portal",
        page_icon="₿",
        layout="wide",
    )

    # Custom CSS for styling
    st.markdown(
        """
        <style>
        .hero-block { text-align: center; margin-bottom: 2rem; }
        .hero-ticker { font-size: 3rem; font-weight: bold; color: #F7931A; }
        .hero-title { font-size: 2rem; margin: 0.5rem 0; }
        .hero-sub { color: #666; }
        .card { background: #f8f9fa; padding: 1rem; border-radius: 8px; margin: 1rem 0; }
        .hint-card { border-left: 4px solid #F7931A; }
        .sidebar-header { font-size: 1.2rem; font-weight: bold; margin-bottom: 1rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    screen = st.session_state.get("screen", "upload")

    if screen == "upload":
        render_upload_screen()
    else:
        # Forecast screen
        global_settings = render_sidebar()

        # Process training queue
        queue_processed = _process_training_queue(global_settings)
        if queue_processed:
            st.rerun()

        # Main content
        st.title("₿ Bitcoin Price Forecasting")

        series = st.session_state.get("series")
        if series is not None:
            _render_forecast_plot(series, global_settings)
        else:
            st.error("No data available. Please upload a dataset.")


def _process_training_queue(global_settings):
    """Train models in the queue."""
    train_queue = st.session_state.get("train_queue", [])
    if not train_queue:
        return False

    series = st.session_state.get("series")
    if series is None:
        return False

    train_ratio = global_settings["train_ratio"]
    train, test = train_test_split(series, train_ratio)
    instances = st.session_state.get("model_instances", [])
    instances_by_id = {inst["id"]: inst for inst in instances}

    with st.spinner("Training model instances…"):
        for inst_id in train_queue:
            inst = instances_by_id.get(inst_id)
            if inst is None:
                continue
            inst["status"] = "training"
            inst["error_msg"] = ""

            try:
                model_class = MODEL_REGISTRY[inst["type"]]
                model = model_class(inst.get("params", {}))
                model.fit(train)

                result = model.predict(
                    test,
                    global_settings["horizon_days"],
                    global_settings["confidence"],
                )
                inst["result"] = result
                inst["status"] = "done"
            except Exception as e:
                inst["status"] = "error"
                inst["error_msg"] = str(e)

    st.session_state["train_queue"] = []
    return True


def _render_forecast_plot(series: pd.DataFrame, global_settings):
    """Render the main forecast plot."""
    fig = go.Figure()

    # Historical data
    fig.add_trace(go.Scatter(
        x=series["ds"],
        y=series["y"],
        mode="lines",
        name="Historical",
        line=dict(color=HISTORICAL_COLOR, width=2),
    ))

    # Train/test split line
    train_ratio = global_settings["train_ratio"]
    split_idx = min(max(int(len(series) * train_ratio), 1), len(series) - 1)
    split_date = series.iloc[split_idx]["ds"]
    # fig.add_vline(
    #     x=split_date,
    #     line=dict(color=TRAIN_SPLIT_COLOR, dash="dash"),
    #     annotation_text="Train/Test Split",
    #     annotation_position="top right",
    # )
    split_date_str = pd.to_datetime(split_date).strftime("%Y-%m-%d")
    fig.add_vline(
        x=split_date_str,
        line_dash="dash",
        line_color=TRAIN_SPLIT_COLOR,
    )
    fig.add_annotation(
        x=split_date_str,
        y=1,
        yref="paper",
        text="Train/Test Split",
        showarrow=False,
        xanchor="left",
        yanchor="bottom",
    )

    # Model forecasts
    instances = st.session_state.get("model_instances", [])
    for inst in instances:
        if not inst.get("visible", True) or inst["status"] != "done":
            continue

        result = inst["result"]
        color = inst["color"]
        label = inst["label"]

        # Test predictions
        if not result.test_ds.empty:
            fig.add_trace(go.Scatter(
                x=result.test_ds,
                y=result.test_yhat,
                mode="lines",
                name=f"{label} (Test)",
                line=dict(color=color, width=2, dash="dot"),
            ))

        # Future forecast
        if not result.forecast_ds.empty:
            fig.add_trace(go.Scatter(
                x=result.forecast_ds,
                y=result.forecast_yhat,
                mode="lines",
                name=f"{label} (Forecast)",
                line=dict(color=color, width=3),
            ))

            # Confidence interval
            fig.add_trace(go.Scatter(
                x=result.forecast_ds,
                y=result.forecast_upper,
                mode="lines",
                line=dict(width=0),
                showlegend=False,
            ))
            fig.add_trace(go.Scatter(
                x=result.forecast_ds,
                y=result.forecast_lower,
                mode="lines",
                fill="tonexty",
                fillcolor=f"rgba({int(color[1:3],16)}, {int(color[3:5],16)}, {int(color[5:7],16)}, 0.2)",
                line=dict(width=0),
                name=f"{label} CI",
            ))

    fig.update_layout(
        title="Bitcoin Price Forecast",
        xaxis_title="Date",
        yaxis_title="Price (USD)",
        height=600,
        hovermode="x unified",
    )

    st.plotly_chart(fig, width='stretch')


if __name__ == "__main__":
    main()