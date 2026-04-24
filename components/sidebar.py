"""
Sidebar: global forecast settings + modular model instance management.
"""

import streamlit as st
from config import MODEL_REGISTRY
from utils.colors import get_color


# ── Parameter widgets per model type ────────────────────────────────────────

def _render_prophet_params(key_prefix: str, defaults: dict) -> dict:
    params = {}
    params["changepoint_prior_scale"] = st.number_input(
        "Changepoint Prior Scale",
        min_value=0.001, max_value=0.5,
        value=float(defaults.get("changepoint_prior_scale", 0.05)),
        step=0.005, format="%.3f",
        key=f"{key_prefix}_cps",
        help="Controls flexibility of trend changes. Higher = more flexible.",
    )
    params["seasonality_prior_scale"] = st.number_input(
        "Seasonality Prior Scale",
        min_value=0.01, max_value=50.0,
        value=float(defaults.get("seasonality_prior_scale", 10.0)),
        step=0.5,
        key=f"{key_prefix}_sps",
        help="Strength of seasonality. Higher = stronger seasonality.",
    )
    params["seasonality_mode"] = st.selectbox(
        "Seasonality Mode",
        ["additive", "multiplicative"],
        index=0 if defaults.get("seasonality_mode", "additive") == "additive" else 1,
        key=f"{key_prefix}_sm",
    )
    params["yearly_seasonality"]  = st.checkbox("Yearly Seasonality",  value=defaults.get("yearly_seasonality", True),  key=f"{key_prefix}_ys")
    params["weekly_seasonality"]  = st.checkbox("Weekly Seasonality",  value=defaults.get("weekly_seasonality", True),  key=f"{key_prefix}_ws")
    params["daily_seasonality"]   = st.checkbox("Daily Seasonality",   value=defaults.get("daily_seasonality", False),  key=f"{key_prefix}_ds")
    return params


def _render_arima_params(key_prefix: str, defaults: dict) -> dict:
    params = {}
    c1, c2, c3 = st.columns(3)
    params["p"] = c1.number_input("p (AR)",  min_value=0, max_value=20, value=int(defaults.get("p", 5)), key=f"{key_prefix}_p")
    params["d"] = c2.number_input("d (I)",   min_value=0, max_value=3,  value=int(defaults.get("d", 1)), key=f"{key_prefix}_d")
    params["q"] = c3.number_input("q (MA)",  min_value=0, max_value=20, value=int(defaults.get("q", 0)), key=f"{key_prefix}_q")
    return params


def _render_sarima_params(key_prefix: str, defaults: dict) -> dict:
    params = {}
    st.markdown("**Non-seasonal order (p, d, q)**")
    c1, c2, c3 = st.columns(3)
    params["p"] = c1.number_input("p",  min_value=0, max_value=10, value=int(defaults.get("p", 1)), key=f"{key_prefix}_p")
    params["d"] = c2.number_input("d",  min_value=0, max_value=3,  value=int(defaults.get("d", 1)), key=f"{key_prefix}_d")
    params["q"] = c3.number_input("q",  min_value=0, max_value=10, value=int(defaults.get("q", 1)), key=f"{key_prefix}_q")
    st.markdown("**Seasonal order (P, D, Q, s)**")
    c4, c5, c6, c7 = st.columns(4)
    params["P"] = c4.number_input("P",  min_value=0, max_value=5,  value=int(defaults.get("P", 1)), key=f"{key_prefix}_P")
    params["D"] = c5.number_input("D",  min_value=0, max_value=2,  value=int(defaults.get("D", 1)), key=f"{key_prefix}_D")
    params["Q"] = c6.number_input("Q",  min_value=0, max_value=5,  value=int(defaults.get("Q", 1)), key=f"{key_prefix}_Q")
    params["s"] = c7.number_input("s (period)", min_value=2, max_value=365, value=int(defaults.get("s", 7)), key=f"{key_prefix}_s")
    return params


def _render_ml_params(key_prefix: str, defaults: dict) -> dict:
    params = {}
    params["lags"] = st.number_input(
        "Lag Features",
        min_value=1, max_value=60, value=int(defaults.get("lags", 14)),
        key=f"{key_prefix}_lags",
        help="Number of past time steps used as input features.",
    )
    params["rolling_window"] = st.number_input(
        "Rolling Window",
        min_value=2, max_value=60, value=int(defaults.get("rolling_window", 7)),
        key=f"{key_prefix}_rw",
        help="Window size for rolling mean/std features.",
    )
    params["n_estimators"] = st.number_input(
        "Number of Trees",
        min_value=10, max_value=1000, value=int(defaults.get("n_estimators", 200)),
        key=f"{key_prefix}_ne",
    )
    params["max_depth"] = st.number_input(
        "Max Depth",
        min_value=1, max_value=10, value=int(defaults.get("max_depth", 4)),
        key=f"{key_prefix}_md",
    )
    params["learning_rate"] = st.number_input(
        "Learning Rate",
        min_value=0.001, max_value=1.0, value=float(defaults.get("learning_rate", 0.05)),
        step=0.005, format="%.3f",
        key=f"{key_prefix}_lr",
    )
    return params


PARAM_RENDERERS = {
    "Prophet":      _render_prophet_params,
    "ARIMA":        _render_arima_params,
    "SARIMA":       _render_sarima_params,
    "ML Regressor": _render_ml_params,
}


# ── Main sidebar ─────────────────────────────────────────────────────────────

def _format_compact_number(value: float) -> str:
    """Format large numbers compactly to avoid overflow in narrow cards."""
    abs_v = abs(float(value))
    if abs_v >= 1_000_000_000:
        return f"{value/1_000_000_000:.2f}B"
    if abs_v >= 1_000_000:
        return f"{value/1_000_000:.2f}M"
    if abs_v >= 1_000:
        return f"{value/1_000:.2f}K"
    return f"{value:.2f}"


def _format_metric_value(metric_name: str, value: float) -> str:
    """Format metrics with compact rounding for sidebar cards."""
    if "$" in metric_name:
        return f"${_format_compact_number(value)}"
    return f"{float(value):.2f}%"

def render_sidebar() -> dict:
    """
    Render the full sidebar and return a dict with global settings.
    Mutates st.session_state["model_instances"] directly.
    """
    with st.sidebar:
        st.markdown('<div class="sidebar-header">⚙️ Control Panel</div>', unsafe_allow_html=True)

        # ── Global settings ───────────────────────────────────────────────
        st.markdown("#### 📊 Data Split")
        train_ratio = st.slider(
            "Training data ratio",
            min_value=0.5, max_value=0.95, value=0.8, step=0.05,
            format="%.2f",
            help="Fraction of data used for training. The rest is used for back-testing.",
        )

        st.markdown("#### 🔮 Forecast Settings")
        horizon_days = st.slider(
            "Forecast horizon (days)",
            min_value=7, max_value=365, value=30, step=1,
        )
        confidence = st.select_slider(
            "Confidence interval",
            options=[0.80, 0.90, 0.95, 0.99],
            value=0.95,
            format_func=lambda x: f"{int(x*100)}%",
        )

        st.markdown("---")

        # ── Add model ─────────────────────────────────────────────────────
        st.markdown("#### 🤖 Models")
        model_type = st.selectbox(
            "Model type",
            list(MODEL_REGISTRY.keys()),
            key="new_model_type",
        )
        if st.button("➕ Add Model Instance", width='stretch'):
            _add_model_instance(model_type)

        st.markdown("---")

        # ── Model instances ───────────────────────────────────────────────
        instances = st.session_state.get("model_instances", [])
        to_delete = []

        for i, inst in enumerate(instances):
            _render_model_card(inst, i, to_delete)

        # Process deletions (reverse order to preserve indices)
        for idx in sorted(to_delete, reverse=True):
            deleted = st.session_state["model_instances"].pop(idx)
            queued_ids = st.session_state.get("train_queue", [])
            st.session_state["train_queue"] = [mid for mid in queued_ids if mid != deleted["id"]]
        if to_delete:
            st.rerun()

    return {
        "train_ratio":   train_ratio,
        "horizon_days":  horizon_days,
        "confidence":    confidence,
    }


# ── Instance helpers ─────────────────────────────────────────────────────────

def _add_model_instance(model_type: str):
    if "model_instances" not in st.session_state:
        st.session_state["model_instances"] = []
    if "next_model_instance_id" not in st.session_state:
        st.session_state["next_model_instance_id"] = 0

    model_id = st.session_state["next_model_instance_id"]
    st.session_state["next_model_instance_id"] += 1
    idx = len(st.session_state["model_instances"])
    color = get_color(model_id)
    inst  = {
        "id":         model_id,
        "type":       model_type,
        "color":      color,
        "params":     MODEL_REGISTRY[model_type].default_params(),
        "status":     "idle",    # idle | training | done | error
        "result":     None,
        "visible":    True,
        "label":      f"{model_type} #{model_id + 1}",
    }
    st.session_state["model_instances"].append(inst)


def _render_model_card(inst: dict, idx: int, to_delete: list):
    color  = inst["color"]
    status = inst["status"]

    # Status badge
    badge_map = {
        "idle":     ("⬜", ""),
        "training": ("⏳", "training…"),
        "done":     ("✅", "trained"),
        "error":    ("❌", "error"),
    }
    icon, label_suffix = badge_map.get(status, ("", ""))

    display_label = inst["label"]
    if status == "training":
        display_label = f"🔃 {display_label}"

    header_label = f"{icon} **{display_label}**"
    if label_suffix:
        header_label += f" — _{label_suffix}_"

    with st.expander(header_label, expanded=(status == "idle")):
        # Color swatch
        st.markdown(
            f'<div style="width:100%;height:4px;background:{color};border-radius:2px;margin-bottom:8px;"></div>',
            unsafe_allow_html=True,
        )

        # Rename
        new_label = st.text_input(
            "Instance name",
            value=inst["label"],
            key=f"label_{inst['id']}",
        )
        inst["label"] = new_label

        # Parameters
        renderer = PARAM_RENDERERS.get(inst["type"])
        if renderer:
            new_params = renderer(
                key_prefix=f"inst_{inst['id']}",
                defaults=inst["params"],
            )
            inst["params"] = new_params

        # Action row
        col_train, col_vis, col_del = st.columns([3, 1, 1])

        with col_train:
            btn_label   = "🏋️ Train" if status != "training" else "⏳ Training…"
            btn_disabled = (status == "training")
            if st.button(btn_label, key=f"train_{inst['id']}", disabled=btn_disabled, width='stretch'):
                st.session_state["model_instances"][idx]["status"] = "training"
                queue = st.session_state.get("train_queue", [])
                if inst["id"] not in queue:
                    st.session_state["train_queue"] = queue + [inst["id"]]

        with col_vis:
            eye = "👁️" if inst.get("visible", True) else "🙈"
            if st.button(eye, key=f"vis_{inst['id']}", help="Toggle forecast visibility"):
                st.session_state["model_instances"][idx]["visible"] = not inst.get("visible", True)

        with col_del:
            if st.button("🗑️", key=f"del_{inst['id']}", help="Remove this model"):
                to_delete.append(idx)

        # Show metrics if trained
        if status == "done" and inst.get("result"):
            result = inst["result"]
            if result.metrics:
                st.markdown("**Back-test metrics (test set):**")
                cols = st.columns(len(result.metrics))
                for c, (k, v) in zip(cols, result.metrics.items()):
                    c.markdown(
                        f"""
                        <div style="line-height:1.1; padding:2px 0;">
                            <div style="font-size:0.72rem; color:#64748B;">{k}</div>
                            <div style="font-size:0.88rem; font-weight:600; white-space:nowrap;">{_format_metric_value(k, v)}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        # Show error
        if status == "error" and inst.get("error_msg"):
            st.error(inst["error_msg"])
            