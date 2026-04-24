"""
Facebook / Meta Prophet wrapper.
"""

import pandas as pd
import numpy as np
from prophet import Prophet

from models.base import BaseForecaster, ForecastResult
from utils.metrics import compute_metrics


class ProphetForecaster(BaseForecaster):
    name = "Prophet"

    def __init__(self, params: dict):
        self.params = params
        self._model: Prophet | None = None
        self._last_train_ds: pd.Timestamp | None = None
        self._train_freq: str = "D"   # resolved during fit
        self._train_step_seconds: float = 86400.0

    # ── Public API ──────────────────────────────────────────────────────────

    def fit(self, train: pd.DataFrame) -> None:
        changepoint_prior   = float(self.params.get("changepoint_prior_scale", 0.05))
        seasonality_prior   = float(self.params.get("seasonality_prior_scale", 10.0))
        seasonality_mode    = self.params.get("seasonality_mode", "additive")
        yearly_seasonality  = self.params.get("yearly_seasonality", True)
        weekly_seasonality  = self.params.get("weekly_seasonality", True)
        daily_seasonality   = self.params.get("daily_seasonality", False)

        self._model = Prophet(
            changepoint_prior_scale  = changepoint_prior,
            seasonality_prior_scale  = seasonality_prior,
            seasonality_mode         = seasonality_mode,
            yearly_seasonality       = yearly_seasonality,
            weekly_seasonality       = weekly_seasonality,
            daily_seasonality        = daily_seasonality,
            interval_width           = 0.95,   # overridden in predict()
        )
        self._model.fit(train[["ds", "y"]])
        self._last_train_ds = train["ds"].max()
        # infer rough frequency from training data
        diffs = train["ds"].diff().dropna()
        median_sec = diffs.median().total_seconds()
        self._train_step_seconds = max(1.0, float(median_sec))
        self._train_freq = self._seconds_to_freq(self._train_step_seconds)

    def predict(
        self,
        test: pd.DataFrame,
        horizon_days: int,
        confidence: float,
    ) -> ForecastResult:
        if self._model is None:
            raise RuntimeError("Model is not fitted yet.")

        # Re-create model with correct interval_width
        self._model.interval_width = confidence

        # Build future frame: test period + future horizon
        periods_for_horizon = self._days_to_periods(horizon_days)
        future = self._model.make_future_dataframe(
            periods=len(test) + periods_for_horizon,
            freq=self._train_freq,
            include_history=False,
        )
        forecast_df = self._model.predict(future)

        # Split back-test vs future
        test_mask   = forecast_df["ds"] <= test["ds"].max()
        future_mask = forecast_df["ds"] >  test["ds"].max()

        bt = forecast_df[test_mask].copy()
        ft = forecast_df[future_mask].copy()

        # Align back-test with actual test rows
        bt_aligned = (
            bt.set_index("ds")[["yhat", "yhat_lower", "yhat_upper"]]
            .reindex(test["ds"].values)
            .reset_index()
        )
        bt_aligned.columns = ["ds", "yhat", "yhat_lower", "yhat_upper"]
        bt_aligned = bt_aligned.dropna()

        test_subset = test[test["ds"].isin(bt_aligned["ds"])]
        metrics = compute_metrics(test_subset["y"].values, bt_aligned["yhat"].values) if len(bt_aligned) else {}

        return ForecastResult(
            forecast_ds    = ft["ds"],
            forecast_yhat  = ft["yhat"],
            forecast_lower = ft["yhat_lower"],
            forecast_upper = ft["yhat_upper"],
            test_ds        = bt_aligned["ds"],
            test_yhat      = bt_aligned["yhat"],
            test_lower     = bt_aligned["yhat_lower"],
            test_upper     = bt_aligned["yhat_upper"],
            metrics        = metrics,
        )

    # ── Helpers ─────────────────────────────────────────────────────────────

    def _days_to_periods(self, days: int) -> int:
        """Convert horizon in days to number of data-frequency periods."""
        seconds_per_day = 86400.0
        periods = int(round((days * seconds_per_day) / max(1.0, self._train_step_seconds)))
        return max(1, periods)

    @staticmethod
    def _seconds_to_freq(seconds: float) -> str:
        """Return a pandas-friendly frequency string."""
        sec = max(1, int(round(seconds)))
        if sec % 86400 == 0:
            return f"{sec // 86400}D"
        if sec % 3600 == 0:
            return f"{sec // 3600}h"
        if sec % 60 == 0:
            return f"{sec // 60}min"
        return f"{sec}s"

    @staticmethod
    def default_params() -> dict:
        return {
            "changepoint_prior_scale": 0.05,
            "seasonality_prior_scale": 10.0,
            "seasonality_mode":        "additive",
            "yearly_seasonality":      True,
            "weekly_seasonality":      True,
            "daily_seasonality":       False,
        }