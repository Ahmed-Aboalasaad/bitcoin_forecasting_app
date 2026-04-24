"""
ML Regressor forecaster using lag features + gradient boosting.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from models.base import BaseForecaster, ForecastResult
from utils.metrics import compute_metrics


def _make_features(series: pd.Series, lags: int, window: int) -> pd.DataFrame:
    """Create lag + rolling features from a price series."""
    df = pd.DataFrame({"y": series.values})
    for i in range(1, lags + 1):
        df[f"lag_{i}"] = df["y"].shift(i)
    df[f"rolling_mean_{window}"] = df["y"].shift(1).rolling(window).mean()
    df[f"rolling_std_{window}"]  = df["y"].shift(1).rolling(window).std()
    df = df.dropna()
    return df


class MLForecaster(BaseForecaster):
    name = "ML Regressor"

    def __init__(self, params: dict):
        self.params     = params
        self._pipeline  = None
        self._lags      = int(params.get("lags", 14))
        self._window    = int(params.get("rolling_window", 7))
        self._last_vals = None   # last `lags` values of training series (for rolling forecast)
        self._train_end = None

    def fit(self, train: pd.DataFrame) -> None:
        n_estimators   = int(self.params.get("n_estimators", 200))
        max_depth      = int(self.params.get("max_depth", 4))
        learning_rate  = float(self.params.get("learning_rate", 0.05))

        feat_df = _make_features(train["y"], self._lags, self._window)
        X = feat_df.drop(columns=["y"]).values
        y = feat_df["y"].values

        self._pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", GradientBoostingRegressor(
                n_estimators  = n_estimators,
                max_depth     = max_depth,
                learning_rate = learning_rate,
                random_state  = 42,
            )),
        ])
        self._pipeline.fit(X, y)
        self._last_vals = train["y"].values[-(self._lags + self._window):]
        self._train_end = train["ds"].iloc[-1]

    def predict(
        self,
        test: pd.DataFrame,
        horizon_days: int,
        confidence: float,
    ) -> ForecastResult:
        if self._pipeline is None:
            raise RuntimeError("Model is not fitted yet.")

        total_steps = len(test) + horizon_days
        history     = list(self._last_vals)
        predictions = []

        for _ in range(total_steps):
            lags_vals = history[-self._lags:]
            roll_vals = history[-self._window:]
            row = lags_vals[::-1] + [
                float(np.mean(roll_vals)),
                float(np.std(roll_vals) if len(roll_vals) > 1 else 0),
            ]
            pred = self._pipeline.predict(np.array(row).reshape(1, -1))[0]
            predictions.append(float(pred))
            history.append(pred)

        # Naïve uncertainty: scale by residual std on training data
        feat_df = _make_features(
            pd.Series(list(self._last_vals)),
            self._lags, self._window
        )
        if len(feat_df) > 0:
            X_tr = feat_df.drop(columns=["y"]).values
            y_tr = feat_df["y"].values
            resid_std = float(np.std(y_tr - self._pipeline.predict(X_tr)))
        else:
            resid_std = float(np.std(predictions) * 0.1)

        z = _z_score(confidence)
        preds     = np.array(predictions)
        # Uncertainty grows with time
        time_idx  = np.arange(1, total_steps + 1)
        half_band = z * resid_std * np.sqrt(time_idx / total_steps + 1)
        lower     = preds - half_band
        upper     = preds + half_band

        freq_delta = (test["ds"].iloc[0] - self._train_end) if len(test) > 0 else pd.Timedelta("1D")
        start_dt   = self._train_end + freq_delta
        dates      = pd.date_range(start=start_dt, periods=total_steps, freq=freq_delta)

        all_ds    = pd.Series(dates)
        all_yhat  = pd.Series(preds)
        all_lower = pd.Series(lower)
        all_upper = pd.Series(upper)

        test_n  = len(test)
        metrics = compute_metrics(test["y"].values, preds[:test_n]) if test_n > 0 else {}

        return ForecastResult(
            forecast_ds    = all_ds.iloc[test_n:],
            forecast_yhat  = all_yhat.iloc[test_n:],
            forecast_lower = all_lower.iloc[test_n:],
            forecast_upper = all_upper.iloc[test_n:],
            test_ds        = all_ds.iloc[:test_n],
            test_yhat      = all_yhat.iloc[:test_n],
            test_lower     = all_lower.iloc[:test_n],
            test_upper     = all_upper.iloc[:test_n],
            metrics        = metrics,
        )

    @staticmethod
    def default_params() -> dict:
        return {
            "lags":           14,
            "rolling_window":  7,
            "n_estimators":  200,
            "max_depth":       4,
            "learning_rate": 0.05,
        }


def _z_score(confidence: float) -> float:
    from scipy.stats import norm
    return float(norm.ppf((1 + confidence) / 2))
