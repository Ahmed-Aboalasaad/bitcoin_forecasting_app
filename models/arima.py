"""
ARIMA / SARIMA wrapper using statsmodels.
"""

import warnings
import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

from models.base import BaseForecaster, ForecastResult
from utils.metrics import compute_metrics


class ArimaForecaster(BaseForecaster):
    name = "ARIMA"

    def __init__(self, params: dict):
        self.params = params
        self._model_fit = None
        self._last_train_index = None

    def fit(self, train: pd.DataFrame) -> None:
        p = int(self.params.get("p", 5))
        d = int(self.params.get("d", 1))
        q = int(self.params.get("q", 0))

        series = train.set_index("ds")["y"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ARIMA(series, order=(p, d, q))
            self._model_fit = model.fit()
        self._train_end = train["ds"].iloc[-1]

    def predict(
        self,
        test: pd.DataFrame,
        horizon_days: int,
        confidence: float,
    ) -> ForecastResult:
        if self._model_fit is None:
            raise RuntimeError("Model is not fitted yet.")

        alpha = 1 - confidence
        total_steps = len(test) + horizon_days

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            forecast_obj = self._model_fit.get_forecast(steps=total_steps)

        pred_mean = forecast_obj.predicted_mean
        conf_int  = forecast_obj.conf_int(alpha=alpha)

        # Build date index
        freq_delta = test["ds"].iloc[0] - self._train_end if len(test) > 0 else pd.Timedelta("1D")
        start_dt   = self._train_end + freq_delta
        dates      = pd.date_range(start=start_dt, periods=total_steps, freq=freq_delta)

        all_ds    = pd.Series(dates, name="ds")
        all_yhat  = pd.Series(pred_mean.values, name="yhat")
        all_lower = pd.Series(conf_int.iloc[:, 0].values, name="yhat_lower")
        all_upper = pd.Series(conf_int.iloc[:, 1].values, name="yhat_upper")

        test_n   = len(test)
        bt_ds    = all_ds.iloc[:test_n]
        bt_yhat  = all_yhat.iloc[:test_n]
        bt_lower = all_lower.iloc[:test_n]
        bt_upper = all_upper.iloc[:test_n]

        ft_ds    = all_ds.iloc[test_n:]
        ft_yhat  = all_yhat.iloc[test_n:]
        ft_lower = all_lower.iloc[test_n:]
        ft_upper = all_upper.iloc[test_n:]

        metrics = compute_metrics(test["y"].values, bt_yhat.values) if test_n > 0 else {}

        return ForecastResult(
            forecast_ds    = ft_ds,
            forecast_yhat  = ft_yhat,
            forecast_lower = ft_lower,
            forecast_upper = ft_upper,
            test_ds        = bt_ds,
            test_yhat      = bt_yhat,
            test_lower     = bt_lower,
            test_upper     = bt_upper,
            metrics        = metrics,
        )

    @staticmethod
    def default_params() -> dict:
        return {"p": 5, "d": 1, "q": 0}


class SarimaForecaster(BaseForecaster):
    name = "SARIMA"

    def __init__(self, params: dict):
        self.params = params
        self._model_fit = None
        self._train_end = None

    def fit(self, train: pd.DataFrame) -> None:
        p  = int(self.params.get("p",  1))
        d  = int(self.params.get("d",  1))
        q  = int(self.params.get("q",  1))
        P  = int(self.params.get("P",  1))
        D  = int(self.params.get("D",  1))
        Q  = int(self.params.get("Q",  1))
        s  = int(self.params.get("s",  7))

        series = train.set_index("ds")["y"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SARIMAX(series, order=(p, d, q), seasonal_order=(P, D, Q, s))
            self._model_fit = model.fit(disp=False)
        self._train_end = train["ds"].iloc[-1]

    def predict(
        self,
        test: pd.DataFrame,
        horizon_days: int,
        confidence: float,
    ) -> ForecastResult:
        if self._model_fit is None:
            raise RuntimeError("Model is not fitted yet.")

        alpha       = 1 - confidence
        total_steps = len(test) + horizon_days

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            forecast_obj = self._model_fit.get_forecast(steps=total_steps)

        pred_mean = forecast_obj.predicted_mean
        conf_int  = forecast_obj.conf_int(alpha=alpha)

        freq_delta = test["ds"].iloc[0] - self._train_end if len(test) > 0 else pd.Timedelta("1D")
        start_dt   = self._train_end + freq_delta
        dates      = pd.date_range(start=start_dt, periods=total_steps, freq=freq_delta)

        all_ds    = pd.Series(dates)
        all_yhat  = pd.Series(pred_mean.values)
        all_lower = pd.Series(conf_int.iloc[:, 0].values)
        all_upper = pd.Series(conf_int.iloc[:, 1].values)

        test_n   = len(test)
        metrics  = compute_metrics(test["y"].values, all_yhat.iloc[:test_n].values) if test_n > 0 else {}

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
        return {"p": 1, "d": 1, "q": 1, "P": 1, "D": 1, "Q": 1, "s": 7}
    