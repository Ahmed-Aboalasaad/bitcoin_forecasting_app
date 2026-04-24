"""
Forecasting evaluation metrics.
"""

import numpy as np
import pandas as pd


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def compute_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    yt = np.array(y_true)
    yp = np.array(y_pred)
    return {
        "MAE ($)":  round(mae(yt, yp), 2),
        "RMSE ($)": round(rmse(yt, yp), 2),
        "MAPE (%)": round(mape(yt, yp), 4),
    }
