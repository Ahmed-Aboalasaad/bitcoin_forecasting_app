"""
Abstract base class for all forecasting model wrappers.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional
import pandas as pd


@dataclass
class ForecastResult:
    """Holds the output of a trained model."""
    # Future forecast
    forecast_ds:    pd.Series    = field(default_factory=pd.Series)
    forecast_yhat:  pd.Series    = field(default_factory=pd.Series)
    forecast_lower: pd.Series    = field(default_factory=pd.Series)
    forecast_upper: pd.Series    = field(default_factory=pd.Series)

    # Back-test on test set
    test_ds:        pd.Series    = field(default_factory=pd.Series)
    test_yhat:      pd.Series    = field(default_factory=pd.Series)
    test_lower:     pd.Series    = field(default_factory=pd.Series)
    test_upper:     pd.Series    = field(default_factory=pd.Series)

    # Metrics
    metrics: dict = field(default_factory=dict)


class BaseForecaster(ABC):
    """All model wrappers must implement this interface."""

    name: str = "BaseForecaster"

    @abstractmethod
    def fit(self, train: pd.DataFrame) -> None:
        """Fit the model on a [ds, y] DataFrame."""
        ...

    @abstractmethod
    def predict(
        self,
        test: pd.DataFrame,
        horizon_days: int,
        confidence: float,
    ) -> ForecastResult:
        """
        Generate predictions for the test set AND `horizon_days` into the future.

        Parameters
        ----------
        test        : [ds, y] test DataFrame (for back-testing)
        horizon_days: number of future days to forecast
        confidence  : confidence level as a fraction (e.g. 0.95)
        """
        ...

    @staticmethod
    def default_params() -> dict:
        """Return the default hyper-parameters as a dict (for sidebar display)."""
        return {}
