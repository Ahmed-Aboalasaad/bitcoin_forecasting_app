from models.prophet import ProphetForecaster
from models.arima   import ArimaForecaster, SarimaForecaster
from models.ml      import MLForecaster

MODEL_REGISTRY = {
    "Prophet":       ProphetForecaster,
    "ARIMA":         ArimaForecaster,
    "SARIMA":        SarimaForecaster,
    "ML Regressor":  MLForecaster,
}
