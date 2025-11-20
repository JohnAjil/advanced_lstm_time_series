from statsmodels.tsa.arima.model import ARIMA
import numpy as np

def arima_forecast(series, steps=10, order=(5,1,0)):
    model = ARIMA(series, order=order)
    model_fit = model.fit()
    forecast = model_fit.forecast(steps=steps)
    return np.array(forecast)
