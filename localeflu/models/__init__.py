"""Available models. To add one, write a class with `forecast(snapshot, location, horizons)` returning an array of
shape (horizons, 23 quantiles) in weekly admissions, and list it here."""
from .ridge_growth import RidgeGrowth

MODELS = {"ridge_growth": RidgeGrowth}
