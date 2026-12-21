"""Available models. To add one, write a class with `forecast(snapshot, location, horizons)` returning an array of
shape (horizons, 23 quantiles) in weekly admissions, and list it here."""
from .ridge_growth import RidgeGrowth
from .shared_start import SharedStart

MODELS = {"ridge_growth": RidgeGrowth, "shared_start": SharedStart}
