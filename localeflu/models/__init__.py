"""Available models. To add one, write a class with `forecast(snapshot, location, horizons)` returning an array of
shape (horizons, 23 quantiles) in weekly admissions, and list it here."""
from .average import Average
from .er_network import ErNetwork
from .flat import Flat
from .network import Network
from .quantile_trees import QuantileTrees
from .ridge_growth import RidgeGrowth
from .shared_start import SharedStart
from .state_sum import StateSum
from .trees import TreeGrowth

MODELS = {"ridge_growth": RidgeGrowth, "shared_start": SharedStart, "trees": TreeGrowth, "average": Average,
          "quantile_trees": QuantileTrees, "flat": Flat, "network": Network, "er_network": ErNetwork, "state_sum": StateSum}
