"""QuantLab 1 Python interface."""
from core.indicators._engine import engine
from . import stats
from .lab import Lab
from .data import demo, normalize
from .depth import Book, profile, trades
from .research import Costs, Report, monte_carlo, bootstrap, block_bootstrap, permutation, replay, sizing, statistics
from .studies import condition, catalog

__version__ = "1.6.0"
