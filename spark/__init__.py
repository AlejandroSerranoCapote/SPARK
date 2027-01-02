"""
SPARK: Spectroscopy Pump-probe Analysis and Research Kit
Professional Python suite for ultrafast spectroscopy analysis & global fit.
"""

__version__ = "2.1.0"
__author__ = "Alejandro Serrano Capote"

from spark.api import TA, FitAnalysis
from spark.data.dataset import SpectroscopyDataset
from spark.core.ode_compiler import compile_ode_model

__all__ = [
    "TA",
    "FitAnalysis",
    "SpectroscopyDataset",
    "compile_ode_model",
    "__version__",
    "__author__",
]
