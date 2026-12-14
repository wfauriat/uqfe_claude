"""Surrogate models: GP, PCE, baselines, field surrogate, validation."""

from uqkit.surrogates.field import FieldSurrogate
from uqkit.surrogates.gp import GaussianProcess
from uqkit.surrogates.linear import LinearRegression, MeanPredictor
from uqkit.surrogates.pce import PolynomialChaos, uniform_to_germ
from uqkit.surrogates.validation import (
    coverage,
    cross_validate,
    cross_validate_field,
    learning_curve,
    q2,
    rmse,
    standardised_residuals,
)

__all__ = [
    "FieldSurrogate",
    "GaussianProcess",
    "LinearRegression",
    "MeanPredictor",
    "PolynomialChaos",
    "uniform_to_germ",
    "coverage",
    "cross_validate",
    "cross_validate_field",
    "learning_curve",
    "q2",
    "rmse",
    "standardised_residuals",
]
