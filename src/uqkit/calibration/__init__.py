"""Bayesian calibration engines: likelihood, Laplace, MCMC, SMC, diagnostics, coverage."""

from .coverage import empirical_coverage
from .diagnostics import effective_sample_size, mcse_mean, split_rhat, summary
from .laplace import LaplaceResult, find_map, laplace_approximation
from .likelihood import GaussianLikelihood, LogPosterior, normal_prior, uniform_prior
from .mcmc import MCMCResult, adaptive_metropolis, ensemble_sampler
from .smc import SMCResult, smc_sampler

__all__ = [
    "GaussianLikelihood",
    "LogPosterior",
    "LaplaceResult",
    "MCMCResult",
    "SMCResult",
    "adaptive_metropolis",
    "effective_sample_size",
    "empirical_coverage",
    "ensemble_sampler",
    "find_map",
    "laplace_approximation",
    "mcse_mean",
    "normal_prior",
    "smc_sampler",
    "split_rhat",
    "summary",
    "uniform_prior",
]
