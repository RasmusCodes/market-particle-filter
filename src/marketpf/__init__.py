"""Market Particle Filter: nonlinear Bayesian state estimation for financial markets.

The package is organised as

    marketpf.rng          counter-based random numbers shared with the browser engine
    marketpf.core         weights, resampling, the bootstrap particle filter, Kalman-family filters, diagnostics
    marketpf.models       state-space models (linear Gaussian, nonlinear, heavy-tailed, stochastic volatility,
                          jump diffusion, structural credit, liquidity, multi-channel with missing/delayed data)
    marketpf.data         timestamped observation store and real-data connectors
    marketpf.apps         probabilistic fair value and demand-strength nowcasting
    marketpf.experiments  the research questions, each a reproducible experiment with an id
    marketpf.export       standardized JSON/CSV results and the web-terminal bundle

Everything in ``core`` is written from scratch with NumPy; production libraries (statsmodels, filterpy,
particles) are used only in tests and comparison experiments.
"""

__version__ = "1.0.0"
MODEL_VERSION = "mpf-1.0.0"

from marketpf.core.bootstrap import BootstrapFilter, FilterResult  # noqa: E402
from marketpf.core.kalman import KalmanFilter, kalman_filter  # noqa: E402
from marketpf.core.resampling import RESAMPLERS, multinomial, residual, stratified, systematic  # noqa: E402
from marketpf.core.weights import ess, log_normalize  # noqa: E402
from marketpf.rng import CounterRNG  # noqa: E402

__all__ = [
    "__version__", "MODEL_VERSION", "BootstrapFilter", "FilterResult", "KalmanFilter", "kalman_filter",
    "RESAMPLERS", "multinomial", "residual", "stratified", "systematic", "ess", "log_normalize", "CounterRNG",
]
