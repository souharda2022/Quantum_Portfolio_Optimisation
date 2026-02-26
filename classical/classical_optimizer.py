"""
=============================================================================
CLASSICAL PORTFOLIO OPTIMIZATION — Markowitz Mean-Variance Optimization
=============================================================================
This module implements Harry Markowitz's Modern Portfolio Theory (1952).

Key idea: Diversify holdings to maximize return for a given level of risk,
or equivalently, minimize risk for a given level of return.

Mathematical formulation:
    Maximize:  Sharpe Ratio = (Rp - Rf) / σp
    Subject to: Σwi = 1,  wi >= 0

Where:
    Rp  = Expected portfolio return  = w^T · μ
    σp  = Portfolio std deviation     = sqrt(w^T · Σ · w)
    Rf  = Risk-free rate (e.g. 0.02)
    w   = Weight vector
    μ   = Mean returns vector
    Σ   = Covariance matrix of returns
=============================================================================
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import time


# ---------------------------------------------------------------------------
# CORE PORTFOLIO MATH
# ---------------------------------------------------------------------------

def portfolio_return(weights: np.ndarray, mean_returns: np.ndarray) -> float:
    """
    Compute annualised expected portfolio return.
    E[Rp] = w^T · μ  (scaled to annual: ×252 trading days)
    """
    return np.dot(weights, mean_returns) * 252


def portfolio_volatility(weights: np.ndarray, cov_matrix: pd.DataFrame) -> float:
    """
    Compute annualised portfolio standard deviation (risk).
    σp = sqrt(w^T · Σ · w)  (scaled to annual: ×sqrt(252))
    """
    return np.sqrt(np.dot(weights.T, np.dot(cov_matrix * 252, weights)))


def sharpe_ratio(weights: np.ndarray,
                 mean_returns: np.ndarray,
                 cov_matrix: pd.DataFrame,
                 risk_free_rate: float = 0.02) -> float:
    """
    Sharpe Ratio measures risk-adjusted return.
    SR = (Rp - Rf) / σp

    A higher Sharpe ratio means better return per unit of risk.
    We return the *negative* because scipy minimises (we want to maximise).
    """
    ret = portfolio_return(weights, mean_returns)
    vol = portfolio_volatility(weights, cov_matrix)
    return -(ret - risk_free_rate) / vol  # negative for minimisation


# ---------------------------------------------------------------------------
# OPTIMISATION ROUTINES
# ---------------------------------------------------------------------------

def _base_constraints_bounds(n_assets: int):
    """
    Returns standard constraints (weights sum to 1) and
    bounds (each weight between 0 and 1, i.e. long-only).
    """
    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
    bounds = tuple((0.0, 1.0) for _ in range(n_assets))
    return constraints, bounds


def maximise_sharpe(mean_returns: np.ndarray,
                    cov_matrix: pd.DataFrame,
                    risk_free_rate: float = 0.02) -> dict:
    """
    Find the portfolio weights that maximise the Sharpe ratio.

    Uses Sequential Least Squares Programming (SLSQP) which handles
    equality constraints efficiently.
    """
    n = len(mean_returns)
    constraints, bounds = _base_constraints_bounds(n)
    # Equal-weight initialisation
    w0 = np.ones(n) / n

    start = time.time()
    result = minimize(
        fun=sharpe_ratio,
        x0=w0,
        args=(mean_returns, cov_matrix, risk_free_rate),
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'maxiter': 1000, 'ftol': 1e-12}
    )
    elapsed = time.time() - start

    w_opt = result.x
    return {
        'weights':       w_opt,
        'return':        portfolio_return(w_opt, mean_returns),
        'volatility':    portfolio_volatility(w_opt, cov_matrix),
        'sharpe':        -result.fun,   # undo the negation
        'success':       result.success,
        'compute_time':  elapsed,
        'method':        'Max Sharpe (SLSQP)'
    }


def minimise_volatility(mean_returns: np.ndarray,
                        cov_matrix: pd.DataFrame) -> dict:
    """
    Find the portfolio weights that minimise portfolio variance.
    This is the leftmost point of the efficient frontier.
    """
    n = len(mean_returns)
    constraints, bounds = _base_constraints_bounds(n)
    w0 = np.ones(n) / n

    start = time.time()
    result = minimize(
        fun=portfolio_volatility,
        x0=w0,
        args=(cov_matrix,),
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'maxiter': 1000, 'ftol': 1e-12}
    )
    elapsed = time.time() - start

    w_opt = result.x
    return {
        'weights':      w_opt,
        'return':       portfolio_return(w_opt, mean_returns),
        'volatility':   portfolio_volatility(w_opt, cov_matrix),
        'sharpe':       (portfolio_return(w_opt, mean_returns) - 0.02) /
                        portfolio_volatility(w_opt, cov_matrix),
        'success':      result.success,
        'compute_time': elapsed,
        'method':       'Min Volatility (SLSQP)'
    }


# ---------------------------------------------------------------------------
# EFFICIENT FRONTIER
# ---------------------------------------------------------------------------

def generate_efficient_frontier(mean_returns: np.ndarray,
                                cov_matrix: pd.DataFrame,
                                n_portfolios: int = 10000) -> pd.DataFrame:
    """
    Monte Carlo simulation of random portfolios to trace the efficient frontier.
    Each portfolio is a random convex combination of asset weights.

    Returns a DataFrame with columns: return, volatility, sharpe, w_TICKER...
    """
    n = len(mean_returns)
    results = []
    np.random.seed(42)

    for _ in range(n_portfolios):
        w = np.random.dirichlet(np.ones(n))  # random weights summing to 1
        r = portfolio_return(w, mean_returns)
        v = portfolio_volatility(w, cov_matrix)
        s = (r - 0.02) / v
        results.append([r, v, s] + list(w))

    cols = ['return', 'volatility', 'sharpe'] + \
           [f'w_{t}' for t in mean_returns.index]
    return pd.DataFrame(results, columns=cols)
