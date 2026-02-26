"""
=============================================================================
QUANTUM PORTFOLIO OPTIMISATION — Main Entry Point
=============================================================================
Run this file to execute the full end-to-end pipeline:

    python main.py

What happens:
    1. Data is loaded and pre-processed
    2. Classical Markowitz optimisation is performed
    3. Quantum QAOA and VQE optimisation are performed
    4. Results are compared and visualised
    5. All plots are saved to the /output directory

Requirements:  see requirements.txt
=============================================================================
"""

import sys
import os
import time
import warnings
warnings.filterwarnings('ignore')

# ── Make sub-packages importable when running from the project root ─────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from classical.classical_optimizer import (
    portfolio_return, portfolio_volatility,
    maximise_sharpe, minimise_volatility,
    generate_efficient_frontier
)
from quantum.quantum_optimizer import (
    solve_qaoa, solve_vqe,
    build_qaoa_circuit, build_vqe_circuit,
)
from visualization.plots import (
    plot_price_trends, plot_daily_returns,
    plot_correlation_heatmap, plot_return_distribution,
    plot_efficient_frontier, plot_weight_allocation,
    plot_quantum_circuit, plot_measurement_histogram,
    plot_comparison, plot_compute_time,
    plot_bloch_sphere_illustration, plot_dashboard,
    plot_animated_frontier, plot_portfolio_evolution,
    _generate_mock_counts
)

# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

DIVIDER = '─' * 65

def section(n: int, title: str):
    print(f'\n{DIVIDER}')
    print(f'  SECTION {n}: {title.upper()}')
    print(DIVIDER)


def banner():
    print("""
╔══════════════════════════════════════════════════════════════╗
║      QUANTUM PORTFOLIO OPTIMISATION  —  Full Pipeline        ║
║      Classical MVO  ✦  QAOA  ✦  VQE  ✦  Comparison          ║
╚══════════════════════════════════════════════════════════════╝
    """)


# ---------------------------------------------------------------------------
# SECTION 1: DATA LOADING & PRE-PROCESSING
# ---------------------------------------------------------------------------

def load_and_preprocess(csv_path: str):
    """
    Load stocks.csv, pivot to price matrix (Date × Ticker),
    compute daily returns, mean returns and covariance matrix.
    """
    print(f"  Loading data from: {csv_path}")
    df = pd.read_csv(csv_path)

    # ── Convert date column ────────────────────────────────────────────────
    df['Date'] = pd.to_datetime(df['Date'])

    # ── Pivot: rows = dates, columns = tickers, values = Adj Close ─────────
    prices = df.pivot_table(index='Date', columns='Ticker', values='Adj Close')
    prices.sort_index(inplace=True)

    # ── Drop rows where all values are NaN, then forward-fill gaps ─────────
    prices.dropna(how='all', inplace=True)
    prices.ffill(inplace=True)
    prices.bfill(inplace=True)

    # ── Daily returns: r_t = (P_t / P_{t-1}) - 1 ──────────────────────────
    returns = prices.pct_change().dropna()

    tickers = list(prices.columns)
    mean_returns = returns.mean()
    cov_matrix   = returns.cov()

    print(f"  Tickers : {tickers}")
    print(f"  Date range: {prices.index[0].date()}  →  {prices.index[-1].date()}")
    print(f"  Observations (trading days): {len(prices)}")

    return prices, returns, mean_returns, cov_matrix, tickers


# ---------------------------------------------------------------------------
# SECTION 2: CLASSICAL OPTIMISATION
# ---------------------------------------------------------------------------

def run_classical(mean_returns, cov_matrix, tickers):
    """Run Markowitz Mean-Variance Optimisation."""
    print("  Running Max-Sharpe optimisation...")
    sharpe_result = maximise_sharpe(mean_returns.values, cov_matrix)

    print("  Running Min-Volatility optimisation...")
    minvol_result = minimise_volatility(mean_returns.values, cov_matrix)

    print("  Generating efficient frontier (10,000 portfolios)...")
    frontier_df = generate_efficient_frontier(mean_returns, cov_matrix, n_portfolios=10000)

    # Attach tickers to results for display
    sharpe_result['tickers'] = tickers
    minvol_result['tickers'] = tickers

    print(f"\n  ── Max Sharpe Portfolio ──────────────────────────")
    for t, w in zip(tickers, sharpe_result['weights']):
        print(f"     {t:8s}: {w*100:6.2f}%")
    print(f"     Return    : {sharpe_result['return']*100:.2f}%")
    print(f"     Volatility: {sharpe_result['volatility']*100:.2f}%")
    print(f"     Sharpe    : {sharpe_result['sharpe']:.4f}")
    print(f"     Solve time: {sharpe_result['compute_time']*1000:.1f} ms")

    print(f"\n  ── Min Volatility Portfolio ──────────────────────")
    for t, w in zip(tickers, minvol_result['weights']):
        print(f"     {t:8s}: {w*100:6.2f}%")
    print(f"     Return    : {minvol_result['return']*100:.2f}%")
    print(f"     Volatility: {minvol_result['volatility']*100:.2f}%")
    print(f"     Sharpe    : {minvol_result['sharpe']:.4f}")

    return sharpe_result, minvol_result, frontier_df


# ---------------------------------------------------------------------------
# SECTION 3: QUANTUM OPTIMISATION
# ---------------------------------------------------------------------------

def run_quantum(mean_returns, cov_matrix, tickers):
    """Run QAOA and VQE optimisations."""
    mu  = mean_returns.values * 252   # annualised
    cov = cov_matrix.values * 252     # annualised
    budget = max(2, len(tickers) // 2)   # select half the assets

    print(f"  Budget (assets to select): {budget} out of {len(tickers)}")

    print("\n  ── Running QAOA ─────────────────────────────────")
    qaoa_result = solve_qaoa(mu, cov, tickers, q=0.5, budget=budget, reps=2)

    print(f"  Binary selection : {qaoa_result['x_binary']}")
    print(f"  Selected assets  : {[t for t, x in zip(tickers, qaoa_result['x_binary']) if x]}")
    print(f"  Solve time       : {qaoa_result['compute_time']:.3f} s")
    print(f"  Method           : {qaoa_result['method']}")

    print("\n  ── Running VQE ──────────────────────────────────")
    vqe_result = solve_vqe(mu, cov, tickers, q=0.5, budget=budget, reps=2)

    print(f"  Binary selection : {vqe_result['x_binary']}")
    print(f"  Selected assets  : {[t for t, x in zip(tickers, vqe_result['x_binary']) if x]}")
    print(f"  Solve time       : {vqe_result['compute_time']:.3f} s")
    print(f"  Method           : {vqe_result['method']}")

    # Compute finance metrics for quantum portfolios
    for res in [qaoa_result, vqe_result]:
        w = res['weights']
        res['return']     = portfolio_return(w, mean_returns)
        res['volatility'] = portfolio_volatility(w, cov_matrix)
        res['sharpe']     = (res['return'] - 0.02) / res['volatility'] \
                             if res['volatility'] > 0 else 0.0
        res['tickers']    = tickers

    return qaoa_result, vqe_result


# ---------------------------------------------------------------------------
# SECTION 4 & 5: VISUALISATIONS
# ---------------------------------------------------------------------------

def run_visualisations(prices, returns, frontier_df,
                       sharpe_result, minvol_result,
                       qaoa_result, vqe_result, tickers):
    """Generate and save all plots."""

    print("\n  Generating Section 1 plots (data)...")
    plot_price_trends(prices)
    plot_daily_returns(returns)
    plot_correlation_heatmap(returns)
    plot_return_distribution(returns)

    print("  Generating Section 2 plots (classical)...")
    plot_efficient_frontier(frontier_df, sharpe_result, minvol_result, tickers)
    plot_weight_allocation(
        sharpe_result, tickers,
        'Max Sharpe Portfolio — Weight Allocation',
        '05b_sharpe_weights.png'
    )
    plot_weight_allocation(
        minvol_result, tickers,
        'Min Volatility Portfolio — Weight Allocation',
        '05c_minvol_weights.png'
    )

    print("  Generating Section 3 plots (quantum)...")
    # QAOA circuit
    qaoa_circuit = build_qaoa_circuit(len(tickers), reps=2)
    plot_quantum_circuit(qaoa_circuit, 'QAOA Circuit', '06a_qaoa_circuit.png')

    # VQE circuit
    vqe_circuit = build_vqe_circuit(len(tickers), reps=2)
    plot_quantum_circuit(vqe_circuit, 'VQE Ansatz Circuit (RealAmplitudes)', '06b_vqe_circuit.png')

    # Measurement histogram
    counts = _generate_mock_counts(len(tickers), budget=max(2, len(tickers) // 2))
    plot_measurement_histogram(counts, 'QAOA Measurement Results (Simulated)', '07_qaoa_histogram.png')

    # Bloch sphere
    plot_bloch_sphere_illustration()

    print("  Generating Section 4 plots (comparison)...")
    plot_comparison(sharpe_result, minvol_result, qaoa_result, vqe_result, tickers)
    plot_compute_time(
        sharpe_result['compute_time'],
        qaoa_result['compute_time'],
        vqe_result['compute_time']
    )

    print("  Generating Section 6 dashboard...")
    plot_dashboard(prices, returns, frontier_df,
                   sharpe_result, qaoa_result, vqe_result, tickers)

    print("  Generating Section 11 animations...")
    plot_animated_frontier(frontier_df, sharpe_result)
    plot_portfolio_evolution(
        returns,
        sharpe_result['weights'],
        qaoa_result['weights'],
        vqe_result['weights']
    )


# ---------------------------------------------------------------------------
# SECTION 4: COMPARISON TABLE
# ---------------------------------------------------------------------------

def print_comparison_table(sharpe_result, minvol_result, qaoa_result, vqe_result, tickers):
    """Print a formatted comparison table to the console."""
    print(f"\n{'Method':<22} {'Return':>10} {'Volatility':>12} {'Sharpe':>10} {'Time (s)':>10}")
    print('─' * 68)
    for lbl, res in [('Classical Max Sharpe', sharpe_result),
                     ('Classical Min Vol',    minvol_result),
                     ('Quantum QAOA',         qaoa_result),
                     ('Quantum VQE',          vqe_result)]:
        print(f"  {lbl:<20} {res.get('return', 0)*100:>9.2f}%"
              f"  {res.get('volatility', 0)*100:>9.2f}%"
              f"  {res.get('sharpe', 0):>10.4f}"
              f"  {res.get('compute_time', 0):>9.4f}s")
    print()

    print(f"  {'Ticker':<10}", end='')
    for lbl in ['Max Sharpe', 'Min Vol', 'QAOA', 'VQE']:
        print(f"  {lbl:>12}", end='')
    print()
    print('─' * 60)
    for i, t in enumerate(tickers):
        print(f"  {t:<10}", end='')
        for res in [sharpe_result, minvol_result, qaoa_result, vqe_result]:
            print(f"  {res['weights'][i]*100:>11.1f}%", end='')
        print()


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    banner()

    # ── Paths ────────────────────────────────────────────────────────────
    data_path = os.path.join(PROJECT_ROOT, 'data', 'stocks.csv')
    if not os.path.exists(data_path):
        # Try current working directory
        data_path = 'stocks.csv'
    if not os.path.exists(data_path):
        print(f"\n  ERROR: stocks.csv not found at {data_path}")
        print("  Please place your stocks.csv file in the data/ folder.")
        print("  You can generate a sample file by running:")
        print("      python data/generate_sample_data.py")
        sys.exit(1)

    # ── Section 1 ────────────────────────────────────────────────────────
    section(1, 'Data Loading & Pre-processing')
    prices, returns, mean_returns, cov_matrix, tickers = load_and_preprocess(data_path)

    # ── Section 2 ────────────────────────────────────────────────────────
    section(2, 'Classical Markowitz Optimisation')
    sharpe_result, minvol_result, frontier_df = run_classical(
        mean_returns, cov_matrix, tickers
    )

    # ── Section 3 ────────────────────────────────────────────────────────
    section(3, 'Quantum Portfolio Optimisation (QAOA + VQE)')
    qaoa_result, vqe_result = run_quantum(mean_returns, cov_matrix, tickers)

    # ── Sections 4-6 ─────────────────────────────────────────────────────
    section(4, 'Classical vs Quantum Comparison')
    print_comparison_table(
        sharpe_result, minvol_result, qaoa_result, vqe_result, tickers
    )

    section(5, 'Generating All Visualisations')
    run_visualisations(
        prices, returns, frontier_df,
        sharpe_result, minvol_result,
        qaoa_result, vqe_result, tickers
    )

    # ── Final Summary ─────────────────────────────────────────────────────
    output_dir = os.path.join(PROJECT_ROOT, 'output')
    print(f'\n{DIVIDER}')
    print('  ✅  PIPELINE COMPLETE')
    print(f'  All plots saved to: {output_dir}/')
    print(DIVIDER)
    saved_files = [f for f in os.listdir(output_dir) if f.endswith(('.png', '.gif'))]
    for f in sorted(saved_files):
        print(f'    📊  {f}')
    print()


if __name__ == '__main__':
    main()
