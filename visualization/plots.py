"""
=============================================================================
VISUALISATION MODULE
=============================================================================
All plotting functions for the Quantum Portfolio Optimisation project.
Uses Matplotlib, Seaborn, and (optionally) Plotly for animated charts.
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')   # non-interactive backend — safe for all environments
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.animation as animation
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

# ── Global style ────────────────────────────────────────────────────────────
sns.set_theme(style='darkgrid', palette='muted')
COLORS = plt.cm.tab10.colors
OUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'output')
os.makedirs(OUT_DIR, exist_ok=True)


def _save(fig, name: str):
    """Save figure to output folder and close it."""
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✔  Saved: {path}")
    return path


# ---------------------------------------------------------------------------
# SECTION 1: DATA VISUALISATIONS
# ---------------------------------------------------------------------------

def plot_price_trends(prices: pd.DataFrame) -> str:
    """Plot normalised price trends (base 100) for each stock."""
    normalised = prices / prices.iloc[0] * 100
    fig, ax = plt.subplots(figsize=(13, 6))
    for i, col in enumerate(normalised.columns):
        ax.plot(normalised.index, normalised[col],
                label=col, linewidth=1.8, color=COLORS[i % 10])
    ax.set_title('Stock Price Trends (Normalised, Base = 100)', fontsize=15, fontweight='bold')
    ax.set_xlabel('Date')
    ax.set_ylabel('Normalised Price')
    ax.legend(loc='upper left')
    ax.axhline(100, color='gray', linestyle='--', linewidth=0.8)
    return _save(fig, '01_price_trends.png')


def plot_daily_returns(returns: pd.DataFrame) -> str:
    """Plot daily returns as a line plot."""
    fig, axes = plt.subplots(len(returns.columns), 1,
                             figsize=(13, 2.5 * len(returns.columns)),
                             sharex=True)
    for ax, col, color in zip(axes, returns.columns, COLORS):
        ax.plot(returns.index, returns[col], linewidth=0.7, color=color, alpha=0.8)
        ax.axhline(0, color='black', linewidth=0.5)
        ax.set_ylabel(col, fontsize=9)
        ax.fill_between(returns.index, returns[col], 0,
                        where=returns[col] >= 0, color='green', alpha=0.15)
        ax.fill_between(returns.index, returns[col], 0,
                        where=returns[col] < 0, color='red', alpha=0.15)
    fig.suptitle('Daily Returns by Stock', fontsize=14, fontweight='bold')
    axes[-1].set_xlabel('Date')
    plt.tight_layout()
    return _save(fig, '02_daily_returns.png')


def plot_correlation_heatmap(returns: pd.DataFrame) -> str:
    """Plot a correlation heatmap of stock returns."""
    corr = returns.corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, annot=True, fmt='.2f', cmap='RdYlGn',
        center=0, vmin=-1, vmax=1,
        mask=mask, square=True, linewidths=0.5, ax=ax,
        cbar_kws={'shrink': 0.8}
    )
    ax.set_title('Return Correlation Heatmap', fontsize=14, fontweight='bold')
    plt.tight_layout()
    return _save(fig, '03_correlation_heatmap.png')


def plot_return_distribution(returns: pd.DataFrame) -> str:
    """KDE + histogram of daily returns for each stock."""
    n = len(returns.columns)
    ncols = min(n, 3)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = np.array(axes).flatten()
    for ax, col, color in zip(axes, returns.columns, COLORS):
        returns[col].hist(bins=60, ax=ax, color=color, alpha=0.6,
                          density=True, edgecolor='white')
        returns[col].plot.kde(ax=ax, color='black', linewidth=1.5)
        ax.set_title(col, fontsize=11)
        ax.set_xlabel('Daily Return')
        ax.axvline(returns[col].mean(), color='red', linestyle='--',
                   linewidth=1, label=f'Mean: {returns[col].mean():.4f}')
        ax.legend(fontsize=8)
    for ax in axes[n:]:
        ax.set_visible(False)
    fig.suptitle('Daily Return Distributions', fontsize=14, fontweight='bold')
    plt.tight_layout()
    return _save(fig, '04_return_distributions.png')


# ---------------------------------------------------------------------------
# SECTION 2: CLASSICAL OPTIMISATION VISUALISATIONS
# ---------------------------------------------------------------------------

def plot_efficient_frontier(frontier_df: pd.DataFrame,
                             sharpe_result: dict,
                             minvol_result: dict,
                             tickers: list) -> str:
    """
    Plot the efficient frontier with optimal portfolio markers.
    The colour of each point represents its Sharpe ratio.
    """
    fig, ax = plt.subplots(figsize=(11, 7))

    sc = ax.scatter(
        frontier_df['volatility'] * 100,
        frontier_df['return'] * 100,
        c=frontier_df['sharpe'],
        cmap='viridis', alpha=0.5, s=8, zorder=1
    )
    cbar = fig.colorbar(sc, ax=ax, shrink=0.8)
    cbar.set_label('Sharpe Ratio', fontsize=10)

    # Max Sharpe portfolio
    ax.scatter(
        sharpe_result['volatility'] * 100,
        sharpe_result['return'] * 100,
        color='red', s=220, marker='*', zorder=5,
        label=f"Max Sharpe ({sharpe_result['sharpe']:.2f})"
    )

    # Min Volatility portfolio
    ax.scatter(
        minvol_result['volatility'] * 100,
        minvol_result['return'] * 100,
        color='blue', s=180, marker='D', zorder=5,
        label=f"Min Volatility ({minvol_result['volatility']*100:.1f}%)"
    )

    ax.set_xlabel('Annual Volatility (%)', fontsize=12)
    ax.set_ylabel('Annual Return (%)', fontsize=12)
    ax.set_title('Efficient Frontier — Markowitz Mean-Variance Optimisation',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    return _save(fig, '05_efficient_frontier.png')


def plot_weight_allocation(result: dict, tickers: list, title: str, filename: str) -> str:
    """Bar chart of portfolio weight allocation."""
    weights = result['weights']
    colors = [COLORS[i % 10] for i in range(len(tickers))]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(tickers, weights * 100, color=colors, edgecolor='black', linewidth=0.6)
    for bar, w in zip(bars, weights):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f'{w * 100:.1f}%', ha='center', va='bottom', fontsize=10)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xlabel('Ticker')
    ax.set_ylabel('Allocation (%)')
    ax.set_ylim(0, max(weights * 100) + 10)
    ax.axhline(100 / len(tickers), color='gray', linestyle='--',
               linewidth=1, label='Equal weight')
    ax.legend()
    plt.tight_layout()
    return _save(fig, filename)


# ---------------------------------------------------------------------------
# SECTION 3 & 4: QUANTUM + COMPARISON
# ---------------------------------------------------------------------------

def plot_quantum_circuit(circuit, title: str = 'Quantum Circuit', filename: str = '06_quantum_circuit.png') -> str:
    """Draw and save a Qiskit quantum circuit diagram."""
    if circuit is None:
        return _plot_circuit_placeholder(title, filename)
    try:
        fig = circuit.draw(output='mpl', style={'backgroundcolor': '#f8f8f8'})
        fig.suptitle(title, fontsize=12, fontweight='bold')
        return _save(fig, filename)
    except Exception as e:
        print(f"  [circuit.draw] {e} — using placeholder")
        return _plot_circuit_placeholder(title, filename)


def _plot_circuit_placeholder(title, filename):
    """Artistic circuit diagram when Qiskit draw is unavailable."""
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.5, 4.5)
    ax.set_facecolor('#1a1a2e')
    fig.patch.set_facecolor('#1a1a2e')

    qubits = ['q₀ (AAPL)', 'q₁ (MSFT)', 'q₂ (GOOGL)', 'q₃ (AMZN)', 'q₄ (TSLA)']
    gate_colors = {'H': '#e94560', 'Rz': '#0f3460', 'Rx': '#533483',
                   'CNOT': '#e94560', 'M': '#16213e'}

    for i, q in enumerate(qubits):
        ax.axhline(i, xmin=0.05, xmax=0.95, color='cyan', linewidth=1.5, alpha=0.6)
        ax.text(-0.1, i, q, color='white', fontsize=9, va='center', ha='right')

    # Draw representative gates
    gate_positions = [
        (1.0, list(range(5)), 'H'),
        (2.5, list(range(5)), 'Rz(γ₁)'),
        (4.0, list(range(5)), 'Rx(β₁)'),
        (5.5, list(range(5)), 'Rz(γ₂)'),
        (7.0, list(range(5)), 'Rx(β₂)'),
        (8.5, list(range(5)), 'M'),
    ]
    for x, qbs, name in gate_positions:
        col = '#e94560' if name in ('H', 'M') else ('#0f3460' if 'Rz' in name else '#533483')
        for qi in qbs:
            rect = plt.Rectangle((x - 0.25, qi - 0.3), 0.5, 0.6,
                                  color=col, zorder=3, alpha=0.9)
            ax.add_patch(rect)
            ax.text(x, qi, name, color='white', fontsize=7,
                    ha='center', va='center', zorder=4)

    # CNOT connections
    for qi in range(4):
        ax.annotate('', xy=(3.2, qi + 1), xytext=(3.2, qi),
                    arrowprops=dict(arrowstyle='->', color='yellow', lw=1.5))

    ax.set_title(title, color='white', fontsize=13, fontweight='bold', pad=10)
    ax.axis('off')
    return _save(fig, filename)


def plot_measurement_histogram(counts: dict, title: str = 'Quantum Measurement Results',
                                filename: str = '07_quantum_histogram.png') -> str:
    """Bar chart of quantum measurement counts."""
    if not counts:
        counts = _generate_mock_counts(5)

    sorted_counts = dict(sorted(counts.items(), key=lambda x: -x[1])[:20])
    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(range(len(sorted_counts)),
                  list(sorted_counts.values()),
                  color=COLORS[:len(sorted_counts)],
                  edgecolor='black', linewidth=0.5)
    ax.set_xticks(range(len(sorted_counts)))
    ax.set_xticklabels(list(sorted_counts.keys()), rotation=45, ha='right', fontsize=8)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xlabel('Bitstring (Asset Selection)')
    ax.set_ylabel('Counts')
    plt.tight_layout()
    return _save(fig, filename)


def _generate_mock_counts(n_qubits, budget=2, shots=1024):
    """Generate mock measurement counts for illustration when Qiskit is unavailable."""
    from itertools import combinations
    import random
    random.seed(42)
    combos = list(combinations(range(n_qubits), budget))
    counts = {}
    for combo in combos:
        bits = ['0'] * n_qubits
        for i in combo:
            bits[i] = '1'
        key = ''.join(reversed(bits))
        counts[key] = random.randint(10, 200)
    # Normalise to shots
    total = sum(counts.values())
    counts = {k: int(v / total * shots) for k, v in counts.items()}
    return counts


def plot_comparison(classical_sharpe: dict,
                    classical_minvol: dict,
                    qaoa_result: dict,
                    vqe_result: dict,
                    tickers: list) -> str:
    """
    Side-by-side comparison: weights, risk, return, Sharpe, and time.
    """
    from classical.classical_optimizer import portfolio_return, portfolio_volatility
    import pandas as pd

    labels = ['Max Sharpe', 'Min Vol', 'QAOA', 'VQE']
    results = [classical_sharpe, classical_minvol, qaoa_result, vqe_result]
    colors = ['#2196F3', '#4CAF50', '#FF5722', '#9C27B0']

    fig = plt.figure(figsize=(16, 12))
    fig.suptitle('Classical vs Quantum Portfolio Optimisation — Comparison',
                 fontsize=15, fontweight='bold', y=0.98)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

    # ── (A) Weight allocation comparison ──────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :])
    x = np.arange(len(tickers))
    width = 0.2
    for idx, (lbl, res, col) in enumerate(zip(labels, results, colors)):
        ax1.bar(x + idx * width, res['weights'] * 100,
                width=width, label=lbl, color=col, alpha=0.85, edgecolor='black', linewidth=0.4)
    ax1.set_xticks(x + 1.5 * width)
    ax1.set_xticklabels(tickers, fontsize=10)
    ax1.set_ylabel('Allocation (%)')
    ax1.set_title('Weight Allocation Comparison')
    ax1.legend(loc='upper right', fontsize=9)
    ax1.axhline(100 / len(tickers), color='gray', linestyle='--', linewidth=0.8)

    # ── (B) Risk vs Return ─────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1, 0])
    for lbl, res, col in zip(labels, results, colors):
        ax2.scatter(res.get('volatility', 0) * 100,
                    res.get('return', 0) * 100,
                    color=col, s=200, label=lbl, zorder=5, edgecolors='black')
    ax2.set_xlabel('Annual Volatility (%)')
    ax2.set_ylabel('Annual Return (%)')
    ax2.set_title('Risk vs Return')
    ax2.legend(fontsize=9)

    # ── (C) Sharpe Ratio comparison ────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 1])
    sharpe_vals = [r.get('sharpe', 0) for r in results]
    bars = ax3.bar(labels, sharpe_vals, color=colors, edgecolor='black', linewidth=0.5)
    for bar, val in zip(bars, sharpe_vals):
        ax3.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.01,
                 f'{val:.2f}', ha='center', fontsize=10, fontweight='bold')
    ax3.set_title('Sharpe Ratio Comparison')
    ax3.set_ylabel('Sharpe Ratio')

    return _save(fig, '08_classical_vs_quantum.png')


def plot_compute_time(classical_time: float, qaoa_time: float, vqe_time: float) -> str:
    """Log-scale bar chart of computation times."""
    methods = ['Classical\n(SLSQP)', 'Quantum\n(QAOA)', 'Quantum\n(VQE)']
    times = [classical_time, qaoa_time, vqe_time]
    colors = ['#2196F3', '#FF5722', '#9C27B0']

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(methods, times, color=colors, edgecolor='black', linewidth=0.5, width=0.5)
    for bar, t in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() * 1.05,
                f'{t:.3f}s', ha='center', fontsize=10)
    ax.set_title('Computation Time Comparison', fontsize=13, fontweight='bold')
    ax.set_ylabel('Time (seconds, log scale)')
    ax.set_yscale('log')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.3f}s'))
    return _save(fig, '09_compute_time.png')


# ---------------------------------------------------------------------------
# SECTION 5: QUANTUM STATE VISUALISATION
# ---------------------------------------------------------------------------

def plot_bloch_sphere_illustration() -> str:
    """
    Artistic Bloch sphere illustration showing qubit superposition.
    (Full 3D Bloch sphere without qiskit.visualization dependency)
    """
    from mpl_toolkits.mplot3d import Axes3D

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Draw sphere
    u = np.linspace(0, 2 * np.pi, 50)
    v = np.linspace(0, np.pi, 50)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones(np.size(u)), np.cos(v))
    ax.plot_surface(x, y, z, color='lightblue', alpha=0.15)
    ax.plot_wireframe(x, y, z, color='gray', alpha=0.08, linewidth=0.3)

    # Axes
    ax.quiver(0, 0, 0, 1.4, 0, 0, color='gray', linewidth=1, alpha=0.5)
    ax.quiver(0, 0, 0, 0, 1.4, 0, color='gray', linewidth=1, alpha=0.5)
    ax.quiver(0, 0, 0, 0, 0, 1.4, color='black', linewidth=2)
    ax.text(0, 0, 1.6, '|0⟩', fontsize=12, ha='center', fontweight='bold')
    ax.text(0, 0, -1.6, '|1⟩', fontsize=12, ha='center', fontweight='bold')

    # Superposition state
    theta, phi = np.pi / 3, np.pi / 4
    sx = np.sin(theta) * np.cos(phi)
    sy = np.sin(theta) * np.sin(phi)
    sz = np.cos(theta)
    ax.quiver(0, 0, 0, sx, sy, sz, color='red', linewidth=3, label='|ψ⟩ superposition')

    ax.set_title('Bloch Sphere — Qubit Superposition State', fontsize=13, fontweight='bold')
    ax.legend(loc='upper left')
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    return _save(fig, '10_bloch_sphere.png')


# ---------------------------------------------------------------------------
# SECTION 6: DASHBOARD
# ---------------------------------------------------------------------------

def plot_dashboard(prices: pd.DataFrame,
                   returns: pd.DataFrame,
                   frontier_df: pd.DataFrame,
                   classical_result: dict,
                   qaoa_result: dict,
                   vqe_result: dict,
                   tickers: list) -> str:
    """
    All-in-one dashboard figure combining key visualisations.
    """
    fig = plt.figure(figsize=(20, 16))
    fig.suptitle('Quantum Portfolio Optimisation — Dashboard',
                 fontsize=18, fontweight='bold', y=0.99)
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

    # ── (1) Price trends ──────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :2])
    norm = prices / prices.iloc[0] * 100
    for i, col in enumerate(norm.columns):
        ax1.plot(norm.index, norm[col], label=col, linewidth=1.5, color=COLORS[i])
    ax1.set_title('Normalised Price Trends (Base 100)')
    ax1.legend(fontsize=8, loc='upper left')
    ax1.set_xlabel('Date'); ax1.set_ylabel('Normalised Price')

    # ── (2) Correlation heatmap ───────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    sns.heatmap(returns.corr(), annot=True, fmt='.2f', cmap='coolwarm',
                center=0, ax=ax2, cbar=False, linewidths=0.3, annot_kws={'size': 7})
    ax2.set_title('Correlation')

    # ── (3) Efficient frontier ────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, :2])
    sc = ax3.scatter(frontier_df['volatility'] * 100,
                     frontier_df['return'] * 100,
                     c=frontier_df['sharpe'], cmap='viridis', alpha=0.4, s=5)
    ax3.scatter(classical_result['volatility'] * 100, classical_result['return'] * 100,
                color='red', s=200, marker='*', zorder=5, label='Max Sharpe')
    ax3.set_title('Efficient Frontier')
    ax3.set_xlabel('Volatility (%)'); ax3.set_ylabel('Return (%)')
    ax3.legend(fontsize=8)

    # ── (4) Weight comparison bar ─────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 2])
    x = np.arange(len(tickers))
    w = 0.25
    ax4.bar(x - w, classical_result['weights'] * 100, w, label='Classical', color='#2196F3', alpha=0.85)
    ax4.bar(x,     qaoa_result['weights'] * 100,      w, label='QAOA',      color='#FF5722', alpha=0.85)
    ax4.bar(x + w, vqe_result['weights'] * 100,       w, label='VQE',       color='#9C27B0', alpha=0.85)
    ax4.set_xticks(x); ax4.set_xticklabels(tickers, fontsize=8)
    ax4.set_title('Allocation Comparison')
    ax4.set_ylabel('%'); ax4.legend(fontsize=7)

    # ── (5) Risk vs Return scatter ─────────────────────────────────────────
    ax5 = fig.add_subplot(gs[2, 0])
    for lbl, res, col in [('Classical', classical_result, 'blue'),
                           ('QAOA',     qaoa_result,      'orange'),
                           ('VQE',      vqe_result,       'purple')]:
        ax5.scatter(res.get('volatility', 0) * 100,
                    res.get('return', 0) * 100,
                    color=col, s=150, label=lbl, zorder=5, edgecolors='black')
    ax5.set_title('Risk vs Return'); ax5.set_xlabel('Vol (%)'); ax5.set_ylabel('Return (%)')
    ax5.legend(fontsize=8)

    # ── (6) Sharpe bars ────────────────────────────────────────────────────
    ax6 = fig.add_subplot(gs[2, 1])
    labels = ['Classical', 'QAOA', 'VQE']
    sharpes = [classical_result.get('sharpe', 0),
               qaoa_result.get('sharpe', 0),
               vqe_result.get('sharpe', 0)]
    ax6.bar(labels, sharpes, color=['blue', 'orange', 'purple'], edgecolor='black')
    ax6.set_title('Sharpe Ratio'); ax6.set_ylabel('Sharpe Ratio')

    # ── (7) Returns distribution ───────────────────────────────────────────
    ax7 = fig.add_subplot(gs[2, 2])
    for i, col in enumerate(returns.columns):
        returns[col].plot.kde(ax=ax7, label=col, color=COLORS[i], linewidth=1.5)
    ax7.set_title('Return Distributions (KDE)')
    ax7.set_xlabel('Daily Return'); ax7.legend(fontsize=7)
    ax7.axvline(0, color='black', linewidth=0.7, linestyle='--')

    return _save(fig, '11_dashboard.png')


# ---------------------------------------------------------------------------
# SECTION 11: ANIMATED VISUALISATION (Bonus)
# ---------------------------------------------------------------------------

def plot_animated_frontier(frontier_df: pd.DataFrame,
                            classical_result: dict,
                            filename: str = '12_animated_frontier.gif') -> str:
    """
    Animated GIF showing the efficient frontier being revealed point by point,
    ending with the optimal portfolio marker appearing.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_facecolor('#1a1a2e')
    fig.patch.set_facecolor('#1a1a2e')

    vols = frontier_df['volatility'].values * 100
    rets = frontier_df['return'].values * 100
    sharpes = frontier_df['sharpe'].values

    n_frames = 80
    step = max(1, len(vols) // n_frames)

    scat = ax.scatter([], [], c=[], cmap='plasma', s=4, vmin=sharpes.min(), vmax=sharpes.max())
    opt_pt, = ax.plot([], [], 'r*', markersize=20, label='Optimal Portfolio', zorder=10)

    ax.set_xlim(vols.min() - 2, vols.max() + 2)
    ax.set_ylim(rets.min() - 2, rets.max() + 5)
    ax.set_xlabel('Annual Volatility (%)', color='white')
    ax.set_ylabel('Annual Return (%)', color='white')
    ax.set_title('Efficient Frontier — Building in Real Time',
                 color='white', fontsize=12, fontweight='bold')
    ax.tick_params(colors='white')
    ax.legend(facecolor='#1a1a2e', labelcolor='white')

    def init():
        scat.set_offsets(np.empty((0, 2)))
        scat.set_array(np.array([]))
        opt_pt.set_data([], [])
        return scat, opt_pt

    def animate(frame):
        idx = min(frame * step + step, len(vols))
        offsets = np.column_stack([vols[:idx], rets[:idx]])
        scat.set_offsets(offsets)
        scat.set_array(sharpes[:idx])
        if frame == n_frames - 1:
            opt_pt.set_data([classical_result['volatility'] * 100],
                            [classical_result['return'] * 100])
        return scat, opt_pt

    ani = animation.FuncAnimation(
        fig, animate, init_func=init,
        frames=n_frames, interval=60, blit=True
    )

    path = os.path.join(OUT_DIR, filename)
    try:
        ani.save(path, writer='pillow', fps=20)
        print(f"  ✔  Saved animated: {path}")
    except Exception as e:
        print(f"  [animation] Could not save GIF: {e}")
        path = _save(fig, '12_frontier_static.png')
    plt.close(fig)
    return path


def plot_portfolio_evolution(returns: pd.DataFrame,
                              classical_weights: np.ndarray,
                              qaoa_weights: np.ndarray,
                              vqe_weights: np.ndarray) -> str:
    """
    Animated rolling portfolio value evolution showing classical vs quantum strategies.
    Saved as a static multi-line chart if animation writer is unavailable.
    """
    # Compute portfolio daily returns
    port_classical = (returns * classical_weights).sum(axis=1)
    port_qaoa      = (returns * qaoa_weights).sum(axis=1)
    port_vqe       = (returns * vqe_weights).sum(axis=1)

    cumulative_c = (1 + port_classical).cumprod()
    cumulative_q = (1 + port_qaoa).cumprod()
    cumulative_v = (1 + port_vqe).cumprod()

    fig, ax = plt.subplots(figsize=(13, 6))
    ax.plot(cumulative_c.index, cumulative_c.values,
            label='Classical (Max Sharpe)', color='#2196F3', linewidth=2)
    ax.plot(cumulative_q.index, cumulative_q.values,
            label='QAOA Portfolio', color='#FF5722', linewidth=2, linestyle='--')
    ax.plot(cumulative_v.index, cumulative_v.values,
            label='VQE Portfolio', color='#9C27B0', linewidth=2, linestyle=':')
    ax.axhline(1, color='gray', linewidth=0.8, linestyle='--', label='Initial Value')
    ax.fill_between(cumulative_c.index, 1, cumulative_c.values,
                    where=cumulative_c.values >= 1, alpha=0.1, color='#2196F3')
    ax.set_title('Portfolio Value Evolution (Cumulative Return)', fontsize=13, fontweight='bold')
    ax.set_xlabel('Date')
    ax.set_ylabel('Portfolio Value (normalised to 1)')
    ax.legend()
    plt.tight_layout()
    return _save(fig, '13_portfolio_evolution.png')
