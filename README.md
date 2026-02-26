# Quantum Portfolio Optimisation

> A professional end-to-end comparison of **Classical Markowitz MVO** vs **Quantum QAOA/VQE** portfolio optimisation using Python and Qiskit.

---

## Project Overview

This project implements and compares two families of portfolio optimisation algorithms:

| Approach | Algorithm | Library |
|---|---|---|
| Classical | Markowitz Mean-Variance (MVO) | `scipy.optimize` |
| Quantum | QAOA (Quantum Approximate Optimisation Algorithm) | `qiskit-algorithms` |
| Quantum | VQE (Variational Quantum Eigensolver) | `qiskit-algorithms` |

The quantum algorithms run entirely on a **local AerSimulator** — no real quantum hardware required.

---

## Project Structure

```
quantum_portfolio_project/
├── data/
│   ├── stocks.csv                  ← Your stock price data
│   └── generate_sample_data.py     ← Script to create sample data
│
├── classical/
│   └── classical_optimizer.py      ← Markowitz MVO implementation
│
├── quantum/
│   └── quantum_optimizer.py        ← QAOA & VQE implementation
│
├── visualization/
│   └── plots.py                    ← All plotting functions
│
├── output/                         ← All saved plots go here (auto-created)
│
├── main.py                         ← 🚀 Run this file
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Add your stock data

Place a `stocks.csv` file in the `data/` folder with columns:

```
Ticker, Date, Open, High, Low, Close, Adj Close, Volume
```

Or generate sample data:

```bash
cd data
python generate_sample_data.py
```

### 3. Run the pipeline

```bash
python main.py
```

All 13+ plots will be saved to the `output/` folder.

---

## Theory

### Markowitz Portfolio Theory (1952)

Harry Markowitz introduced Modern Portfolio Theory (MPT) in 1952. The core insight is that the **risk of a portfolio** depends not just on the individual asset risks, but on how assets move together (correlation).

**Objective:** Find weights `w` that maximise the Sharpe ratio:

```
Maximise:  SR = (E[Rp] - Rf) / σp

Subject to:  Σwi = 1,   wi ≥ 0
```

Where:
- `E[Rp] = w^T μ`  — expected portfolio return
- `σp = √(w^T Σ w)` — portfolio standard deviation
- `μ` = vector of mean asset returns
- `Σ` = covariance matrix of returns
- `Rf` = risk-free rate (e.g. 2%)

The set of all optimal portfolios traces out the **Efficient Frontier** — the curve of maximum return for each level of risk.

---

### QUBO Formulation

Quantum optimisation requires casting the problem as a **QUBO** (Quadratic Unconstrained Binary Optimisation):

```
minimise:  f(x) = q · x^T Σ x  -  μ^T x  +  λ(Σxi - B)^2
```

Where:
- `xi ∈ {0, 1}` — binary: 1 = include asset, 0 = exclude
- `q` — risk aversion parameter
- `B` — budget (number of assets to select)
- `λ` — penalty for violating the budget constraint

This maps to a Hamiltonian `H` whose ground state encodes the optimal selection.

---

### QAOA — Quantum Approximate Optimisation Algorithm

QAOA (Farhi et al., 2014) is a **hybrid quantum-classical** algorithm:

```
|ψ(γ,β)⟩ = UM(βp) UC(γp) ... UM(β1) UC(γ1) |+⟩^n
```

Where:
- `UC(γ) = e^{-iγH_C}` — **Cost unitary** (encodes the problem)
- `UM(β) = e^{-iβH_B}` — **Mixer unitary** (drives quantum exploration)
- `|+⟩^n = H^⊗n|0⟩^n` — uniform superposition initialisation

A classical optimiser (COBYLA) tunes `(γ, β)` to minimise:

```
E(γ,β) = ⟨ψ(γ,β)| H_C |ψ(γ,β)⟩
```

As the number of layers `p → ∞`, QAOA converges to the exact solution.

**Circuit structure:**
```
|0⟩ ─ H ─ Rz(γ1) ─ CNOT ─ Rz(γ2) ─ CNOT ─ Rx(β1) ─ Rx(β2) ─ M
|0⟩ ─ H ─ Rz(γ1) ─ CNOT ─ Rz(γ2) ─ CNOT ─ Rx(β1) ─ Rx(β2) ─ M
...
```

---

### VQE — Variational Quantum Eigensolver

VQE (Peruzzo et al., 2014) uses a **parametrised ansatz** circuit:

```
|ψ(θ)⟩ = U(θ)|0⟩
```

And minimises the expectation value:

```
E(θ) = ⟨ψ(θ)| H |ψ(θ)⟩
```

The **RealAmplitudes** ansatz used here consists of:
- Ry rotation gates on each qubit
- Full entanglement layer of CNOT gates
- Repeated `reps` times

VQE is particularly suited for near-term (NISQ) quantum devices because it is shallow and noise-resilient.

---

### How Quantum Computing Improves Optimisation

| Property | Classical | Quantum |
|---|---|---|
| Search space | Sequential / gradient | Superposition (all states simultaneously) |
| Entanglement | Not applicable | Correlations between assets are native |
| Scaling | Exponential for exact NP-hard | Polynomial (theoretical advantage) |
| Hardware | Any CPU | Quantum processor / simulator |

For `n` assets, the QUBO has `2^n` possible solutions. A quantum computer can, in principle, explore all `2^n` states simultaneously through superposition. For large portfolios (`n > 30`), this offers a significant advantage over brute-force classical methods.

---

## Output Plots

| File | Description |
|---|---|
| `01_price_trends.png` | Normalised stock price trends |
| `02_daily_returns.png` | Daily returns timeline |
| `03_correlation_heatmap.png` | Return correlation matrix |
| `04_return_distributions.png` | Return KDE + histogram |
| `05_efficient_frontier.png` | Markowitz efficient frontier |
| `05b_sharpe_weights.png` | Max Sharpe allocation bar chart |
| `05c_minvol_weights.png` | Min Volatility allocation bar chart |
| `06a_qaoa_circuit.png` | QAOA quantum circuit diagram |
| `06b_vqe_circuit.png` | VQE ansatz circuit diagram |
| `07_qaoa_histogram.png` | Quantum measurement results |
| `08_classical_vs_quantum.png` | Side-by-side comparison |
| `09_compute_time.png` | Computation time comparison |
| `10_bloch_sphere.png` | Bloch sphere visualisation |
| `11_dashboard.png` | Full summary dashboard |
| `12_animated_frontier.gif` | Animated efficient frontier build-up |
| `13_portfolio_evolution.png` | Cumulative portfolio value comparison |

---

## Data Format

Your `stocks.csv` must contain these columns (case-sensitive):

```
Ticker   — Stock symbol (e.g. AAPL, MSFT)
Date     — Trading date (YYYY-MM-DD)
Open     — Opening price
High     — Daily high
Low      — Daily low
Close    — Closing price
Adj Close — Dividend/split-adjusted closing price  ← used for returns
Volume   — Trading volume
```

---

## Dependencies

- Python 3.9+
- `pandas`, `numpy`, `scipy` — data & classical optimisation
- `matplotlib`, `seaborn`, `pillow` — visualisation
- `qiskit >= 1.0` — quantum circuits
- `qiskit-aer` — AerSimulator backend
- `qiskit-algorithms` — QAOA, VQE
- `qiskit-optimization` — QUBO formulation

---

## Notes

- All quantum computations use the **AerSimulator** (local CPU simulation). No quantum hardware is needed.
- If `qiskit-optimization` is not installed, the code falls back to an exact combinatorial solver that selects the optimal binary portfolio.
- The animated GIF requires `pillow` and `ffmpeg` (or just `pillow` for the Pillow writer).

---

## References

1. Markowitz, H. (1952). *Portfolio Selection*. Journal of Finance.
2. Farhi, E. et al. (2014). *A Quantum Approximate Optimization Algorithm*. arXiv:1411.4028.
3. Peruzzo, A. et al. (2014). *A variational eigenvalue solver on a photonic quantum processor*. Nature Communications.
4. Egger, D. et al. (2021). *Quantum computing for Finance: state of the art and future prospects*. IEEE Transactions on Quantum Engineering.
