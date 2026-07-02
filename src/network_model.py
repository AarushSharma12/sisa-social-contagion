"""
Network-based simulation of the SISa social contagion model (AMATH 383).

Computational extension: compare the well-mixed ODE model against
adoption dynamics simulated on explicit contact networks.

Well-mixed ODE (in prevalence i = I/N):
    di/dt = beta*i*(1-i) - gamma*i + alpha*(1-i)

Network model (agent based, synchronous updates):
    Each node is 0 (susceptible / non-adopter) or 1 (adopter).
    At each step of size dt:
      - susceptible adopts spontaneously with prob   p_spont   = alpha*dt
      - susceptible adopts socially      with prob   p_social  = 1 - exp(-beta*f*dt),
        where f is the fraction of its neighbors that are adopters
      - adopter recovers                 with prob   p_recover = gamma*dt
    All transition probabilities are computed from the current state, then
    every node is updated at once (synchronous updating).
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.integrate import solve_ivp

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
N_nodes = 500
T = 80
dt = 0.1
initial_prevalence = 0.15

alpha = 0.03   # spontaneous adoption rate
beta = 1.0     # social transmission rate
gamma = 0.5    # recovery / un-adoption rate

n_runs = 100
random_seed = 123

# Output directory (repo-root/figures, independent of the current working dir)
FIGURES_DIR = str(Path(__file__).resolve().parent.parent / "figures")


# ---------------------------------------------------------------------------
# Network simulation
# ---------------------------------------------------------------------------
def simulate_network(G, alpha, beta, gamma, T, dt, initial_prevalence, rng):
    """
    Run one synchronous SISa simulation on the graph G.

    Parameters
    ----------
    G : networkx.Graph
        Contact network.
    alpha, beta, gamma : float
        Spontaneous adoption, social transmission, and recovery rates.
    T, dt : float
        Total simulated time and time-step size.
    initial_prevalence : float
        Fraction of nodes initialized as adopters.
    rng : numpy.random.Generator
        Random number generator (for reproducibility).

    Returns
    -------
    times : ndarray
        Time points, length n_steps + 1.
    prevalence : ndarray
        Fraction of adopters at each time point.
    """
    n = G.number_of_nodes()
    nodes = list(G.nodes())
    index = {node: i for i, node in enumerate(nodes)}

    # Adjacency matrix (sparse) and per-node degree.
    # A @ state gives the number of adopted neighbors for every node at once.
    A = nx.to_scipy_sparse_array(G, nodelist=nodes, dtype=float)
    degree = np.asarray(A.sum(axis=1)).ravel()
    # Guard against isolated nodes (degree 0) to avoid division by zero.
    safe_degree = np.where(degree > 0, degree, 1.0)

    # Initialize adopters randomly according to the target prevalence.
    state = np.zeros(n, dtype=np.int8)
    n_initial = int(round(initial_prevalence * n))
    initial_adopters = rng.choice(n, size=n_initial, replace=False)
    state[initial_adopters] = 1

    n_steps = int(round(T / dt))
    times = np.linspace(0.0, n_steps * dt, n_steps + 1)
    prevalence = np.empty(n_steps + 1)
    prevalence[0] = state.mean()

    # Constant spontaneous / recovery probabilities (clipped to [0, 1]).
    p_spont = min(alpha * dt, 1.0)
    p_recover = min(gamma * dt, 1.0)

    for step in range(1, n_steps + 1):
        adopters = state.astype(float)

        # Fraction of adopted neighbors for every node (vectorized).
        adopted_neighbors = A @ adopters
        frac_adopted = adopted_neighbors / safe_degree
        # Nodes with no neighbors get frac 0 -> no social adoption.
        frac_adopted[degree == 0] = 0.0

        # Social adoption probability; never exceeds 1 by construction.
        p_social = 1.0 - np.exp(-beta * frac_adopted * dt)

        # Combined probability that a susceptible node adopts this step.
        # Treat spontaneous and social channels as independent.
        p_adopt = 1.0 - (1.0 - p_spont) * (1.0 - p_social)
        p_adopt = np.clip(p_adopt, 0.0, 1.0)

        # Draw all random outcomes from the *current* state, then apply.
        draws = rng.random(n)
        susceptible = state == 0
        adopter = state == 1

        new_state = state.copy()
        new_state[susceptible & (draws < p_adopt)] = 1
        new_state[adopter & (draws < p_recover)] = 0

        state = new_state
        prevalence[step] = state.mean()

    return times, prevalence


def run_many_simulations(G, n_runs, alpha, beta, gamma, T, dt,
                         initial_prevalence, rng):
    """
    Run simulate_network many times and aggregate the prevalence curves.

    Returns
    -------
    times : ndarray
        Shared time grid.
    mean_prev : ndarray
        Mean prevalence across runs at each time point.
    lower, upper : ndarray
        Variability band. Uses a 95% interval (2.5th / 97.5th percentiles)
        across runs, which also brackets roughly +/- one std deviation.
    """
    all_prev = []
    times = None
    for _ in range(n_runs):
        times, prevalence = simulate_network(
            G, alpha, beta, gamma, T, dt, initial_prevalence, rng
        )
        all_prev.append(prevalence)

    all_prev = np.array(all_prev)            # shape (n_runs, n_steps + 1)
    mean_prev = all_prev.mean(axis=0)
    lower = np.percentile(all_prev, 2.5, axis=0)
    upper = np.percentile(all_prev, 97.5, axis=0)
    return times, mean_prev, lower, upper


# ---------------------------------------------------------------------------
# Matching well-mixed ODE (in prevalence)
# ---------------------------------------------------------------------------
def solve_ode(alpha, beta, gamma, T, initial_prevalence, t_eval):
    """Solve di/dt = beta*i*(1-i) - gamma*i + alpha*(1-i)."""

    def rhs(t, y):
        i = y[0]
        return [beta * i * (1.0 - i) - gamma * i + alpha * (1.0 - i)]

    sol = solve_ivp(
        rhs,
        (0.0, T),
        [initial_prevalence],
        t_eval=t_eval,
        rtol=1e-8,
        atol=1e-10,
    )
    return sol.t, sol.y[0]


def ode_equilibrium(alpha, beta, gamma):
    """Stable equilibrium prevalence of the well-mixed model."""
    b = beta - gamma - alpha
    disc = b**2 + 4.0 * alpha * beta
    return (b + np.sqrt(disc)) / (2.0 * beta)


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------
def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)
    rng = np.random.default_rng(random_seed)

    # --- Build the two graph types -------------------------------------
    # A. Erdos-Renyi random graph with mean degree ~ 10.
    p_er = 10.0 / (N_nodes - 1)
    G_er = nx.erdos_renyi_graph(N_nodes, p_er, seed=random_seed)

    # B. Watts-Strogatz small-world graph (k = 10, rewiring p = 0.05).
    G_ws = nx.watts_strogatz_graph(N_nodes, k=10, p=0.05, seed=random_seed)

    # --- Run ensembles of network simulations --------------------------
    print(f"Running {n_runs} simulations on each network "
          f"({N_nodes} nodes, T = {T}, dt = {dt}) ...")

    t_er, mean_er, lo_er, hi_er = run_many_simulations(
        G_er, n_runs, alpha, beta, gamma, T, dt, initial_prevalence, rng
    )
    t_ws, mean_ws, lo_ws, hi_ws = run_many_simulations(
        G_ws, n_runs, alpha, beta, gamma, T, dt, initial_prevalence, rng
    )

    # --- Matching ODE solution on the same time grid -------------------
    t_ode, i_ode = solve_ode(alpha, beta, gamma, T, initial_prevalence, t_er)

    # --- Figure --------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(t_ode, i_ode, "k--", linewidth=2, label="ODE")

    ax.plot(t_er, mean_er, color="C0", linewidth=2, label="Erdos-Renyi network")
    ax.fill_between(t_er, lo_er, hi_er, color="C0", alpha=0.2)

    ax.plot(t_ws, mean_ws, color="C1", linewidth=2, label="Watts-Strogatz network")
    ax.fill_between(t_ws, lo_ws, hi_ws, color="C1", alpha=0.2)

    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"Prevalence $I(t)/N$")
    ax.set_title("Network simulation compared with well-mixed ODE")
    ax.legend(loc="best")
    ax.set_xlim(0, T)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    out = os.path.join(FIGURES_DIR, "network_vs_ode_comparison.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")

    # --- Summary statistics --------------------------------------------
    i_star = ode_equilibrium(alpha, beta, gamma)
    print("\nSummary statistics")
    print("-" * 50)
    print(f"Final ODE prevalence            : {i_ode[-1]:.4f}")
    print(f"Final Erdos-Renyi mean prevalence: {mean_er[-1]:.4f}")
    print(f"Final Watts-Strogatz mean prev.  : {mean_ws[-1]:.4f}")
    print(f"Stable ODE equilibrium i_star    : {i_star:.4f}")
    print("Done.")


if __name__ == "__main__":
    main()
