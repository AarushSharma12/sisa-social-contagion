"""
Publication-ready figures for the SISa social contagion model (AMATH 383).

Model: dI/dt = -beta*I^2 + (beta*N - gamma - alpha)*I + alpha*N
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

# Output directory (repo-root/figures, independent of the current working dir)
FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"

# Fixed population scale (prevalence = I when N = 1)
N = 1.0
GAMMA = 0.5

# Time horizon for ODE integration
T_SPAN = (0.0, 40.0)
T_EVAL = np.linspace(T_SPAN[0], T_SPAN[1], 500)
I0 = 0.15  # initial adopters (same for all cases for fair comparison)

# Parameter sets for the four illustrative regimes
CASES = {
    "A: Classical SIS, below threshold": {
        "alpha": 0.0,
        "beta": 0.3,
        "color": "C0",
    },
    "B: Classical SIS, above threshold": {
        "alpha": 0.0,
        "beta": 1.0,
        "color": "C1",
    },
    "C: SISa, weak social transmission": {
        "alpha": 0.05,
        "beta": 0.3,
        "color": "C2",
    },
    "D: SISa, strong social transmission": {
        "alpha": 0.05,
        "beta": 1.0,
        "color": "C3",
    },
}


def f(t, I, alpha, beta, gamma, N):
    """Right-hand side of dI/dt (autonomous in t)."""
    return -beta * I**2 + (beta * N - gamma - alpha) * I + alpha * N


def f_I(I, alpha, beta, gamma, N):
    """Phase-line velocity f(I) (same as f with t unused)."""
    return f(0.0, I, alpha, beta, gamma, N)


def equilibrium(alpha, beta, gamma, N):
    """
    Physically meaningful stable equilibrium I_star.

    alpha = 0: classical SIS (I_star = 0 or endemic N - gamma/beta).
    alpha > 0, beta = 0: linear model, I_star = alpha*N/(gamma + alpha).
    alpha > 0, beta > 0: unique positive root from the quadratic formula.
    """
    alpha = np.asarray(alpha, dtype=float)
    beta = np.asarray(beta, dtype=float)
    scalar = alpha.ndim == 0
    alpha = np.atleast_1d(alpha)
    beta = np.atleast_1d(beta)
    out = np.zeros_like(alpha, dtype=float)

    # Classical SIS (alpha = 0)
    classical = alpha == 0.0
    below = classical & (beta * N <= gamma)
    above = classical & (beta * N > gamma)
    out[below] = 0.0
    out[above] = N - gamma / beta[above]

    # SISa with no social transmission
    linear = (~classical) & (beta == 0.0)
    out[linear] = alpha[linear] * N / (gamma + alpha[linear])

    # SISa with beta > 0
    social = (~classical) & (beta > 0.0)
    coeff = beta[social] * N - gamma - alpha[social]
    disc = coeff**2 + 4.0 * alpha[social] * beta[social] * N
    out[social] = (coeff + np.sqrt(disc)) / (2.0 * beta[social])

    return float(out[0]) if scalar else out


def equilibria_with_stability(alpha, beta, gamma, N):
    """
    Return the equilibria of f(I) together with their stability.

    Each entry is (I_eq, is_stable). Stability is determined by the sign of
    f'(I) = -2*beta*I + (beta*N - gamma - alpha): stable if f'(I) < 0.
    """
    b = beta * N - gamma - alpha
    c = alpha * N
    disc = b**2 + 4.0 * beta * c
    sqrt_disc = np.sqrt(disc)
    roots = [(b + sqrt_disc) / (2.0 * beta), (b - sqrt_disc) / (2.0 * beta)]

    result = []
    for I_eq in roots:
        f_prime = -2.0 * beta * I_eq + b
        result.append((I_eq, f_prime < 0.0))
    return result


def integrate_case(alpha, beta, gamma=GAMMA, N=N, I0=I0):
    """Solve dI/dt = f(t, I) and return (t, I/N)."""

    def rhs(t, y):
        return [f(t, y[0], alpha, beta, gamma, N)]

    sol = solve_ivp(
        rhs,
        T_SPAN,
        [I0],
        t_eval=T_EVAL,
        rtol=1e-8,
        atol=1e-10,
    )
    return sol.t, sol.y[0] / N


def ensure_figures_dir():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def plot_time_series():
    """Figure 1: prevalence I(t)/N for four parameter regimes."""
    fig, ax = plt.subplots(figsize=(8, 5))

    for label, params in CASES.items():
        alpha, beta = params["alpha"], params["beta"]
        t, prevalence = integrate_case(alpha, beta)
        color = params["color"]
        ax.plot(t, prevalence, label=label, color=color, linewidth=2)

        # Stable equilibrium prevalence as a horizontal dashed line
        I_star = equilibrium(alpha, beta, GAMMA, N)
        ax.axhline(
            I_star / N,
            color=color,
            linestyle="--",
            linewidth=1,
            alpha=0.6,
        )

    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"Prevalence $I(t)/N$")
    ax.set_title("Time series comparison of classical SIS and SISa models")
    ax.legend(loc="best", fontsize=9)
    ax.set_xlim(T_SPAN)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = FIGURES_DIR / "time_series_comparison.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_phase_lines():
    """Figure 2: f(I) vs I with nullcline, equilibria, and flow arrows."""
    fig, ax = plt.subplots(figsize=(8, 5))
    I_grid = np.linspace(0.0, N, 300)

    # Small vertical band below the axis used to stagger flow arrows by case
    arrow_I = np.linspace(0.08 * N, 0.92 * N, 6)

    for idx, (label, params) in enumerate(CASES.items()):
        alpha, beta = params["alpha"], params["beta"]
        color = params["color"]
        velocity = f_I(I_grid, alpha, beta, GAMMA, N)
        ax.plot(I_grid, velocity, label=label, color=color, linewidth=2)

        # Mark equilibria inside the physical range [0, N]:
        #   filled circle = stable, open circle = unstable.
        for I_eq, stable in equilibria_with_stability(alpha, beta, GAMMA, N):
            if -1e-9 <= I_eq <= N + 1e-9:
                ax.plot(
                    I_eq,
                    0.0,
                    marker="o",
                    markersize=9,
                    markerfacecolor=color if stable else "white",
                    markeredgecolor=color,
                    markeredgewidth=1.5,
                    zorder=5,
                )

        # Direction-of-motion arrows along the I-axis, staggered per case
        y_off = -0.04 * (idx + 1)
        for I_pt in arrow_I:
            v = f_I(I_pt, alpha, beta, GAMMA, N)
            dx = 0.05 * N if v > 0 else -0.05 * N
            ax.annotate(
                "",
                xy=(I_pt + dx, y_off),
                xytext=(I_pt, y_off),
                arrowprops=dict(arrowstyle="->", color=color, lw=1, alpha=0.7),
            )

    # Stable / unstable legend proxies
    ax.plot([], [], "ko", markerfacecolor="k", markersize=8, label="Stable equilibrium")
    ax.plot([], [], "ko", markerfacecolor="white", markersize=8, label="Unstable equilibrium")

    ax.axhline(0.0, color="k", linewidth=0.8, linestyle="--", label=r"$f(I)=0$")
    ax.set_xlabel(r"$I$")
    ax.set_ylabel(r"$f(I) = dI/dt$")
    ax.set_title(r"Growth-rate functions $f(I)=dI/dt$")
    ax.legend(loc="best", fontsize=8)
    ax.set_xlim(0, N)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = FIGURES_DIR / "phase_line_comparison.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_equilibrium_heatmap():
    """Figure 3: equilibrium prevalence I_star/N over (alpha, beta)."""
    alpha_vals = np.linspace(0.0, 0.15, 200)
    beta_vals = np.linspace(0.0, 2.0, 200)
    Alpha, Beta = np.meshgrid(alpha_vals, beta_vals)

    I_star = equilibrium(Alpha, Beta, GAMMA, N)
    prevalence = I_star / N

    fig, ax = plt.subplots(figsize=(7, 5.5))
    pcm = ax.pcolormesh(
        Alpha,
        Beta,
        prevalence,
        shading="auto",
        cmap="viridis",
    )
    cbar = fig.colorbar(pcm, ax=ax)
    cbar.set_label(r"Equilibrium prevalence $I_*/N$")

    # Classical SIS threshold: beta = gamma / N
    beta_threshold = GAMMA / N
    ax.axhline(
        beta_threshold,
        color="white",
        linestyle="--",
        linewidth=1.5,
        label="Classical SIS threshold",
    )
    ax.legend(loc="upper right", fontsize=9)

    ax.set_xlabel(r"Spontaneous adoption $\alpha$")
    ax.set_ylabel(r"Social transmission $\beta$")
    ax.set_title("Stable equilibrium prevalence")
    fig.tight_layout()
    out = FIGURES_DIR / "equilibrium_heatmap_alpha_beta.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def print_equilibrium_report():
    """Print I_star for the four time-series cases (for the paper)."""
    print("\nStable equilibrium values for time-series cases (N = 1):")
    print("-" * 72)
    for label, params in CASES.items():
        alpha, beta = params["alpha"], params["beta"]
        I_star = equilibrium(alpha, beta, GAMMA, N)
        print(f"{label}")
        print(f"  alpha = {alpha}, beta = {beta}, gamma = {GAMMA}")
        print(f"  beta*N - gamma = {beta * N - GAMMA:.4f}")
        print(f"  I_star = {I_star:.6f},  I_star/N = {I_star / N:.6f}")
        print()


def main():
    ensure_figures_dir()
    print_equilibrium_report()
    plot_time_series()
    plot_phase_lines()
    plot_equilibrium_heatmap()
    print("Done.")


if __name__ == "__main__":
    main()
