"""
Phase 2: Toy Matrix Convergence, Monotonicity & Reconstruction Visualisation.

Builds a small incomplete 4x5 ratings matrix, runs dense Ridge ALS across half-sweeps,
verifies exact agreement with the sparse solver, and saves `figures/phase2_convergence.png`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from src.als import fit_als_dense, fit_als_sparse
from src.data import pregroup_ratings


def build_toy_matrix() -> np.ndarray:
    """Return a clean 4 viewers x 5 films incomplete ratings table (NaN = missing)."""
    return np.array(
        [
            [5.0, 4.0, np.nan, 1.0, 2.0],
            [4.0, np.nan, 2.0, 1.0, 3.0],
            [np.nan, 4.0, 5.0, 2.0, np.nan],
            [1.0, 2.0, np.nan, 5.0, 4.0],
        ],
        dtype=float,
    )


def _dense_to_sparse_groups(R: np.ndarray):
    """Convert a dense NaN-masked matrix to pre-grouped sparse viewer/film lists."""
    rows, cols = np.where(~np.isnan(R))
    vals = R[rows, cols]
    return pregroup_ratings(rows, cols, vals, R.shape[0], R.shape[1])


def generate_phase2_plot(
    output_path: Path,
    d: int = 2,
    lambda_reg: float = 0.5,
    num_sweeps: int = 15,
    seed: int = 42,
    show: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Run toy-matrix Ridge ALS, verify dense/sparse equivalence, and save the 3-panel plot."""
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    R = build_toy_matrix()
    P, Q, history = fit_als_dense(R, d=d, lambda_reg=lambda_reg, num_sweeps=num_sweeps, seed=seed)

    # Cross-check dense solver against sparse solver on the exact same problem
    v_ratings, f_ratings = _dense_to_sparse_groups(R)
    P_sp, Q_sp, history_sp = fit_als_sparse(
        v_ratings,
        f_ratings,
        R.shape[0],
        R.shape[1],
        d=d,
        lambda_reg=lambda_reg,
        num_sweeps=num_sweeps,
        seed=seed,
        check_monotonicity=True,
        return_history=True,
    )
    if not (np.allclose(P, P_sp, atol=1e-10) and np.allclose(Q, Q_sp, atol=1e-10)):
        raise RuntimeError("Dense and sparse ALS solvers disagreed on the toy matrix.")
    if not np.allclose(history, history_sp, atol=1e-10):
        raise RuntimeError("Dense and sparse objective histories disagreed on the toy matrix.")

    R_hat = P @ Q.T
    sweeps = np.arange(len(history)) / 2.0  # 0.0 (init), 0.5 (viewer), 1.0 (film), ...

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # --- Panel 1: Objective vs. Half-Sweep ---
    axes[0].plot(sweeps, history, marker="o", markersize=4, linewidth=2, color="#1f77b4")
    axes[0].set_title(f"Objective vs. Sweep (d={d}, λ={lambda_reg})")
    axes[0].set_xlabel("Sweep Number (0.5 = half-sweep)")
    axes[0].set_ylabel("Regularised Objective J(P, Q)")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].annotate(
        f"Init: {history[0]:.1f}",
        xy=(sweeps[0], history[0]),
        xytext=(1.6, history[0] * 0.92),
        fontsize=8.5,
        arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 0.9},
    )
    axes[0].annotate(
        f"Final: {history[-1]:.2f}",
        xy=(sweeps[-1], history[-1]),
        xytext=(sweeps[-1] - 5.2, history[-1] + (history[0] - history[-1]) * 0.14),
        fontsize=8.5,
        arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 0.9},
    )

    # --- Panel 2: Original Sparse Matrix R ---
    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad(color="#e5e7eb")
    axes[1].imshow(R, cmap=cmap, vmin=1.0, vmax=5.0)
    axes[1].set_title("Original Rating Matrix R (? = Missing)")
    axes[1].set_xlabel("Film Index")
    axes[1].set_ylabel("Viewer Index")
    axes[1].set_xticks(range(R.shape[1]))
    axes[1].set_yticks(range(R.shape[0]))
    for u in range(R.shape[0]):
        for i in range(R.shape[1]):
            if np.isnan(R[u, i]):
                axes[1].text(i, u, "?", ha="center", va="center", color="#374151", fontweight="bold")
            else:
                text_color = "white" if R[u, i] >= 3.8 else "#111827"
                axes[1].text(
                    i, u, f"{R[u, i]:.0f}", ha="center", va="center", color=text_color, fontweight="bold"
                )

    # --- Panel 3: Reconstructed Matrix P @ Q.T ---
    vmin_hat = min(1.0, float(np.min(R_hat)))
    vmax_hat = max(5.0, float(np.max(R_hat)))
    im = axes[2].imshow(R_hat, cmap="YlGnBu", vmin=vmin_hat, vmax=vmax_hat)
    axes[2].set_title("ALS Predicted Matrix P @ Q.T (Red = Imputed)")
    axes[2].set_xlabel("Film Index")
    axes[2].set_ylabel("Viewer Index")
    axes[2].set_xticks(range(R.shape[1]))
    axes[2].set_yticks(range(R.shape[0]))
    midpoint = 0.5 * (vmin_hat + vmax_hat)
    for u in range(R.shape[0]):
        for i in range(R.shape[1]):
            val = R_hat[u, i]
            if np.isnan(R[u, i]):
                # Highlight imputed entries with high-contrast badge
                axes[2].text(
                    i,
                    u,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    color="#b91c1c",
                    fontweight="bold",
                    bbox={"boxstyle": "round,pad=0.22", "facecolor": "#fef2f2", "edgecolor": "#dc2626", "lw": 0.9},
                )
            else:
                text_color = "white" if val >= midpoint + 0.6 else "#111827"
                axes[2].text(
                    i, u, f"{val:.2f}", ha="center", va="center", color=text_color, fontweight="bold"
                )

    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04, label="Predicted Rating")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    print(
        f"Phase 2 convergence verified (J: {history[0]:.2f} -> {history[-1]:.2f}, "
        f"pred range: [{R_hat.min():.2f}, {R_hat.max():.2f}]). Saved plot to {output_path}"
    )

    if show:
        plt.show()
    else:
        plt.close(fig)

    return P, Q, history


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Phase 2 toy-matrix convergence plot.")
    parser.add_argument("--show", action="store_true", help="Display the plot window interactively.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    generate_phase2_plot(project_root / "figures" / "phase2_convergence.png", show=args.show)


if __name__ == "__main__":
    main()
