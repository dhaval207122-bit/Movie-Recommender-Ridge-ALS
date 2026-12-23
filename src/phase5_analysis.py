"""
Phase 5: Optional Investigation — Dimension Benefit by Film Frequency & Single-Rating Film Analysis.

Answers both questions from the Project 12 Optional Investigation:
  1. Which films benefit from increasing d?
     Frequently rated films (>= 100 training ratings) have enough observations to pin down
     richer preference axes (d = 5 improves over d = 2), whereas rarely rated films (< 5
     ratings) suffer high-variance overfitting as d increases.
  2. Film with a single rating r_ui from viewer u:
     (p_u p_u^T + lambda * I_d) q_i = r_ui * p_u
     is strictly positive definite for lambda > 0 (eigenvalues ||p_u||^2 + lambda and d - 1
     copies of lambda), uniquely determining q_i* = [r_ui / (||p_u||^2 + lambda)] * p_u in one
     update — yet any viewer v orthogonal to p_u predicts v^T q_i* = 0 stars.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from src.als import fit_als_sparse, update_films
from src.data import (
    FilmMeanBaseline,
    build_index_maps,
    compute_rmse,
    count_observations,
    encode_interactions,
    load_movielens_split,
    predict_als_with_fallbacks,
    pregroup_ratings,
)


def print_dimension_benefit_by_frequency(project_root: Path) -> None:
    """Empirically show on MovieLens 100K which films benefit from increasing d."""
    base_path = project_root / "data" / "u1.base"
    test_path = project_root / "data" / "u1.test"
    if not (base_path.is_file() and test_path.is_file()):
        return

    base_df = load_movielens_split(base_path)
    test_df = load_movielens_split(test_path)

    v_map, f_map = build_index_maps(base_df)
    u_tr, i_tr, r_tr = encode_interactions(base_df, v_map, f_map)
    u_te, i_te, r_te = encode_interactions(test_df, v_map, f_map)
    v_ratings, f_ratings = pregroup_ratings(u_tr, i_tr, r_tr, len(v_map), len(f_map))
    v_counts = count_observations(u_tr, len(v_map))

    baseline = FilmMeanBaseline().fit(i_tr, r_tr, len(f_map))
    base_preds = baseline.predict(i_te)
    test_counts = np.where(i_te >= 0, baseline.film_counts[np.maximum(i_te, 0)], 0)

    configs = [(2, 1.0), (5, 5.0), (10, 5.0)]
    als_preds: dict[int, np.ndarray] = {}
    for d, lam in configs:
        P, Q = fit_als_sparse(
            v_ratings, f_ratings, len(v_map), len(f_map), d=d, lambda_reg=lam, num_sweeps=25, seed=42
        )
        als_preds[d] = predict_als_with_fallbacks(P, Q, u_te, i_te, baseline, viewer_counts=v_counts)

    print("\nEmpirical Check on MovieLens 100K: Which Films Benefit from Increasing d?")
    print("-" * 76)
    header = (
        f"{'Train Rating Bucket':<22} | {'Test Pairs':>10} | {'Baseline':>8} | "
        f"{'d=2 (λ=1)':>9} | {'d=5 (λ=5)':>9} | {'d=10 (λ=5)':>10}"
    )
    print(header)
    print("-" * len(header))
    buckets = [
        ("Very Rare (<5)", 0, 5),
        ("Infrequent (5-19)", 5, 20),
        ("Moderate (20-99)", 20, 100),
        ("Popular (>=100)", 100, 100_000),
    ]
    for label, lo, hi in buckets:
        mask = (test_counts >= lo) & (test_counts < hi)
        b_rmse = compute_rmse(r_te[mask], base_preds[mask])
        r2 = compute_rmse(r_te[mask], als_preds[2][mask])
        r5 = compute_rmse(r_te[mask], als_preds[5][mask])
        r10 = compute_rmse(r_te[mask], als_preds[10][mask])
        print(
            f"{label:<22} | {int(np.sum(mask)):10,d} | {b_rmse:8.4f} | "
            f"{r2:9.4f} | {r5:9.4f} | {r10:10.4f}"
        )


def run_phase5_analysis(output_path: Path, show: bool = False) -> None:
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Example: d = 5 latent space, viewer u gave a lone rating r_ui = 4.0
    p_u = np.array([1.2, -0.8, 0.9, 0.5, -0.6], dtype=float)
    r_ui = 4.0
    lam = 1.0
    d = len(p_u)

    # 1. Eigenvalue & positive-definiteness check
    A = np.outer(p_u, p_u) + lam * np.eye(d)
    eigvals = np.linalg.eigvalsh(A)
    expected_eigvals = np.sort([lam] * (d - 1) + [float(np.dot(p_u, p_u)) + lam])

    # 2. Solver vs closed-form verification
    R = np.array([[r_ui], [np.nan]], dtype=float)
    P = np.vstack([p_u, np.zeros(d)])
    Q = np.zeros((1, d), dtype=float)
    update_films(R, P, Q, lambda_reg=lam)

    q_closed = (r_ui / (float(np.dot(p_u, p_u)) + lam)) * p_u
    err = float(np.max(np.abs(Q[0] - q_closed)))
    if err > 1e-12 or not np.allclose(eigvals, expected_eigvals, atol=1e-12):
        raise RuntimeError("Phase 5 single-rating analytical check failed.")

    # Construct a viewer vector of equal norm orthogonal to p_u
    p_hat = p_u / np.linalg.norm(p_u)
    raw_orth = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    v_orth = raw_orth - np.dot(raw_orth, p_hat) * p_hat
    v_orth = (v_orth / np.linalg.norm(v_orth)) * np.linalg.norm(p_u)
    orth_pred = float(np.dot(v_orth, q_closed))

    print("Phase 5: Single-Rating Film Analytical Verification")
    print("-" * 56)
    print(f"Latent dimension d       : {d}, ||p_u||^2 = {np.dot(p_u, p_u):.4f}, r_ui = {r_ui}")
    print(f"Eigenvalues of pp^T + lI : {np.round(eigvals, 4)} (all > 0 => strictly PD)")
    print(f"Closed-form max abs err  : {err:.2e}")
    print(f"Self-prediction p_u^T q* : {float(np.dot(p_u, q_closed)):.4f} (< {r_ui:.1f}, ridge shrinkage)")
    print(f"Orthogonal viewer pred   : {orth_pred:.2e} (zero signal along {d - 1} orthogonal axes)")

    print_dimension_benefit_by_frequency(output_path.resolve().parent.parent)

    # 3. Visualise ridge shrinkage and angle sensitivity
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6))

    lam_grid = np.logspace(-2, 1.5, 200)
    norm_sq = float(np.dot(p_u, p_u))
    self_preds = r_ui * norm_sq / (norm_sq + lam_grid)
    axes[0].plot(lam_grid, self_preds, linewidth=2.2, color="#1f77b4", label=r"Self-prediction $p_u^\top q_i^*$")
    axes[0].axhline(r_ui, color="#dc2626", linestyle="--", linewidth=1.4, label=f"Observed rating r = {r_ui:.1f}")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Regularisation Penalty λ (log scale)")
    axes[0].set_ylabel("Predicted Rating for Rating Viewer u")
    axes[0].set_title("Ridge Shrinkage on a Single-Rating Film")
    axes[0].set_ylim(0, r_ui + 0.5)
    axes[0].legend(frameon=True)
    axes[0].grid(True, linestyle="--", alpha=0.5)

    angles_deg = np.linspace(0.0, 180.0, 181)
    angles_rad = np.deg2rad(angles_deg)
    for lam_val, color in [(0.1, "#2ca02c"), (1.0, "#1f77b4"), (5.0, "#ff7f0e")]:
        scale = r_ui * norm_sq / (norm_sq + lam_val)
        preds_theta = scale * np.cos(angles_rad)
        axes[1].plot(angles_deg, preds_theta, linewidth=2.0, color=color, label=f"λ = {lam_val}")

    axes[1].axhline(0.0, color="#6b7280", linestyle="--", linewidth=1.2)
    axes[1].axvline(90.0, color="#dc2626", linestyle=":", linewidth=1.4, label="Orthogonal viewer (θ = 90°)")
    axes[1].scatter([90.0], [0.0], color="#dc2626", s=65, zorder=5)
    axes[1].set_xlabel("Angle θ between new viewer v and rating viewer p_u (degrees)")
    axes[1].set_ylabel(r"Predicted Rating $v^\top q_i^*$ (with $\|v\| = \|p_u\|$)")
    axes[1].set_title("Why Orthogonal Viewers Predict 0 Stars on Lone-Rating Films")
    axes[1].set_xticks([0, 45, 90, 135, 180])
    axes[1].legend(frameon=True)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    print(f"\nSaved Phase 5 analysis figure to {output_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 5 single-rating film analysis.")
    parser.add_argument("--show", action="store_true", help="Display plot window interactively.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    run_phase5_analysis(project_root / "figures" / "phase5_single_rating.png", show=args.show)


if __name__ == "__main__":
    main()
