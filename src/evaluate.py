"""
Phase 4: Validation Grid Search & Frequency-Stratified Test Evaluation on MovieLens 100K.

Workflow (strict train / validation / test discipline):
  1. Split u1.base (80,000 ratings) deterministically into 85% train / 15% validation.
  2. Grid-search d in {2, 5, 10} and regularisation penalty lambda on the validation split.
  3. Keep u1.test (20,000 ratings) untouched until hyperparameter selection finishes.
  4. Retrain the Film-Mean Baseline and each d's validation-selected Ridge ALS model on
     100% of u1.base, then evaluate once on u1.test (overall + Few vs. Many training ratings).
  5. Save validation & stratified test comparison figure to `figures/phase4_grid_search.png`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from src.als import fit_als_sparse
from src.data import (
    FilmMeanBaseline,
    build_index_maps,
    compute_rmse,
    count_observations,
    encode_interactions,
    load_movielens_split,
    predict_als_with_fallbacks,
    pregroup_ratings,
    train_val_split,
)


def stratified_test_rmse(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    i_test: np.ndarray,
    film_counts: np.ndarray,
    min_count_for_many: int = 20,
) -> tuple[float, float, float, int, int]:
    """
    Split test ratings into two buckets by each film's training rating count:
      - Few Ratings : unseen in training (i == -1) or count < min_count_for_many
      - Many Ratings: count >= min_count_for_many
    """
    if min_count_for_many < 1:
        raise ValueError(f"min_count_for_many must be >= 1, got {min_count_for_many}.")

    i_arr = np.asarray(i_test)
    if i_arr.ndim != 1 or len(i_arr) != len(y_true):
        raise ValueError("i_test must be a 1D array aligned with y_true.")
    if i_arr.size > 0 and np.any(i_arr >= len(film_counts)):
        raise ValueError(f"i_test contains index >= {len(film_counts)}.")

    counts = np.where(i_arr >= 0, film_counts[np.maximum(i_arr, 0)], 0)
    few_mask = counts < min_count_for_many
    many_mask = ~few_mask

    rmse_all = compute_rmse(y_true, y_pred)
    rmse_few = compute_rmse(y_true[few_mask], y_pred[few_mask]) if np.any(few_mask) else float("nan")
    rmse_many = compute_rmse(y_true[many_mask], y_pred[many_mask]) if np.any(many_mask) else float("nan")
    return rmse_all, rmse_few, rmse_many, int(np.sum(few_mask)), int(np.sum(many_mask))


def run_phase4(
    num_sweeps: int = 25,
    min_count_for_many: int = 20,
    seed: int = 42,
    show: bool = False,
) -> dict:
    """Execute full Phase 4 tuning, retraining on u1.base, and single-pass u1.test evaluation."""
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    project_root = Path(__file__).resolve().parent.parent
    base_df = load_movielens_split(project_root / "data" / "u1.base")

    # ------------------------------------------------------------------
    # 1. Validation Tuning (strictly inside u1.base; u1.test not loaded yet)
    # ------------------------------------------------------------------
    train_df, val_df = train_val_split(base_df, val_fraction=0.15, seed=seed)
    v_map_tr, f_map_tr = build_index_maps(train_df)
    n_v_tr, n_f_tr = len(v_map_tr), len(f_map_tr)

    u_tr, i_tr, r_tr = encode_interactions(train_df, v_map_tr, f_map_tr)
    u_val, i_val, r_val = encode_interactions(val_df, v_map_tr, f_map_tr)

    v_ratings_tr, f_ratings_tr = pregroup_ratings(u_tr, i_tr, r_tr, n_v_tr, n_f_tr)
    v_counts_tr = count_observations(u_tr, n_v_tr)

    val_baseline = FilmMeanBaseline().fit(i_tr, r_tr, n_f_tr)
    base_val_rmse = compute_rmse(r_val, val_baseline.predict(i_val))

    dims = [2, 5, 10]
    lambdas = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
    val_grid: dict[int, list[float]] = {d: [] for d in dims}
    best_per_d: dict[int, tuple[float, float]] = {}

    print("Phase 4: Validation Grid Search (85% train / 15% val carved from u1.base)")
    print("-" * 74)
    print(f"Film-Mean Baseline Val RMSE: {base_val_rmse:.4f}\n")

    for d in dims:
        best_lam, best_val_rmse = None, float("inf")
        for lam in lambdas:
            P_tr, Q_tr = fit_als_sparse(
                v_ratings_tr,
                f_ratings_tr,
                n_v_tr,
                n_f_tr,
                d=d,
                lambda_reg=lam,
                num_sweeps=num_sweeps,
                seed=seed,
                check_monotonicity=True,
            )
            val_preds = predict_als_with_fallbacks(
                P_tr, Q_tr, u_val, i_val, val_baseline, viewer_counts=v_counts_tr
            )
            val_rmse = compute_rmse(r_val, val_preds)
            val_grid[d].append(val_rmse)
            print(f"  d={d:2d}, lambda={lam:5.2f} -> Val RMSE: {val_rmse:.4f}")

            if val_rmse < best_val_rmse:
                best_val_rmse = val_rmse
                best_lam = lam

        if best_lam is None:
            raise RuntimeError(f"Failed to select a valid lambda for d={d}.")
        best_per_d[d] = (best_lam, best_val_rmse)
        print(f"  => Best for d={d}: lambda={best_lam:.2f} (Val RMSE={best_val_rmse:.4f})\n")

    selected_d = min(dims, key=lambda dim: best_per_d[dim][1])
    selected_lam, selected_val_rmse = best_per_d[selected_d]
    print(
        f"Selected overall optimal model on validation: "
        f"d = {selected_d}, λ = {selected_lam:.2f} (Val RMSE = {selected_val_rmse:.4f})\n"
    )

    # ------------------------------------------------------------------
    # 2. Retrain selected models on 100% of u1.base & evaluate ONCE on u1.test
    # ------------------------------------------------------------------
    test_df = load_movielens_split(project_root / "data" / "u1.test")
    v_map_full, f_map_full = build_index_maps(base_df)
    n_v_full, n_f_full = len(v_map_full), len(f_map_full)

    u_full, i_full, r_full = encode_interactions(base_df, v_map_full, f_map_full)
    u_te, i_te, r_te = encode_interactions(test_df, v_map_full, f_map_full)

    v_ratings_full, f_ratings_full = pregroup_ratings(u_full, i_full, r_full, n_v_full, n_f_full)
    v_counts_full = count_observations(u_full, n_v_full)

    full_baseline = FilmMeanBaseline().fit(i_full, r_full, n_f_full)
    base_all, base_few, base_many, n_few, n_many = stratified_test_rmse(
        r_te, full_baseline.predict(i_te), i_te, full_baseline.film_counts, min_count_for_many
    )

    print("Final Evaluation on u1.test (retrained on 100% of u1.base = 80,000 ratings)")
    print(
        f"Test cold-start counts: unseen viewers={int(np.sum(u_te < 0))}, "
        f"unseen films={int(np.sum(i_te < 0))}"
    )
    print(
        f"Test bucket sizes     : Few (<{min_count_for_many} train ratings) = {n_few:,} | "
        f"Many (>={min_count_for_many} train ratings) = {n_many:,}\n"
    )

    header = (
        f"{'Model':<18} | {'d':>2} | {'λ':>5} | {'Val RMSE':>8} | "
        f"{'Test (All)':>10} | {'Test (Few)':>10} | {'Test (Many)':>11} | {'Clipped [1,5]':>13}"
    )
    print(header)
    print("-" * len(header))
    print(
        f"{'Film-Mean Baseline':<18} | {'-':>2} | {'-':>5} | {base_val_rmse:8.4f} | "
        f"{base_all:10.4f} | {base_few:10.4f} | {base_many:11.4f} | {base_all:13.4f}"
    )

    test_results: dict[str, dict[str, float]] = {
        "Baseline": {
            "val": base_val_rmse,
            "all": base_all,
            "few": base_few,
            "many": base_many,
            "clipped_all": base_all,
        }
    }

    for d in dims:
        best_lam, best_val_rmse = best_per_d[d]
        P_full, Q_full = fit_als_sparse(
            v_ratings_full,
            f_ratings_full,
            n_v_full,
            n_f_full,
            d=d,
            lambda_reg=best_lam,
            num_sweeps=num_sweeps,
            seed=seed,
            check_monotonicity=True,
        )
        preds_raw = predict_als_with_fallbacks(
            P_full, Q_full, u_te, i_te, full_baseline, viewer_counts=v_counts_full
        )
        preds_clipped = predict_als_with_fallbacks(
            P_full,
            Q_full,
            u_te,
            i_te,
            full_baseline,
            viewer_counts=v_counts_full,
            clip_range=(1.0, 5.0),
        )

        t_all, t_few, t_many, _, _ = stratified_test_rmse(
            r_te, preds_raw, i_te, full_baseline.film_counts, min_count_for_many
        )
        t_clip_all = compute_rmse(r_te, preds_clipped)

        label = "Ridge ALS (Best)" if d == selected_d else "Ridge ALS"
        print(
            f"{label:<18} | {d:2d} | {best_lam:5.2f} | {best_val_rmse:8.4f} | "
            f"{t_all:10.4f} | {t_few:10.4f} | {t_many:11.4f} | {t_clip_all:13.4f}"
        )
        test_results[f"ALS (d={d})"] = {
            "lambda": best_lam,
            "val": best_val_rmse,
            "all": t_all,
            "few": t_few,
            "many": t_many,
            "clipped_all": t_clip_all,
        }

    # ------------------------------------------------------------------
    # 3. Generate 2-panel Phase 4 visual (Validation Curves + Stratified Bars)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9))
    palette = {2: "#1f77b4", 5: "#ff7f0e", 10: "#2ca02c"}

    # Left panel: Validation RMSE vs lambda
    for d in dims:
        axes[0].plot(
            lambdas,
            val_grid[d],
            marker="o",
            linewidth=2,
            color=palette[d],
            label=f"Ridge ALS (d = {d})",
        )
        best_lam, best_val_rmse = best_per_d[d]
        axes[0].scatter(
            [best_lam],
            [best_val_rmse],
            s=120,
            marker="*",
            color=palette[d],
            edgecolors="black",
            zorder=5,
        )

    axes[0].axhline(
        base_val_rmse, color="#6b7280", linestyle="--", linewidth=1.6, label="Film-Mean Baseline"
    )
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Regularisation Penalty λ (log scale)")
    axes[0].set_ylabel("Validation RMSE (lower is better)")
    axes[0].set_title("Validation Grid Search across d and λ")
    axes[0].legend(frameon=True)
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # Right panel: Stratified Test RMSE comparison
    buckets = ["All Test", f"Few (<{min_count_for_many})", f"Many (≥{min_count_for_many})"]
    model_names = ["Baseline", "ALS (d=2)", "ALS (d=5)", "ALS (d=10)"]
    bar_colors = ["#6b7280", "#1f77b4", "#ff7f0e", "#2ca02c"]

    x = np.arange(len(buckets))
    width = 0.19
    for idx, (m_name, color) in enumerate(zip(model_names, bar_colors)):
        vals = [test_results[m_name]["all"], test_results[m_name]["few"], test_results[m_name]["many"]]
        offset = (idx - 1.5) * width
        bars = axes[1].bar(x + offset, vals, width=width, label=m_name, color=color, edgecolor="white")
        for bar, val in zip(bars, vals):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.012,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=0,
            )

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(buckets)
    axes[1].set_ylabel("Test RMSE on u1.test (unclipped)")
    axes[1].set_title("Frequency-Stratified Test RMSE (Retrained on u1.base)")
    axes[1].set_ylim(0.75, max(r["few"] for r in test_results.values()) + 0.12)
    axes[1].legend(frameon=True, ncol=2, fontsize=8.5)
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    output_path = project_root / "figures" / "phase4_grid_search.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    print(f"\nSaved Phase 4 evaluation figure to {output_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return {
        "val_grid": val_grid,
        "best_per_d": best_per_d,
        "test_results": test_results,
        "bucket_sizes": (n_few, n_many),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 MovieLens 100K evaluation.")
    parser.add_argument("--sweeps", type=int, default=25, help="Number of ALS sweeps per fit.")
    parser.add_argument("--show", action="store_true", help="Display plot window interactively.")
    args = parser.parse_args()

    run_phase4(num_sweeps=args.sweeps, show=args.show)


if __name__ == "__main__":
    main()
