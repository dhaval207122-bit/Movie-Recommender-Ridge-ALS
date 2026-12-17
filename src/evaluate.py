import numpy as np
import matplotlib.pyplot as plt

from src.als import fit_als_sparse
from src.data import (
    FilmMeanBaseline,
    build_index_maps,
    compute_rmse,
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
):
    """
    Split test ratings into two buckets by each film's training rating count:
      - Few Ratings : unseen in train (i == -1) or count < min_count_for_many
      - Many Ratings: count >= min_count_for_many
    """
    counts = np.where(i_test >= 0, film_counts[np.maximum(i_test, 0)], 0)
    few_mask = counts < min_count_for_many
    many_mask = ~few_mask

    rmse_all = compute_rmse(y_true, y_pred)
    rmse_few = compute_rmse(y_true[few_mask], y_pred[few_mask])
    rmse_many = compute_rmse(y_true[many_mask], y_pred[many_mask])
    return rmse_all, rmse_few, rmse_many, int(np.sum(few_mask)), int(np.sum(many_mask))


def run_phase4():
    # 1. Load MovieLens 100K and build leak-free train/val split
    base_df = load_movielens_split("data/u1.base")
    test_df = load_movielens_split("data/u1.test")
    train_df, val_df = train_val_split(base_df, val_fraction=0.15, seed=42)

    viewer_to_idx, film_to_idx = build_index_maps(train_df)
    num_viewers, num_films = len(viewer_to_idx), len(film_to_idx)

    u_tr, i_tr, r_tr = encode_interactions(train_df, viewer_to_idx, film_to_idx)
    u_val, i_val, r_val = encode_interactions(val_df, viewer_to_idx, film_to_idx)
    u_te, i_te, r_te = encode_interactions(test_df, viewer_to_idx, film_to_idx)

    viewer_ratings, film_ratings = pregroup_ratings(u_tr, i_tr, r_tr, num_viewers, num_films)

    # 2. Evaluate Film-Mean Baseline
    baseline = FilmMeanBaseline().fit(i_tr, r_tr, num_films)
    base_val_rmse = compute_rmse(r_val, baseline.predict(i_val))
    base_all, base_few, base_many, n_few, n_many = stratified_test_rmse(
        r_te, baseline.predict(i_te), i_te, baseline.film_counts, min_count_for_many=20
    )

    print(f"Test bucket sizes -> Few (<20 train ratings): {n_few} | Many (>=20 train ratings): {n_many}\n")

    # 3. Grid search over d and lambda on Validation Split
    dims = [2, 5, 10]
    lambdas = [0.01, 0.1, 1.0, 5.0, 10.0, 20.0]
    val_grid = {d: [] for d in dims}
    best_per_d = {}

    print("Running Phase 4 Validation Grid Search...")
    for d in dims:
        best_lam, best_val, best_PQ = None, float("inf"), None
        for lam in lambdas:
            P, Q = fit_als_sparse(
                viewer_ratings,
                film_ratings,
                num_viewers,
                num_films,
                d=d,
                lambda_reg=lam,
                num_sweeps=15,
                seed=42,
            )
            val_preds = predict_als_with_fallbacks(P, Q, u_val, i_val, baseline)
            val_rmse = compute_rmse(r_val, val_preds)
            val_grid[d].append(val_rmse)
            print(f"  d={d:2d}, lambda={lam:5.2f} -> Val RMSE: {val_rmse:.4f}")

            if val_rmse < best_val:
                best_val = val_rmse
                best_lam = lam
                best_PQ = (P, Q)

        best_per_d[d] = (best_lam, best_val, best_PQ)

    # 4. Print Phase 4 Summary Table (u1.test evaluated once on selected models)
    header = (
        f"{'Model':<18} | {'d':>2} | {'λ':>6} | {'Val RMSE':>8} | "
        f"{'Test (All)':>10} | {'Test (Few)':>10} | {'Test (Many)':>11}"
    )
    print("\n" + header)
    print("-" * len(header))
    print(
        f"{'Film-Mean Baseline':<18} | {'-':>2} | {'-':>6} | {base_val_rmse:8.4f} | "
        f"{base_all:10.4f} | {base_few:10.4f} | {base_many:11.4f}"
    )

    for d in dims:
        best_lam, best_val, (P, Q) = best_per_d[d]
        test_preds = predict_als_with_fallbacks(P, Q, u_te, i_te, baseline)
        t_all, t_few, t_many, _, _ = stratified_test_rmse(
            r_te, test_preds, i_te, baseline.film_counts, min_count_for_many=20
        )
        print(
            f"{'Ridge ALS':<18} | {d:2d} | {best_lam:6.2f} | {best_val:8.4f} | "
            f"{t_all:10.4f} | {t_few:10.4f} | {t_many:11.4f}"
        )

    # 5. Plot Validation RMSE vs. lambda (log scale) for each d
    plt.figure(figsize=(7.5, 4.8))
    for d in dims:
        plt.plot(lambdas, val_grid[d], marker="o", linewidth=2, label=f"d = {d}")
    plt.axhline(base_val_rmse, color="gray", linestyle="--", label="Film-Mean Baseline")
    plt.xscale("log")
    plt.xlabel("Regularization Penalty λ (log scale)")
    plt.ylabel("Validation RMSE (lower is better)")
    plt.title("Phase 4: Validation RMSE vs. λ across Latent Dimensions")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("phase4_grid_search.png", dpi=150)
    print("\nSaved grid search plot to phase4_grid_search.png")
    plt.show()


if __name__ == "__main__":
    run_phase4()
