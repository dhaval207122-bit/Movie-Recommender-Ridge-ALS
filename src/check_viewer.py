"""
Check one viewer's predictions against their real, held-out ratings.

The model is trained on u1.base only. Every rating the viewer gave in u1.test is
therefore a film the model has never seen them rate, so we can compare:

  1. Rating accuracy : predicted stars vs. the true stars for each held-out film.
  2. Ranking quality : do the films the model ranks highest actually get high ratings?
  3. Top-K check     : which recommended films did the viewer really watch, and how
                       did they rate them?

Films the viewer never rated anywhere have no ground truth, so they cannot be checked.

Usage:
    python -m src.check_viewer --viewer-id 1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.als import fit_als_sparse
from src.data import (
    FilmMeanBaseline,
    build_index_maps,
    compute_rmse,
    count_observations,
    encode_interactions,
    load_movie_titles,
    load_movielens_split,
    predict_als_with_fallbacks,
    pregroup_ratings,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _short(title: str, width: int = 42) -> str:
    return title if len(title) <= width else title[: width - 1] + "…"


def check_viewer(
    viewer_id: int,
    d: int = 2,
    lam: float = 1.0,
    top_k: int = 10,
    min_ratings: int = 20,
    show_rows: int = 25,
) -> None:
    if top_k < 1 or min_ratings < 0 or show_rows < 1:
        raise ValueError("Require top_k >= 1, min_ratings >= 0, and show_rows >= 1.")

    base_df = load_movielens_split(PROJECT_ROOT / "data" / "u1.base")
    test_df = load_movielens_split(PROJECT_ROOT / "data" / "u1.test")
    titles = load_movie_titles(PROJECT_ROOT / "data" / "u.item")

    viewer_rows = test_df[test_df["viewer_id"] == viewer_id].reset_index(drop=True)
    if viewer_rows.empty:
        test_ids = sorted(test_df["viewer_id"].unique())
        print(
            f"Viewer #{viewer_id} has no held-out ratings in u1.test, so there is nothing to check.\n"
            f"Pick a viewer between {test_ids[0]} and {test_ids[-1]} "
            f"({len(test_ids)} viewers have test ratings)."
        )
        return

    # Train exactly like the demo: selected model, fit on u1.base only.
    viewer_to_idx, film_to_idx = build_index_maps(base_df)
    idx_to_film = {idx: raw for raw, idx in film_to_idx.items()}
    u_tr, i_tr, r_tr = encode_interactions(base_df, viewer_to_idx, film_to_idx)
    viewer_ratings, film_ratings = pregroup_ratings(
        u_tr, i_tr, r_tr, len(viewer_to_idx), len(film_to_idx)
    )
    viewer_counts = count_observations(u_tr, len(viewer_to_idx))
    baseline = FilmMeanBaseline().fit(i_tr, r_tr, len(film_to_idx))

    print(f"Training Ridge ALS (d={d}, λ={lam}) on u1.base ({len(base_df):,} ratings)...")
    P, Q = fit_als_sparse(
        viewer_ratings,
        film_ratings,
        len(viewer_to_idx),
        len(film_to_idx),
        d=d,
        lambda_reg=lam,
        num_sweeps=25,
        seed=42,
    )

    # Predict every held-out rating for this viewer.
    u_te, i_te, r_true = encode_interactions(viewer_rows, viewer_to_idx, film_to_idx)
    als_pred = predict_als_with_fallbacks(
        P, Q, u_te, i_te, baseline, viewer_counts=viewer_counts, clip_range=(1.0, 5.0)
    )
    base_pred = baseline.predict(i_te)
    film_ids = viewer_rows["film_id"].to_numpy()

    n_train = int(viewer_counts[viewer_to_idx[viewer_id]]) if viewer_id in viewer_to_idx else 0
    print(f"\nViewer #{viewer_id}: {n_train} ratings used for training, {len(r_true)} held out for checking")

    # ------------------------------------------------------------------
    # 1. Rating accuracy, film by film
    # ------------------------------------------------------------------
    print("\n1) Predicted vs. true rating on held-out films (ALS clipped to [1, 5], sorted by true rating)")
    print(f"   {'Film':<42} {'True':>4} {'ALS':>5} {'Error':>6} {'Film mean':>9}")
    print("   " + "-" * 70)
    order = np.lexsort((-als_pred, -r_true))
    for k in order[:show_rows]:
        title = titles.get(int(film_ids[k]), f"Film #{film_ids[k]}")
        err = als_pred[k] - r_true[k]
        print(f"   {_short(title):<42} {r_true[k]:4.0f} {als_pred[k]:5.2f} {err:+6.2f} {base_pred[k]:9.2f}")
    if len(order) > show_rows:
        print(f"   ... {len(order) - show_rows} more (use --rows to show more)")

    als_rmse = compute_rmse(r_true, als_pred)
    base_rmse = compute_rmse(r_true, base_pred)
    within_one = float(np.mean(np.abs(als_pred - r_true) <= 1.0)) * 100
    print(f"\n   RMSE for this viewer : ALS {als_rmse:.3f}  vs  film-mean baseline {base_rmse:.3f}")
    print(f"   Within ±1 star       : {within_one:.0f}% of held-out ratings")

    # ------------------------------------------------------------------
    # 2. Ranking quality: are the top-ranked films really liked more?
    # ------------------------------------------------------------------
    n_top = max(1, min(10, len(r_true) // 4))
    ranked = np.argsort(-als_pred)
    top_true = float(np.mean(r_true[ranked[:n_top]]))
    bottom_true = float(np.mean(r_true[ranked[-n_top:]]))
    print("\n2) Ranking check on held-out films")
    print(f"   Average true rating of the model's top {n_top}    : {top_true:.2f} ★")
    print(f"   Average true rating of the model's bottom {n_top} : {bottom_true:.2f} ★")
    print(f"   Average true rating of all held-out films : {float(np.mean(r_true)):.2f} ★")

    # ------------------------------------------------------------------
    # 3. Top-K recommendations: which did the viewer actually rate?
    # ------------------------------------------------------------------
    if viewer_id not in viewer_to_idx:
        print("\n3) Viewer has no training ratings, so personalised recommendations are not available.")
        return

    u_idx = viewer_to_idx[viewer_id]
    seen = set(viewer_ratings[u_idx][0].tolist())
    scores = np.clip(Q @ P[u_idx], 1.0, 5.0)
    candidates = [
        i for i in range(Q.shape[0]) if i not in seen and baseline.film_counts[i] >= min_ratings
    ]
    candidates.sort(key=lambda i: scores[i], reverse=True)
    true_by_film = dict(zip(film_ids.tolist(), r_true.tolist()))

    print(f"\n3) Top-{top_k} recommendations vs. what the viewer really did")
    print(f"   {'#':>2}  {'Film':<42} {'Pred':>5}  {'Actually rated?':<15}")
    print("   " + "-" * 70)
    hits = []
    for rank, i in enumerate(candidates[:top_k], start=1):
        raw = idx_to_film[i]
        title = titles.get(raw, f"Film #{raw}")
        if raw in true_by_film:
            hits.append(true_by_film[raw])
            verdict = f"yes, {true_by_film[raw]:.0f} ★"
        else:
            verdict = "not rated"
        print(f"   {rank:2d}  {_short(title):<42} {scores[i]:5.2f}  {verdict:<15}")

    if hits:
        print(
            f"\n   {len(hits)} of {top_k} recommendations were watched in the held-out data, "
            f"rated {np.mean(hits):.2f} ★ on average."
        )
    else:
        print(f"\n   None of the top {top_k} appear in this viewer's held-out ratings.")
    print("   'Not rated' means unknown, not wrong: there is no ground truth for those films.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Check one viewer's predictions against u1.test.")
    parser.add_argument("--viewer-id", type=int, required=True, help="Viewer ID with test ratings (1-462).")
    parser.add_argument("--d", type=int, default=2, help="Latent dimension (default: 2).")
    parser.add_argument("--lam", type=float, default=1.0, help="Ridge penalty (default: 1.0).")
    parser.add_argument("--top-k", type=int, default=10, help="Number of recommendations to check.")
    parser.add_argument("--min-ratings", type=int, default=20, help="Min training ratings per recommended film.")
    parser.add_argument("--rows", type=int, default=25, help="How many held-out films to list.")
    args = parser.parse_args()

    check_viewer(args.viewer_id, args.d, args.lam, args.top_k, args.min_ratings, args.rows)


if __name__ == "__main__":
    main()
