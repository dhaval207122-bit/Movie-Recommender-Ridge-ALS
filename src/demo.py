"""
Interactive / CLI Top-10 Movie Recommender Demo (MovieLens 100K).

Trains the validation-selected Ridge ALS model on u1.base, loads human-readable titles
from data/u.item, and generates Top-10 unseen film recommendations for any viewer ID.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.als import fit_als_sparse
from src.data import (
    FilmMeanBaseline,
    build_index_maps,
    encode_interactions,
    load_movie_titles,
    load_movielens_split,
    pregroup_ratings,
)


def recommend_for_viewer(
    viewer_id: int,
    P: np.ndarray,
    Q: np.ndarray,
    viewer_to_idx: dict[int, int],
    idx_to_film: dict[int, int],
    viewer_ratings: list[tuple[np.ndarray, np.ndarray]],
    baseline: FilmMeanBaseline,
    titles: dict[int, str],
    top_k: int = 10,
    min_film_ratings: int = 20,
) -> tuple[list[tuple[str, float]], list[tuple[str, float, int]]]:
    """Return (top_seen_films, top_k_recommended_unseen_films) for raw viewer_id."""
    if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)) or top_k < 1:
        raise ValueError(f"top_k must be an integer >= 1, got {top_k!r}.")
    if (
        isinstance(min_film_ratings, bool)
        or not isinstance(min_film_ratings, (int, np.integer))
        or min_film_ratings < 0
    ):
        raise ValueError(f"min_film_ratings must be an integer >= 0, got {min_film_ratings!r}.")

    if viewer_id not in viewer_to_idx:
        # Cold-start viewer fallback: rank popular films by their training mean
        eligible = np.where(baseline.film_counts >= min_film_ratings)[0]
        order = eligible[np.argsort(baseline.film_means[eligible])[::-1]][:top_k]
        recs = [
            (
                titles.get(idx_to_film[int(i)], f"Film #{idx_to_film[int(i)]}"),
                float(baseline.film_means[i]),
                int(baseline.film_counts[i]),
            )
            for i in order
        ]
        return [], recs

    u_idx = viewer_to_idx[viewer_id]
    seen_indices, seen_scores = viewer_ratings[u_idx]
    seen_set = set(seen_indices.tolist())

    # Show viewer's top 5 previously rated films for taste context
    seen_order = np.argsort(seen_scores)[::-1][:5]
    top_seen = [
        (
            titles.get(idx_to_film[int(seen_indices[k])], f"Film #{idx_to_film[int(seen_indices[k])]}"),
            float(seen_scores[k]),
        )
        for k in seen_order
    ]

    # Score all unseen films with at least `min_film_ratings` training ratings
    all_scores = np.clip(Q @ P[u_idx], 1.0, 5.0)
    candidates = [
        i
        for i in range(Q.shape[0])
        if i not in seen_set and baseline.film_counts[i] >= min_film_ratings
    ]
    candidates.sort(key=lambda i: all_scores[i], reverse=True)

    recs = [
        (
            titles.get(idx_to_film[i], f"Film #{idx_to_film[i]}"),
            float(all_scores[i]),
            int(baseline.film_counts[i]),
        )
        for i in candidates[:top_k]
    ]
    return top_seen, recs


def main() -> None:
    parser = argparse.ArgumentParser(description="Top-10 Ridge ALS Movie Recommender Demo.")
    parser.add_argument("--viewer-id", type=int, default=None, help="Raw MovieLens viewer ID (1..943).")
    parser.add_argument("--d", type=int, default=2, help="Latent dimension d (default: 2).")
    parser.add_argument("--lam", type=float, default=1.0, help="Ridge penalty lambda (default: 1.0).")
    parser.add_argument("--top-k", type=int, default=10, help="Number of recommendations.")
    parser.add_argument(
        "--min-ratings",
        type=int,
        default=20,
        help="Minimum training ratings for a film to be recommended.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    base_df = load_movielens_split(project_root / "data" / "u1.base")
    titles = load_movie_titles(project_root / "data" / "u.item")

    viewer_to_idx, film_to_idx = build_index_maps(base_df)
    idx_to_film = {idx: raw_id for raw_id, idx in film_to_idx.items()}

    u_tr, i_tr, r_tr = encode_interactions(base_df, viewer_to_idx, film_to_idx)
    viewer_ratings, film_ratings = pregroup_ratings(
        u_tr, i_tr, r_tr, len(viewer_to_idx), len(film_to_idx)
    )
    baseline = FilmMeanBaseline().fit(i_tr, r_tr, len(film_to_idx))

    print(f"Training Ridge ALS (d={args.d}, λ={args.lam}) on u1.base ({len(base_df):,} ratings)...")
    P, Q = fit_als_sparse(
        viewer_ratings,
        film_ratings,
        len(viewer_to_idx),
        len(film_to_idx),
        d=args.d,
        lambda_reg=args.lam,
        num_sweeps=25,
        seed=42,
        check_monotonicity=True,
    )

    def display_for(vid: int) -> None:
        top_seen, recs = recommend_for_viewer(
            vid,
            P,
            Q,
            viewer_to_idx,
            idx_to_film,
            viewer_ratings,
            baseline,
            titles,
            top_k=args.top_k,
            min_film_ratings=args.min_ratings,
        )
        print(f"\nViewer #{vid}")
        print("=" * 62)
        if top_seen:
            print("Favourite rated films in u1.base:")
            for title, rating in top_seen:
                print(f"  - {title:<46} ({rating:.1f} ★)")
        else:
            print("Cold-start viewer (no ratings in u1.base) -> falling back to top film means.")

        print(f"\nTop-{len(recs)} Recommended Unseen Films (min {args.min_ratings} train ratings):")
        for rank, (title, score, count) in enumerate(recs, start=1):
            print(f"  {rank:2d}. {title:<44} pred={score:.2f} ★  (n={count})")

    if args.viewer_id is not None:
        display_for(args.viewer_id)
        return

    print("Enter a viewer ID (1-943), or 'q' to quit.")
    while True:
        raw = input("\nViewer ID > ").strip()
        if raw.lower() in {"q", "quit", "exit", ""}:
            break
        try:
            display_for(int(raw))
        except ValueError:
            print("Please enter a valid integer viewer ID (or 'q' to quit).")


if __name__ == "__main__":
    main()
