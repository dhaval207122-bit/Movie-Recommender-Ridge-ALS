"""
Phase 3: MovieLens 100K Data Pipeline, Film-Mean Baseline, and Cold-Start Fallbacks.

Responsibilities:
  1. Load MovieLens 100K rating splits (u1.base / u1.test) and movie titles (u.item).
  2. Create a deterministic train/validation split from u1.base while keeping u1.test untouched.
  3. Build leak-free contiguous ID maps strictly from training ratings.
  4. Pre-group observed ratings per viewer and per film for fast sparse ALS sweeps.
  5. Provide the Film-Mean Baseline and explicit ALS cold-start prediction fallbacks.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["viewer_id", "film_id", "rating", "timestamp"]


# ---------------------------------------------------------------------------
# Data loading & deterministic splitting
# ---------------------------------------------------------------------------

def load_movielens_split(path: str | Path) -> pd.DataFrame:
    """Load a MovieLens 100K tab-separated ratings file (e.g., u1.base or u1.test)."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(
            f"MovieLens split not found at '{file_path}'. "
            "Extract u1.base and u1.test from data/ml-100k.zip into data/."
        )

    df = pd.read_csv(
        file_path,
        sep="\t",
        names=REQUIRED_COLUMNS,
        dtype={"viewer_id": int, "film_id": int, "rating": float, "timestamp": int},
    )
    if df.empty:
        raise ValueError(f"Loaded MovieLens file '{file_path}' is empty.")
    if df[["viewer_id", "film_id", "rating"]].isna().any().any():
        raise ValueError(f"Loaded MovieLens file '{file_path}' contains missing values.")
    if not np.all(np.isfinite(df["rating"].to_numpy())):
        raise ValueError(f"Loaded MovieLens file '{file_path}' contains non-finite ratings.")
    return df


def load_movie_titles(path: str | Path) -> dict[int, str]:
    """Load MovieLens 100K movie titles from u.item (pipe-separated, latin-1 encoded)."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(
            f"Movie metadata file not found at '{file_path}'. "
            "Extract u.item from data/ml-100k.zip into data/."
        )

    titles: dict[int, str] = {}
    with file_path.open("r", encoding="latin-1") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("|")
            if len(parts) < 2:
                continue
            titles[int(parts[0])] = parts[1]
    return titles


def train_val_split(
    base_df: pd.DataFrame,
    val_fraction: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministically split u1.base into (train_df, val_df) without touching u1.test."""
    if not isinstance(base_df, pd.DataFrame) or len(base_df) < 2:
        raise ValueError("base_df must be a DataFrame with at least 2 rows.")
    if (
        isinstance(val_fraction, bool)
        or not isinstance(val_fraction, (int, float, np.number))
        or not np.isfinite(val_fraction)
        or not (0.0 < val_fraction < 1.0)
    ):
        raise ValueError(f"val_fraction must lie strictly in (0, 1), got {val_fraction!r}.")

    val_size = int(len(base_df) * val_fraction)
    if val_size < 1 or val_size >= len(base_df):
        raise ValueError(
            f"val_fraction={val_fraction} produced invalid split size {val_size} "
            f"for dataset of length {len(base_df)}."
        )

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(base_df))

    val_df = base_df.iloc[perm[:val_size]].reset_index(drop=True)
    train_df = base_df.iloc[perm[val_size:]].reset_index(drop=True)
    return train_df, val_df


# ---------------------------------------------------------------------------
# Leak-free indexing & sparse pre-grouping
# ---------------------------------------------------------------------------

def build_index_maps(train_df: pd.DataFrame) -> tuple[dict[int, int], dict[int, int]]:
    """
    Map raw viewer_id and film_id to zero-based contiguous indices [0..N-1]
    strictly from the training split so validation/test IDs never leak into training.
    """
    if train_df.empty:
        raise ValueError("train_df must not be empty when building index maps.")

    unique_viewers = sorted(int(v) for v in train_df["viewer_id"].unique())
    unique_films = sorted(int(f) for f in train_df["film_id"].unique())

    viewer_to_idx = {raw_id: idx for idx, raw_id in enumerate(unique_viewers)}
    film_to_idx = {raw_id: idx for idx, raw_id in enumerate(unique_films)}
    return viewer_to_idx, film_to_idx


def encode_interactions(
    df: pd.DataFrame,
    viewer_to_idx: dict[int, int],
    film_to_idx: dict[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert a ratings DataFrame into integer index arrays (u_idx, i_idx) and float ratings.
    Any viewer or film absent from training is encoded as -1 (cold-start).
    """
    missing_cols = {"viewer_id", "film_id", "rating"} - set(df.columns)
    if missing_cols:
        raise ValueError(f"DataFrame missing required columns: {sorted(missing_cols)}.")

    u_idx = np.fromiter(
        (viewer_to_idx.get(int(v), -1) for v in df["viewer_id"]),
        dtype=np.int64,
        count=len(df),
    )
    i_idx = np.fromiter(
        (film_to_idx.get(int(f), -1) for f in df["film_id"]),
        dtype=np.int64,
        count=len(df),
    )
    ratings = df["rating"].to_numpy(dtype=float)
    return u_idx, i_idx, ratings


def count_observations(indices: np.ndarray, size: int) -> np.ndarray:
    """Count training observations per contiguous index in [0, size)."""
    idx = np.asarray(indices)
    if idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer):
        raise ValueError("indices must be a 1D integer array.")
    if size < 1:
        raise ValueError(f"size must be >= 1, got {size}.")
    if idx.size > 0 and (np.any(idx < 0) or np.any(idx >= size)):
        raise ValueError(f"indices must lie in [0, {size}).")
    return np.bincount(idx, minlength=size).astype(int)


def pregroup_ratings(
    u_idx: np.ndarray,
    i_idx: np.ndarray,
    ratings: np.ndarray,
    num_viewers: int,
    num_films: int,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[tuple[np.ndarray, np.ndarray]]]:
    """
    Pre-group observed training ratings per viewer and per film as compact numpy arrays
    for fast O(|Omega|) Ridge ALS sweeps.

    Rejects cold-start (-1) or out-of-range indices to prevent silent negative-index bugs.
    """
    u_arr = np.asarray(u_idx)
    i_arr = np.asarray(i_idx)
    r_arr = np.asarray(ratings, dtype=float)

    if u_arr.ndim != 1 or i_arr.ndim != 1 or r_arr.ndim != 1:
        raise ValueError("u_idx, i_idx, and ratings must all be 1D arrays.")
    if not (len(u_arr) == len(i_arr) == len(r_arr)):
        raise ValueError("u_idx, i_idx, and ratings must have the same length.")
    if num_viewers < 1 or num_films < 1:
        raise ValueError("num_viewers and num_films must both be >= 1.")
    if not (np.issubdtype(u_arr.dtype, np.integer) and np.issubdtype(i_arr.dtype, np.integer)):
        raise TypeError("u_idx and i_idx must have integer dtypes.")
    if len(r_arr) > 0:
        if np.any(u_arr < 0) or np.any(u_arr >= num_viewers):
            raise ValueError(
                f"u_idx must lie in [0, {num_viewers}); cold-start (-1) entries are invalid for training."
            )
        if np.any(i_arr < 0) or np.any(i_arr >= num_films):
            raise ValueError(
                f"i_idx must lie in [0, {num_films}); cold-start (-1) entries are invalid for training."
            )
        if not np.all(np.isfinite(r_arr)):
            raise ValueError("ratings must all be finite.")

    v_items: dict[int, list[int]] = defaultdict(list)
    v_vals: dict[int, list[float]] = defaultdict(list)
    f_users: dict[int, list[int]] = defaultdict(list)
    f_vals: dict[int, list[float]] = defaultdict(list)

    for u, i, r in zip(u_arr.tolist(), i_arr.tolist(), r_arr.tolist()):
        v_items[u].append(i)
        v_vals[u].append(r)
        f_users[i].append(u)
        f_vals[i].append(r)

    viewer_ratings = [
        (np.array(v_items[u], dtype=np.int64), np.array(v_vals[u], dtype=float))
        for u in range(num_viewers)
    ]
    film_ratings = [
        (np.array(f_users[i], dtype=np.int64), np.array(f_vals[i], dtype=float))
        for i in range(num_films)
    ]
    return viewer_ratings, film_ratings


# ---------------------------------------------------------------------------
# Evaluation metric, Film-Mean Baseline & ALS Cold-Start Fallbacks
# ---------------------------------------------------------------------------

def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Root Mean Squared Error on aligned 1D rating vectors."""
    t = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)

    if t.ndim != 1 or p.ndim != 1:
        raise ValueError(f"y_true and y_pred must be 1D arrays, got shapes {t.shape} and {p.shape}.")
    if t.shape != p.shape:
        raise ValueError(f"Shape mismatch between y_true {t.shape} and y_pred {p.shape}.")
    if t.size == 0:
        raise ValueError("Cannot compute RMSE on empty arrays.")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(p))):
        raise ValueError("y_true and y_pred must contain only finite values.")

    return float(np.sqrt(np.mean((t - p) ** 2)))


class FilmMeanBaseline:
    """
    Phase 3 Baseline: predicts each film's training mean r_bar_i,
    falling back to the global training mean mu for unseen films.
    """

    def __init__(self) -> None:
        self.global_mean: float = 0.0
        self.film_means: np.ndarray = np.array([], dtype=float)
        self.film_counts: np.ndarray = np.array([], dtype=int)
        self._is_fitted: bool = False

    def fit(self, i_idx: np.ndarray, ratings: np.ndarray, num_films: int) -> "FilmMeanBaseline":
        i_arr = np.asarray(i_idx)
        r_arr = np.asarray(ratings, dtype=float)

        if i_arr.ndim != 1 or r_arr.ndim != 1 or len(i_arr) != len(r_arr):
            raise ValueError("i_idx and ratings must be 1D arrays of equal length.")
        if len(r_arr) == 0:
            raise ValueError("Cannot fit FilmMeanBaseline on empty ratings.")
        if num_films < 1:
            raise ValueError(f"num_films must be >= 1, got {num_films}.")
        if not np.issubdtype(i_arr.dtype, np.integer):
            raise TypeError("i_idx must have integer dtype.")
        if np.any(i_arr < 0) or np.any(i_arr >= num_films):
            raise ValueError(f"Training film indices must lie in [0, {num_films}).")
        if not np.all(np.isfinite(r_arr)):
            raise ValueError("Training ratings must all be finite.")

        self.global_mean = float(np.mean(r_arr))
        sums = np.bincount(i_arr, weights=r_arr, minlength=num_films)
        counts = np.bincount(i_arr, minlength=num_films).astype(int)

        means = np.full(num_films, self.global_mean, dtype=float)
        seen = counts > 0
        means[seen] = sums[seen] / counts[seen]

        self.film_means = means
        self.film_counts = counts
        self._is_fitted = True
        return self

    def predict(self, i_idx: np.ndarray) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("FilmMeanBaseline must be fitted before calling predict().")

        i_arr = np.asarray(i_idx)
        if i_arr.ndim != 1 or not np.issubdtype(i_arr.dtype, np.integer):
            raise ValueError("i_idx must be a 1D integer array.")
        if i_arr.size > 0 and np.any(i_arr >= len(self.film_means)):
            raise ValueError(
                f"i_idx contains out-of-range index >= {len(self.film_means)}. "
                "Use -1 for unseen films."
            )

        preds = np.full(len(i_arr), self.global_mean, dtype=float)
        known = i_arr >= 0
        # For any film with film_counts == 0, film_means already stores global_mean.
        preds[known] = self.film_means[i_arr[known]]
        return preds


def predict_als_with_fallbacks(
    P: np.ndarray,
    Q: np.ndarray,
    u_idx: np.ndarray,
    i_idx: np.ndarray,
    baseline: FilmMeanBaseline,
    viewer_counts: np.ndarray | None = None,
    clip_range: tuple[float, float] | None = None,
) -> np.ndarray:
    """
    Phase 3 ALS prediction with explicit cold-start / untrained-factor fallback rules:
      1. Both viewer & film trained -> dot product p_u^T q_i (optionally clipped)
      2. Viewer untrained, film trained -> film training mean r_bar_i
      3. Film untrained (regardless of viewer) -> global training mean mu

    Passing viewer_counts (optional) also catches indexed viewers that had 0 training ratings;
    films with 0 training ratings are automatically caught via baseline.film_counts.
    """
    if not baseline._is_fitted:
        raise RuntimeError("baseline must be fitted before calling predict_als_with_fallbacks().")
    if P.ndim != 2 or Q.ndim != 2 or P.shape[1] != Q.shape[1]:
        raise ValueError(f"Incompatible factor shapes: P={P.shape}, Q={Q.shape}.")
    if len(baseline.film_means) != Q.shape[0]:
        raise ValueError(
            f"baseline has {len(baseline.film_means)} films, expected {Q.shape[0]} to match Q."
        )

    u_arr = np.asarray(u_idx)
    i_arr = np.asarray(i_idx)
    if u_arr.ndim != 1 or i_arr.ndim != 1 or u_arr.shape != i_arr.shape:
        raise ValueError("u_idx and i_idx must be 1D arrays of the same length.")
    if not (np.issubdtype(u_arr.dtype, np.integer) and np.issubdtype(i_arr.dtype, np.integer)):
        raise TypeError("u_idx and i_idx must have integer dtypes.")
    if u_arr.size > 0 and np.any(u_arr >= P.shape[0]):
        raise ValueError(f"u_idx contains out-of-range index >= {P.shape[0]}.")
    if i_arr.size > 0 and np.any(i_arr >= Q.shape[0]):
        raise ValueError(f"i_idx contains out-of-range index >= {Q.shape[0]}.")

    if viewer_counts is not None:
        vc = np.asarray(viewer_counts)
        if vc.ndim != 1 or len(vc) != P.shape[0]:
            raise ValueError(f"viewer_counts must have shape ({P.shape[0]},), got {vc.shape}.")
        viewer_trained = (u_arr >= 0) & (vc[np.maximum(u_arr, 0)] > 0)
    else:
        viewer_trained = u_arr >= 0

    film_trained = (i_arr >= 0) & (baseline.film_counts[np.maximum(i_arr, 0)] > 0)

    preds = np.full(len(u_arr), baseline.global_mean, dtype=float)

    both_trained = viewer_trained & film_trained
    only_film_trained = (~viewer_trained) & film_trained

    if clip_range is not None:
        low, high = clip_range
        if not (np.isfinite(low) and np.isfinite(high)) or low >= high:
            raise ValueError(f"clip_range must satisfy finite low < high, got {clip_range}.")

    if np.any(both_trained):
        als_scores = np.sum(P[u_arr[both_trained]] * Q[i_arr[both_trained]], axis=1)
        preds[both_trained] = als_scores

    if np.any(only_film_trained):
        preds[only_film_trained] = baseline.film_means[i_arr[only_film_trained]]

    if clip_range is not None:
        preds = np.clip(preds, clip_range[0], clip_range[1])

    return preds


def main() -> None:
    """Run Phase 3 pipeline verification strictly on u1.base (train/val); u1.test stays untouched."""
    project_root = Path(__file__).resolve().parent.parent
    base_df = load_movielens_split(project_root / "data" / "u1.base")
    train_df, val_df = train_val_split(base_df, val_fraction=0.15, seed=42)

    viewer_to_idx, film_to_idx = build_index_maps(train_df)
    u_tr, i_tr, r_tr = encode_interactions(train_df, viewer_to_idx, film_to_idx)
    u_val, i_val, r_val = encode_interactions(val_df, viewer_to_idx, film_to_idx)

    viewer_ratings, film_ratings = pregroup_ratings(
        u_tr, i_tr, r_tr, len(viewer_to_idx), len(film_to_idx)
    )
    baseline = FilmMeanBaseline().fit(i_tr, r_tr, len(film_to_idx))
    val_rmse = compute_rmse(r_val, baseline.predict(i_val))

    print("Phase 3: MovieLens 100K Data Pipeline & Baseline Verification")
    print("-" * 60)
    print(f"u1.base total ratings : {len(base_df):,}")
    print(f"Train / Val split     : {len(train_df):,} / {len(val_df):,} (85% / 15%)")
    print(f"Trained viewers       : {len(viewer_to_idx):,} (pre-grouped: {len(viewer_ratings):,})")
    print(f"Trained films         : {len(film_to_idx):,} (pre-grouped: {len(film_ratings):,})")
    print(f"Global training mean  : {baseline.global_mean:.4f}")
    print(
        f"Val cold-start pairs  : unseen viewers={int(np.sum(u_val < 0))}, "
        f"unseen films={int(np.sum(i_val < 0))}"
    )
    print(f"Film-Mean Baseline Val RMSE: {val_rmse:.4f}")
    print("(u1.test intentionally untouched until final Phase 4 evaluation.)")


if __name__ == "__main__":
    main()
