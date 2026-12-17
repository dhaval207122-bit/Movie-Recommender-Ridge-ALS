from collections import defaultdict
import numpy as np
import pandas as pd


def load_movielens_split(path: str) -> pd.DataFrame:
    """Load a MovieLens 100K tab-separated split (u1.base or u1.test)."""
    return pd.read_csv(
        path,
        sep="\t",
        names=["viewer_id", "film_id", "rating", "timestamp"],
        dtype={"viewer_id": int, "film_id": int, "rating": float, "timestamp": int},
    )


def train_val_split(base_df: pd.DataFrame, val_fraction: float = 0.15, seed: int = 42):
    """Deterministically split u1.base into train and validation DataFrames."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(base_df))
    val_size = int(len(base_df) * val_fraction)

    val_df = base_df.iloc[idx[:val_size]].reset_index(drop=True)
    train_df = base_df.iloc[idx[val_size:]].reset_index(drop=True)
    return train_df, val_df


def build_index_maps(train_df: pd.DataFrame):
    """
    Map raw viewer_id and film_id to zero-based contiguous indices [0..N-1]
    using ONLY the training set so validation/test IDs never leak into training.
    """
    unique_viewers = sorted(train_df["viewer_id"].unique())
    unique_films = sorted(train_df["film_id"].unique())

    viewer_to_idx = {raw_id: i for i, raw_id in enumerate(unique_viewers)}
    film_to_idx = {raw_id: i for i, raw_id in enumerate(unique_films)}
    return viewer_to_idx, film_to_idx


def encode_interactions(df: pd.DataFrame, viewer_to_idx: dict, film_to_idx: dict):
    """
    Convert a DataFrame into numpy arrays of (u_idx, i_idx, rating).
    Any viewer or film not seen in training is mapped to -1 (cold-start).
    """
    u_idx = df["viewer_id"].map(viewer_to_idx).fillna(-1).astype(int).to_numpy()
    i_idx = df["film_id"].map(film_to_idx).fillna(-1).astype(int).to_numpy()
    ratings = df["rating"].to_numpy(dtype=float)
    return u_idx, i_idx, ratings


def pregroup_ratings(u_idx: np.ndarray, i_idx: np.ndarray, ratings: np.ndarray, num_viewers: int, num_films: int):
    """
    Pre-group observed training ratings per viewer and per film as compact numpy arrays
    for fast O(|Omega|) Ridge ALS sweeps.
    """
    v_items = defaultdict(list)
    v_vals = defaultdict(list)
    f_users = defaultdict(list)
    f_vals = defaultdict(list)

    for u, i, r in zip(u_idx, i_idx, ratings):
        v_items[u].append(i)
        v_vals[u].append(r)
        f_users[i].append(u)
        f_vals[i].append(r)

    viewer_ratings = [
        (np.array(v_items[u], dtype=int), np.array(v_vals[u], dtype=float))
        for u in range(num_viewers)
    ]
    film_ratings = [
        (np.array(f_users[i], dtype=int), np.array(f_vals[i], dtype=float))
        for i in range(num_films)
    ]
    return viewer_ratings, film_ratings


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


class FilmMeanBaseline:
    """
    Phase 3 Baseline: predicts each film's training mean r_bar_i,
    falling back to the global training mean mu for unseen films.
    """

    def __init__(self):
        self.global_mean: float = 0.0
        self.film_means: np.ndarray = np.array([])
        self.film_counts: np.ndarray = np.array([])

    def fit(self, i_idx: np.ndarray, ratings: np.ndarray, num_films: int):
        self.global_mean = float(np.mean(ratings))
        self.film_means = np.full(num_films, self.global_mean, dtype=float)
        self.film_counts = np.zeros(num_films, dtype=int)

        sums = np.bincount(i_idx, weights=ratings, minlength=num_films)
        counts = np.bincount(i_idx, minlength=num_films)
        seen = counts > 0
        self.film_means[seen] = sums[seen] / counts[seen]
        self.film_counts = counts
        return self

    def predict(self, i_idx: np.ndarray) -> np.ndarray:
        preds = np.full(len(i_idx), self.global_mean, dtype=float)
        known = i_idx >= 0
        preds[known] = self.film_means[i_idx[known]]
        return preds


def predict_als_with_fallbacks(
    P: np.ndarray,
    Q: np.ndarray,
    u_idx: np.ndarray,
    i_idx: np.ndarray,
    baseline: FilmMeanBaseline,
) -> np.ndarray:
    """
    Phase 3 ALS Cold-Start Fallback Rules:
      1. Both viewer & film trained (u >= 0 and i >= 0): dot product p_u^T q_i
      2. Only viewer unseen (u == -1, i >= 0): film training mean r_bar_i
      3. Film unseen (i == -1, regardless of viewer): global training mean mu
    """
    preds = np.full(len(u_idx), baseline.global_mean, dtype=float)

    both_known = (u_idx >= 0) & (i_idx >= 0)
    only_film_known = (u_idx < 0) & (i_idx >= 0)

    preds[both_known] = np.sum(P[u_idx[both_known]] * Q[i_idx[both_known]], axis=1)
    preds[only_film_known] = baseline.film_means[i_idx[only_film_known]]
    return preds


if __name__ == "__main__":
    base_df = load_movielens_split("data/u1.base")
    test_df = load_movielens_split("data/u1.test")

    train_df, val_df = train_val_split(base_df, val_fraction=0.15, seed=42)
    viewer_to_idx, film_to_idx = build_index_maps(train_df)

    u_tr, i_tr, r_tr = encode_interactions(train_df, viewer_to_idx, film_to_idx)
    u_val, i_val, r_val = encode_interactions(val_df, viewer_to_idx, film_to_idx)
    u_te, i_te, r_te = encode_interactions(test_df, viewer_to_idx, film_to_idx)

    viewer_ratings, film_ratings = pregroup_ratings(
        u_tr, i_tr, r_tr, len(viewer_to_idx), len(film_to_idx)
    )

    baseline = FilmMeanBaseline().fit(i_tr, r_tr, len(film_to_idx))
    val_rmse = compute_rmse(r_val, baseline.predict(i_val))
    test_rmse = compute_rmse(r_te, baseline.predict(i_te))

    print(f"Train ratings: {len(train_df)} | Val ratings: {len(val_df)} | Test ratings: {len(test_df)}")
    print(f"Unique trained viewers: {len(viewer_to_idx)} | Unique trained films: {len(film_to_idx)}")
    print(f"Cold-start pairs in Val : viewers={np.sum(u_val < 0)}, films={np.sum(i_val < 0)}")
    print(f"Cold-start pairs in Test: viewers={np.sum(u_te < 0)}, films={np.sum(i_te < 0)}")
    print(f"Film-Mean Baseline -> Val RMSE: {val_rmse:.4f} | Test RMSE: {test_rmse:.4f}")
