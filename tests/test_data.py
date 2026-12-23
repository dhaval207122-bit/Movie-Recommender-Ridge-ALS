"""Unit tests for Phase 3 data pipeline, Film-Mean Baseline, fallbacks, and Phase 4 stratification."""

import numpy as np
import pandas as pd
import pytest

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
    train_val_split,
)
from src.demo import recommend_for_viewer
from src.evaluate import stratified_test_rmse


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "viewer_id": [10, 10, 20, 20, 30, 30, 40, 40, 50, 50],
            "film_id": [100, 200, 100, 300, 200, 300, 100, 400, 200, 400],
            "rating": [5.0, 3.0, 4.0, 2.0, 4.0, 5.0, 3.0, 1.0, 2.0, 4.0],
            "timestamp": list(range(10)),
        }
    )


def test_train_val_split_deterministic_disjoint_and_validated():
    """Split must be deterministic, partition all rows without overlap, and reject bad fractions."""
    df = _sample_df()
    tr1, va1 = train_val_split(df, val_fraction=0.2, seed=42)
    tr2, va2 = train_val_split(df, val_fraction=0.2, seed=42)

    assert len(va1) == 2
    assert len(tr1) == 8
    pd.testing.assert_frame_equal(tr1, tr2)
    pd.testing.assert_frame_equal(va1, va2)

    # Disjointness and exact row preservation (using unique timestamp column)
    assert set(tr1["timestamp"]).isdisjoint(set(va1["timestamp"]))
    assert set(tr1["timestamp"]) | set(va1["timestamp"]) == set(df["timestamp"])

    for bad_frac in [0.0, 1.0, -0.2, 1.5, float("nan")]:
        with pytest.raises(ValueError):
            train_val_split(df, val_fraction=bad_frac)


def test_build_index_maps_and_encode_leak_free():
    """IDs present in training map to contiguous 0..N-1; unseen IDs map to -1."""
    train_df = pd.DataFrame(
        {"viewer_id": [30, 10, 10], "film_id": [500, 200, 500], "rating": [4.0, 5.0, 3.0]}
    )
    test_df = pd.DataFrame(
        {"viewer_id": [10, 999, 30], "film_id": [200, 500, 888], "rating": [5.0, 2.0, 4.0]}
    )

    v_map, f_map = build_index_maps(train_df)
    assert v_map == {10: 0, 30: 1}
    assert f_map == {200: 0, 500: 1}

    u_te, i_te, r_te = encode_interactions(test_df, v_map, f_map)
    assert np.array_equal(u_te, np.array([0, -1, 1]))
    assert np.array_equal(i_te, np.array([0, 1, -1]))
    assert np.array_equal(r_te, np.array([5.0, 2.0, 4.0]))


def test_pregroup_ratings_correctness_and_rejects_cold_start():
    """pregroup_ratings must group cleanly and reject negative (-1) or out-of-range indices."""
    u = np.array([0, 0, 2], dtype=np.int64)
    i = np.array([1, 2, 1], dtype=np.int64)
    r = np.array([5.0, 3.0, 4.0], dtype=float)

    v_groups, f_groups = pregroup_ratings(u, i, r, num_viewers=3, num_films=3)

    assert np.array_equal(v_groups[0][0], np.array([1, 2]))
    assert np.array_equal(v_groups[0][1], np.array([5.0, 3.0]))
    assert len(v_groups[1][0]) == 0  # viewer 1 has no ratings
    assert np.array_equal(f_groups[1][0], np.array([0, 2]))
    assert len(f_groups[0][0]) == 0  # film 0 has no ratings

    # Reject cold-start (-1) or out-of-bounds indices
    with pytest.raises(ValueError):
        pregroup_ratings(np.array([-1]), np.array([0]), np.array([4.0]), 2, 2)
    with pytest.raises(ValueError):
        pregroup_ratings(np.array([0]), np.array([2]), np.array([4.0]), 2, 2)


def test_film_mean_baseline_hand_calculation_and_unseen_fallback():
    """Verify exact film means, global mean fallback for unseen/zero-count films, and guardrails."""
    # Film 0: [2, 4] -> mean 3.0; Film 1: [5] -> mean 5.0; Film 2: unseen (count 0)
    # Global mean: (2 + 4 + 5) / 3 = 11 / 3
    i_tr = np.array([0, 0, 1], dtype=np.int64)
    r_tr = np.array([2.0, 4.0, 5.0], dtype=float)

    baseline = FilmMeanBaseline()
    with pytest.raises(RuntimeError):
        baseline.predict(np.array([0]))

    baseline.fit(i_tr, r_tr, num_films=3)
    mu = 11.0 / 3.0
    assert np.isclose(baseline.global_mean, mu, atol=1e-12)
    assert np.array_equal(baseline.film_counts, np.array([2, 1, 0]))

    preds = baseline.predict(np.array([0, 1, 2, -1]))
    assert np.allclose(preds, np.array([3.0, 5.0, mu, mu]), atol=1e-12)

    # Guardrails: negative training index or out-of-bounds prediction index
    with pytest.raises(ValueError):
        FilmMeanBaseline().fit(np.array([-1]), np.array([3.0]), num_films=2)
    with pytest.raises(ValueError):
        baseline.predict(np.array([3]))


def test_predict_als_with_fallbacks_all_cases():
    """Verify all cold-start / untrained-factor fallback rules and optional [1, 5] clipping."""
    # 3 viewers (viewer 2 has 0 training ratings), 3 films (film 2 has 0 training ratings)
    u_tr = np.array([0, 0, 1], dtype=np.int64)
    i_tr = np.array([0, 1, 0], dtype=np.int64)
    r_tr = np.array([4.0, 2.0, 5.0], dtype=float)
    # Global mean mu = 11/3; film 0 mean = 4.5; film 1 mean = 2.0; film 2 count = 0

    baseline = FilmMeanBaseline().fit(i_tr, r_tr, num_films=3)
    v_counts = count_observations(u_tr, size=3)

    P = np.array([[2.0, 1.0], [3.0, 2.0], [0.0, 0.0]], dtype=float)
    Q = np.array([[1.0, 1.0], [1.0, -1.0], [0.0, 0.0]], dtype=float)
    # Dot products:
    #   (0, 0) -> 3.0
    #   (1, 0) -> 5.0
    #   (1, 1) -> 1.0
    #   (0, 1) -> 1.0
    # Test pairs covering all cases:
    #   0: (0, 0)   -> both trained -> 3.0
    #   1: (-1, 0)  -> unseen viewer, trained film -> film 0 mean (4.5)
    #   2: (0, -1)  -> trained viewer, unseen film -> global mean (11/3)
    #   3: (-1, -1) -> both unseen -> global mean (11/3)
    #   4: (2, 1)   -> indexed viewer with count=0, trained film -> film 1 mean (2.0)
    #   5: (0, 2)   -> trained viewer, indexed film with count=0 -> global mean (11/3)
    u_test = np.array([0, -1, 0, -1, 2, 0], dtype=np.int64)
    i_test = np.array([0, 0, -1, -1, 1, 2], dtype=np.int64)

    preds = predict_als_with_fallbacks(P, Q, u_test, i_test, baseline, viewer_counts=v_counts)
    expected = np.array([3.0, 4.5, 11.0 / 3.0, 11.0 / 3.0, 2.0, 11.0 / 3.0])
    assert np.allclose(preds, expected, atol=1e-12)

    # Clipping check on an extreme dot product
    P_extreme = np.array([[4.0, 4.0], [-3.0, 0.0], [0.0, 0.0]], dtype=float)
    clipped = predict_als_with_fallbacks(
        P_extreme, Q, np.array([0, 1]), np.array([0, 0]), baseline, viewer_counts=v_counts, clip_range=(1.0, 5.0)
    )
    assert np.allclose(clipped, np.array([5.0, 1.0]), atol=1e-12)


def test_compute_rmse_exact_and_guards_broadcasting():
    """RMSE must match hand calculation and reject 2D broadcasting or empty inputs."""
    y_true = np.array([3.0, 5.0])
    y_pred = np.array([4.0, 2.0])
    # sqrt(((3-4)^2 + (5-2)^2) / 2) = sqrt((1 + 9) / 2) = sqrt(5)
    assert np.isclose(compute_rmse(y_true, y_pred), np.sqrt(5.0), atol=1e-12)

    with pytest.raises(ValueError):
        compute_rmse(y_true, y_pred.reshape(-1, 1))
    with pytest.raises(ValueError):
        compute_rmse(np.array([]), np.array([]))
    with pytest.raises(ValueError):
        compute_rmse(np.array([1.0, np.nan]), np.array([1.0, 2.0]))


def test_stratified_test_rmse_buckets():
    """Unseen films (-1) and low-count films must go to Few; frequent films go to Many."""
    y_true = np.array([4.0, 2.0, 5.0, 3.0])
    y_pred = np.array([3.0, 2.0, 4.0, 5.0])
    i_test = np.array([-1, 0, 1, 1], dtype=np.int64)
    film_counts = np.array([5, 30], dtype=int)  # film 0 -> Few (<20), film 1 -> Many (>=20)

    r_all, r_few, r_many, n_few, n_many = stratified_test_rmse(
        y_true, y_pred, i_test, film_counts, min_count_for_many=20
    )
    assert (n_few, n_many) == (2, 2)
    assert np.isclose(r_few, np.sqrt((1.0 + 0.0) / 2.0), atol=1e-12)
    assert np.isclose(r_many, np.sqrt((1.0 + 4.0) / 2.0), atol=1e-12)
    assert np.isclose(r_all, np.sqrt((1.0 + 0.0 + 1.0 + 4.0) / 4.0), atol=1e-12)


def test_file_loaders_and_recommender_demo(tmp_path):
    """Verify u1.base/u.item loaders and Top-K recommendation logic (seen exclusion + cold-start)."""
    ratings_file = tmp_path / "u1.base"
    ratings_file.write_text("1\t10\t5\t100\n1\t20\t2\t101\n2\t20\t3\t102\n2\t30\t5\t103\n", encoding="utf-8")
    items_file = tmp_path / "u.item"
    items_file.write_text("10|Alpha (1995)|01-Jan-1995\n20|Beta (1995)|01-Jan-1995\n30|Gamma (1995)|01-Jan-1995\n", encoding="latin-1")

    df = load_movielens_split(ratings_file)
    titles = load_movie_titles(items_file)
    assert len(df) == 4
    assert titles[30] == "Gamma (1995)"

    v_map, f_map = build_index_maps(df)
    idx_to_film = {idx: raw for raw, idx in f_map.items()}
    u_tr, i_tr, r_tr = encode_interactions(df, v_map, f_map)
    v_ratings, _ = pregroup_ratings(u_tr, i_tr, r_tr, len(v_map), len(f_map))
    baseline = FilmMeanBaseline().fit(i_tr, r_tr, len(f_map))

    P = np.array([[2.0, 1.0], [1.0, 2.0]], dtype=float)
    Q = np.array([[2.0, 1.0], [0.5, 0.5], [2.0, 0.5]], dtype=float)

    # Known viewer 1 has already seen films 10 and 20 -> only unseen film 30 can be recommended
    seen, recs = recommend_for_viewer(
        1, P, Q, v_map, idx_to_film, v_ratings, baseline, titles, top_k=5, min_film_ratings=1
    )
    assert [t for t, _ in seen] == ["Alpha (1995)", "Beta (1995)"]
    assert len(recs) == 1 and recs[0][0] == "Gamma (1995)"

    # Cold-start viewer 999 -> falls back to top film means
    seen_cold, recs_cold = recommend_for_viewer(
        999, P, Q, v_map, idx_to_film, v_ratings, baseline, titles, top_k=2, min_film_ratings=1
    )
    assert seen_cold == []
    assert len(recs_cold) == 2

    with pytest.raises(ValueError):
        recommend_for_viewer(
            1, P, Q, v_map, idx_to_film, v_ratings, baseline, titles, top_k=0, min_film_ratings=1
        )
