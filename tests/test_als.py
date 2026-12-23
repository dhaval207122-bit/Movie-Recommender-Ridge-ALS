"""Unit tests for Phase 1, Phase 2, and Phase 5 Ridge ALS solver mathematics and invariants."""

import numpy as np
import pytest

from src.als import (
    compute_objective,
    compute_objective_sparse,
    fit_als_dense,
    fit_als_sparse,
    update_films,
    update_films_sparse,
    update_viewers,
    update_viewers_sparse,
)
from src.data import pregroup_ratings


# ---------------------------------------------------------------------------
# Phase 1: Analytical 1D hand-check & objective correctness
# ---------------------------------------------------------------------------

def test_1d_hand_check_dense_and_sparse():
    """q1=1, q2=2, r1=3, r2=5, lambda=1 => exact p* = 13/6 for both dense and sparse solvers."""
    R = np.array([[3.0, 5.0]], dtype=float)
    Q = np.array([[1.0], [2.0]], dtype=float)
    expected = 13.0 / 6.0

    # Dense viewer update
    P_dense = np.array([[0.0]], dtype=float)
    update_viewers(R, P_dense, Q, lambda_reg=1.0)
    assert np.isclose(P_dense[0, 0], expected, atol=1e-12)

    # Sparse viewer update
    v_ratings = [(np.array([0, 1], dtype=np.int64), np.array([3.0, 5.0], dtype=float))]
    P_sparse = np.array([[0.0]], dtype=float)
    update_viewers_sparse(v_ratings, P_sparse, Q, lambda_reg=1.0)
    assert np.isclose(P_sparse[0, 0], expected, atol=1e-12)

    # Symmetry check on film updates (transpose of the same 1D problem)
    Q_sym_dense = np.array([[0.0]], dtype=float)
    update_films(R.T, Q, Q_sym_dense, lambda_reg=1.0)
    assert np.isclose(Q_sym_dense[0, 0], expected, atol=1e-12)

    Q_sym_sparse = np.array([[0.0]], dtype=float)
    update_films_sparse(v_ratings, Q, Q_sym_sparse, lambda_reg=1.0)
    assert np.isclose(Q_sym_sparse[0, 0], expected, atol=1e-12)

    # Ridge shrinkage sanity check: 13/6 < unregularised 13/5
    assert P_dense[0, 0] < 13.0 / 5.0


def test_compute_objective_ignores_nans_and_matches_sparse():
    """Objective must sum error strictly over observed entries and match sparse calculation."""
    R = np.array([[3.0, np.nan], [np.nan, 4.0]], dtype=float)
    P = np.array([[1.0, 2.0], [-1.0, 0.5]], dtype=float)
    Q = np.array([[0.5, 1.0], [2.0, -1.0]], dtype=float)
    lam = 0.5

    # Hand calculation:
    #   (0, 0): p_0^T q_0 = 1*0.5 + 2*1 = 2.5 -> (3 - 2.5)^2 = 0.25
    #   (1, 1): p_1^T q_1 = -1*2 + 0.5*(-1) = -2.5 -> (4 - (-2.5))^2 = 42.25
    #   ||P||^2 = 1 + 4 + 1 + 0.25 = 6.25; ||Q||^2 = 0.25 + 1 + 4 + 1 = 6.25
    #   J = 42.5 + 0.5 * (6.25 + 6.25) = 48.75
    expected = 48.75

    obj_dense = compute_objective(R, P, Q, lambda_reg=lam)
    rows, cols = np.where(~np.isnan(R))
    v_ratings, _ = pregroup_ratings(rows, cols, R[rows, cols], 2, 2)
    obj_sparse = compute_objective_sparse(v_ratings, P, Q, lambda_reg=lam)

    assert np.isclose(obj_dense, expected, atol=1e-12)
    assert np.isclose(obj_sparse, expected, atol=1e-12)


def test_solver_input_validation_and_edge_cases():
    """Invalid lambda, d, integer factor arrays, mismatched shapes, and negative indices must fail."""
    R = np.array([[3.0, 5.0]], dtype=float)
    P = np.array([[0.0]], dtype=float)
    Q = np.array([[1.0], [2.0]], dtype=float)

    for bad_lam in [0.0, -1.0, float("nan"), float("inf"), True, "1.0", None]:
        with pytest.raises(ValueError):
            update_viewers(R, P.copy(), Q, lambda_reg=bad_lam)
        with pytest.raises(ValueError):
            compute_objective(R, P, Q, lambda_reg=bad_lam)

    # +/-inf in R must be rejected (missing values must be np.nan)
    with pytest.raises(ValueError):
        compute_objective(np.array([[3.0, np.inf]]), P, Q, lambda_reg=1.0)

    # Integer factor arrays must be rejected (prevent silent truncation)
    with pytest.raises(TypeError):
        update_viewers(R, np.zeros((1, 1), dtype=int), Q, lambda_reg=1.0)
    with pytest.raises(TypeError):
        update_films(R, P, np.zeros((2, 1), dtype=int), lambda_reg=1.0)

    # Bad hyperparameters in fit_als_dense
    with pytest.raises(ValueError):
        fit_als_dense(R, d=0, lambda_reg=1.0)
    with pytest.raises(ValueError):
        fit_als_dense(R, d=1, lambda_reg=1.0, num_sweeps=0)

    # Negative cold-start index must be rejected in sparse updates
    bad_group = [(np.array([-1], dtype=np.int64), np.array([3.0], dtype=float))]
    with pytest.raises(ValueError):
        update_viewers_sparse(bad_group, P.copy(), Q, lambda_reg=1.0)


# ---------------------------------------------------------------------------
# Phase 2: Toy matrix monotonicity, dense/sparse equivalence & zero-rating rows
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("d,lam,seed", [(1, 0.5, 0), (2, 0.5, 42), (3, 1.0, 7)])
def test_toy_matrix_monotonicity_every_half_sweep(d, lam, seed):
    """Objective must be non-increasing across EVERY viewer and film half-sweep."""
    R = np.array(
        [
            [5.0, 4.0, np.nan, 1.0, 2.0],
            [4.0, np.nan, 2.0, 1.0, 3.0],
            [np.nan, 4.0, 5.0, 2.0, np.nan],
            [1.0, 2.0, np.nan, 5.0, 4.0],
        ],
        dtype=float,
    )
    _, _, history = fit_als_dense(R, d=d, lambda_reg=lam, num_sweeps=15, seed=seed)

    assert len(history) == 1 + 2 * 15
    assert history[-1] < history[0]
    for prev_val, next_val in zip(history[:-1], history[1:]):
        assert next_val <= prev_val + 1e-10


def test_dense_and_sparse_als_exact_equivalence():
    """Dense and sparse ALS solvers must yield identical P, Q, and half-sweep objective traces."""
    R = np.array(
        [
            [5.0, 4.0, np.nan, 1.0, 2.0],
            [4.0, np.nan, 2.0, 1.0, 3.0],
            [np.nan, 4.0, 5.0, 2.0, np.nan],
            [1.0, 2.0, np.nan, 5.0, 4.0],
        ],
        dtype=float,
    )
    rows, cols = np.where(~np.isnan(R))
    v_ratings, f_ratings = pregroup_ratings(rows, cols, R[rows, cols], R.shape[0], R.shape[1])

    P_d, Q_d, hist_d = fit_als_dense(R, d=2, lambda_reg=0.5, num_sweeps=10, seed=42)
    P_s, Q_s, hist_s = fit_als_sparse(
        v_ratings,
        f_ratings,
        R.shape[0],
        R.shape[1],
        d=2,
        lambda_reg=0.5,
        num_sweeps=10,
        seed=42,
        check_monotonicity=True,
        return_history=True,
    )

    assert np.allclose(P_d, P_s, atol=1e-10)
    assert np.allclose(Q_d, Q_s, atol=1e-10)
    assert np.allclose(hist_d, hist_s, atol=1e-10)


def test_zero_rating_viewer_and_film_collapse_to_zero():
    """A viewer or film with 0 observed ratings must be set to 0 without breaking monotonicity."""
    R = np.array(
        [
            [5.0, 3.0, np.nan],
            [4.0, 2.0, np.nan],
            [np.nan, np.nan, np.nan],  # viewer 2 has 0 ratings; film 2 has 0 ratings
        ],
        dtype=float,
    )
    P, Q, history = fit_als_dense(R, d=2, lambda_reg=1.0, num_sweeps=5, seed=123)

    assert np.allclose(P[2], 0.0, atol=1e-12)
    assert np.allclose(Q[2], 0.0, atol=1e-12)
    for prev_val, next_val in zip(history[:-1], history[1:]):
        assert next_val <= prev_val + 1e-10


# ---------------------------------------------------------------------------
# Phase 5: Single-rating film positive definiteness, closed form & orthogonality
# ---------------------------------------------------------------------------

def test_single_rating_film_closed_form_and_orthogonality():
    """Verify PD eigenvalues, exact closed-form q_i*, shrinkage, and 0 prediction for v _|_ p_u."""
    p_u = np.array([1.5, -0.5, 2.0], dtype=float)
    r_ui = 4.0
    lam = 1.0

    # Strict positive definiteness check
    A = np.outer(p_u, p_u) + lam * np.eye(3)
    eigvals = np.linalg.eigvalsh(A)
    assert np.all(eigvals > 0.0)
    assert np.allclose(eigvals, np.sort([lam, lam, float(np.dot(p_u, p_u)) + lam]), atol=1e-12)

    # Dense and sparse solver check against closed form
    R = np.array([[r_ui], [np.nan]], dtype=float)
    P = np.vstack([p_u, np.array([0.2, 0.8, -1.0])])
    Q_dense = np.zeros((1, 3), dtype=float)
    update_films(R, P, Q_dense, lambda_reg=lam)

    f_ratings = [(np.array([0], dtype=np.int64), np.array([r_ui], dtype=float))]
    Q_sparse = np.zeros((1, 3), dtype=float)
    update_films_sparse(f_ratings, P, Q_sparse, lambda_reg=lam)

    expected_q = (r_ui / (float(np.dot(p_u, p_u)) + lam)) * p_u
    assert np.allclose(Q_dense[0], expected_q, atol=1e-12)
    assert np.allclose(Q_sparse[0], expected_q, atol=1e-12)

    # Ridge deliberately under-fits a lone rating: p_u^T q_i* < r_ui
    assert float(np.dot(p_u, Q_dense[0])) < r_ui

    # Orthogonal viewer gets exactly 0 prediction
    v_orth = np.array([1.0, 3.0, 0.0], dtype=float)
    assert np.isclose(np.dot(v_orth, p_u), 0.0, atol=1e-12)
    assert np.isclose(np.dot(v_orth, Q_dense[0]), 0.0, atol=1e-12)
