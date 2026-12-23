"""
Core Ridge-Regularised Alternating Least Squares (ALS) Solvers.

Covers:
  - Phase 1: Regularised objective and exact closed-form ridge updates
  - Phase 2: Dense toy-matrix ALS with half-sweep monotonicity checks
  - Phase 3/4: Sparse pre-grouped ALS solver for MovieLens 100K

Objective minimised strictly over observed viewer-film pairs Omega:
    J(P, Q) = sum_{(u, i) in Omega} (r_ui - p_u^T q_i)^2
              + lambda * (||P||_F^2 + ||Q||_F^2),    lambda > 0.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

MONOTONICITY_TOL = 1e-10


# ---------------------------------------------------------------------------
# Internal input validation helpers
# ---------------------------------------------------------------------------

def _validate_lambda(lambda_reg: float) -> float:
    """Ensure the ridge penalty is strictly positive and finite."""
    if (
        isinstance(lambda_reg, bool)
        or not isinstance(lambda_reg, (int, float, np.number))
        or not np.isfinite(lambda_reg)
        or lambda_reg <= 0
    ):
        raise ValueError(f"lambda_reg must be a finite number > 0, got {lambda_reg!r}.")
    return float(lambda_reg)


def _validate_tol(tol: float | None) -> float | None:
    """Ensure optional convergence tolerance is a finite non-negative scalar."""
    if tol is None:
        return None
    if (
        isinstance(tol, bool)
        or not isinstance(tol, (int, float, np.number))
        or not np.isfinite(tol)
        or tol < 0
    ):
        raise ValueError(f"tol must be a finite number >= 0, got {tol!r}.")
    return float(tol)


def _validate_positive_int(value: int, name: str) -> int:
    """Ensure integer hyperparameters such as d or num_sweeps are >= 1."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}.")
    return int(value)


def _validate_factor_matrix(mat: np.ndarray, name: str) -> None:
    """Ensure factor matrices are 2D floating-point arrays (prevents silent int truncation)."""
    if not isinstance(mat, np.ndarray) or mat.ndim != 2:
        raise ValueError(f"{name} must be a 2D numpy array.")
    if not np.issubdtype(mat.dtype, np.floating):
        raise TypeError(
            f"{name} must have a floating-point dtype to avoid silent truncation, got {mat.dtype}."
        )


def _validate_dense_inputs(R: np.ndarray, P: np.ndarray, Q: np.ndarray) -> None:
    """Validate shapes and dtypes for dense rating matrix and factor matrices."""
    if not isinstance(R, np.ndarray) or R.ndim != 2:
        raise ValueError("R must be a 2D numpy array.")
    if not np.issubdtype(R.dtype, np.number):
        raise TypeError(f"R must have a numeric dtype, got {R.dtype}.")
    if np.isinf(R).any():
        raise ValueError("R must not contain +/-inf; use np.nan for missing ratings.")
    _validate_factor_matrix(P, "P")
    _validate_factor_matrix(Q, "Q")

    num_viewers, num_films = R.shape
    if P.shape[0] != num_viewers:
        raise ValueError(f"P has {P.shape[0]} rows, expected {num_viewers} to match R.")
    if Q.shape[0] != num_films:
        raise ValueError(f"Q has {Q.shape[0]} rows, expected {num_films} to match R.")
    if P.shape[1] != Q.shape[1] or P.shape[1] < 1:
        raise ValueError(
            f"P and Q must share latent dimension d >= 1, got {P.shape[1]} and {Q.shape[1]}."
        )


def _validate_sparse_group(
    indices: np.ndarray,
    ratings: np.ndarray,
    max_index: int,
    group_label: str,
) -> None:
    """Ensure sparse group arrays are 1D, aligned, finite, and free of negative/out-of-range indices."""
    if indices.ndim != 1 or ratings.ndim != 1 or len(indices) != len(ratings):
        raise ValueError(f"{group_label}: indices and ratings must be 1D arrays of equal length.")
    if len(indices) == 0:
        return
    if not np.issubdtype(indices.dtype, np.integer):
        raise TypeError(f"{group_label}: indices must have integer dtype, got {indices.dtype}.")
    if np.any(indices < 0) or np.any(indices >= max_index):
        raise ValueError(
            f"{group_label}: index out of bounds [0, {max_index}). "
            "Cold-start (-1) entries must not be passed to the ALS solver."
        )
    if not np.all(np.isfinite(ratings)):
        raise ValueError(f"{group_label}: ratings must all be finite.")


# ---------------------------------------------------------------------------
# Phase 1 & 2: Dense Ridge ALS solver (for 1D check and toy matrices)
# ---------------------------------------------------------------------------

def compute_objective(
    R: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    lambda_reg: float,
) -> float:
    """
    Evaluate the global Ridge ALS objective strictly over observed (non-NaN) entries of R:
        J(P, Q) = sum_{(u, i) in Omega} (r_ui - p_u^T q_i)^2 + lambda * (||P||_F^2 + ||Q||_F^2).
    """
    lam = _validate_lambda(lambda_reg)
    _validate_dense_inputs(R, P, Q)

    observed = ~np.isnan(R)
    preds = P @ Q.T
    sq_err = np.sum((R[observed] - preds[observed]) ** 2)
    reg = lam * (np.sum(P ** 2) + np.sum(Q ** 2))
    return float(sq_err + reg)


def update_viewers(
    R: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    lambda_reg: float,
) -> np.ndarray:
    """
    Fix film factors Q and solve the exact d x d ridge system for each viewer u:
        (Q_{Omega_u}^T Q_{Omega_u} + lambda * I_d) p_u = Q_{Omega_u}^T r_u.

    Updates P in place and returns it.
    """
    lam = _validate_lambda(lambda_reg)
    _validate_dense_inputs(R, P, Q)

    d = Q.shape[1]
    reg_eye = lam * np.eye(d, dtype=float)

    for u in range(P.shape[0]):
        films = np.where(~np.isnan(R[u]))[0]
        if len(films) == 0:
            # With no observed ratings, lambda * ||p_u||^2 is minimised uniquely at 0.
            P[u] = 0.0
            continue
        Q_u = Q[films]
        r_u = R[u, films]
        A = Q_u.T @ Q_u + reg_eye
        b = Q_u.T @ r_u
        P[u] = np.linalg.solve(A, b)

    return P


def update_films(
    R: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    lambda_reg: float,
) -> np.ndarray:
    """
    Fix viewer factors P and solve the exact d x d ridge system for each film i:
        (P_{Omega_i}^T P_{Omega_i} + lambda * I_d) q_i = P_{Omega_i}^T r_i.

    Updates Q in place and returns it.
    """
    lam = _validate_lambda(lambda_reg)
    _validate_dense_inputs(R, P, Q)

    d = P.shape[1]
    reg_eye = lam * np.eye(d, dtype=float)

    for i in range(Q.shape[0]):
        viewers = np.where(~np.isnan(R[:, i]))[0]
        if len(viewers) == 0:
            # With no observed ratings, lambda * ||q_i||^2 is minimised uniquely at 0.
            Q[i] = 0.0
            continue
        P_i = P[viewers]
        r_i = R[viewers, i]
        A = P_i.T @ P_i + reg_eye
        b = P_i.T @ r_i
        Q[i] = np.linalg.solve(A, b)

    return Q


def fit_als_dense(
    R: np.ndarray,
    d: int = 2,
    lambda_reg: float = 0.5,
    num_sweeps: int = 15,
    seed: int = 42,
    tol: float | None = None,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """
    Run alternating exact viewer and film ridge updates on a dense matrix R (NaN = missing).

    Records the objective before optimisation and after every half-sweep, raising a
    RuntimeError if monotonicity is ever violated beyond numerical tolerance.
    """
    if not isinstance(R, np.ndarray) or R.ndim != 2 or R.shape[0] == 0 or R.shape[1] == 0:
        raise ValueError("R must be a non-empty 2D numpy array.")
    d = _validate_positive_int(d, "d")
    num_sweeps = _validate_positive_int(num_sweeps, "num_sweeps")
    lam = _validate_lambda(lambda_reg)
    tol_val = _validate_tol(tol)

    R_float = np.asarray(R, dtype=float)
    if np.isinf(R_float).any():
        raise ValueError("R must not contain +/-inf; use np.nan for missing ratings.")
    rng = np.random.default_rng(seed)
    num_viewers, num_films = R_float.shape

    P = rng.normal(0.0, 0.1, size=(num_viewers, d))
    Q = rng.normal(0.0, 0.1, size=(num_films, d))

    history = [compute_objective(R_float, P, Q, lam)]

    for sweep in range(1, num_sweeps + 1):
        prev_sweep_obj = history[-1]

        update_viewers(R_float, P, Q, lam)
        obj_after_viewers = compute_objective(R_float, P, Q, lam)
        if obj_after_viewers > history[-1] + MONOTONICITY_TOL:
            raise RuntimeError(
                f"Objective increased after viewer update (sweep {sweep}): "
                f"{history[-1]:.10f} -> {obj_after_viewers:.10f}"
            )
        history.append(obj_after_viewers)

        update_films(R_float, P, Q, lam)
        obj_after_films = compute_objective(R_float, P, Q, lam)
        if obj_after_films > history[-1] + MONOTONICITY_TOL:
            raise RuntimeError(
                f"Objective increased after film update (sweep {sweep}): "
                f"{history[-1]:.10f} -> {obj_after_films:.10f}"
            )
        history.append(obj_after_films)

        if tol_val is not None and abs(prev_sweep_obj - obj_after_films) <= tol_val:
            break

    return P, Q, history


# ---------------------------------------------------------------------------
# Phase 3 & 4: Sparse pre-grouped Ridge ALS solver (for MovieLens 100K)
# ---------------------------------------------------------------------------

def compute_objective_sparse(
    viewer_ratings: Sequence[tuple[np.ndarray, np.ndarray]],
    P: np.ndarray,
    Q: np.ndarray,
    lambda_reg: float,
) -> float:
    """
    Evaluate the exact global Ridge ALS objective directly from pre-grouped sparse
    viewer ratings in O(|Omega| * d) time without materialising an m x n matrix.
    """
    lam = _validate_lambda(lambda_reg)
    _validate_factor_matrix(P, "P")
    _validate_factor_matrix(Q, "Q")
    if P.shape[1] != Q.shape[1] or P.shape[1] < 1:
        raise ValueError(f"Mismatched latent dimensions: P={P.shape}, Q={Q.shape}.")
    if len(viewer_ratings) != P.shape[0]:
        raise ValueError(
            f"viewer_ratings length ({len(viewer_ratings)}) must match P.shape[0] ({P.shape[0]})."
        )

    num_films = Q.shape[0]
    sq_err = 0.0
    for u, (films, ratings) in enumerate(viewer_ratings):
        _validate_sparse_group(films, ratings, num_films, f"viewer[{u}]")
        if len(films) == 0:
            continue
        preds = Q[films] @ P[u]
        diff = ratings - preds
        sq_err += float(np.dot(diff, diff))

    reg = lam * float(np.sum(P ** 2) + np.sum(Q ** 2))
    return float(sq_err + reg)


def update_viewers_sparse(
    viewer_ratings: Sequence[tuple[np.ndarray, np.ndarray]],
    P: np.ndarray,
    Q: np.ndarray,
    lambda_reg: float,
) -> np.ndarray:
    """
    Fix Q and solve the exact d x d ridge system for each viewer u using pre-grouped
    (film_indices, ratings) arrays. Updates P in place and returns it.
    """
    lam = _validate_lambda(lambda_reg)
    _validate_factor_matrix(P, "P")
    _validate_factor_matrix(Q, "Q")
    if P.shape[1] != Q.shape[1] or P.shape[1] < 1:
        raise ValueError(f"Mismatched latent dimensions: P={P.shape}, Q={Q.shape}.")
    if len(viewer_ratings) != P.shape[0]:
        raise ValueError(
            f"viewer_ratings length ({len(viewer_ratings)}) must match P.shape[0] ({P.shape[0]})."
        )

    d = Q.shape[1]
    num_films = Q.shape[0]
    reg_eye = lam * np.eye(d, dtype=float)

    for u, (films, ratings) in enumerate(viewer_ratings):
        _validate_sparse_group(films, ratings, num_films, f"viewer[{u}]")
        if len(films) == 0:
            P[u] = 0.0
            continue
        Q_u = Q[films]
        A = Q_u.T @ Q_u + reg_eye
        b = Q_u.T @ ratings
        P[u] = np.linalg.solve(A, b)

    return P


def update_films_sparse(
    film_ratings: Sequence[tuple[np.ndarray, np.ndarray]],
    P: np.ndarray,
    Q: np.ndarray,
    lambda_reg: float,
) -> np.ndarray:
    """
    Fix P and solve the exact d x d ridge system for each film i using pre-grouped
    (viewer_indices, ratings) arrays. Updates Q in place and returns it.
    """
    lam = _validate_lambda(lambda_reg)
    _validate_factor_matrix(P, "P")
    _validate_factor_matrix(Q, "Q")
    if P.shape[1] != Q.shape[1] or P.shape[1] < 1:
        raise ValueError(f"Mismatched latent dimensions: P={P.shape}, Q={Q.shape}.")
    if len(film_ratings) != Q.shape[0]:
        raise ValueError(
            f"film_ratings length ({len(film_ratings)}) must match Q.shape[0] ({Q.shape[0]})."
        )

    d = P.shape[1]
    num_viewers = P.shape[0]
    reg_eye = lam * np.eye(d, dtype=float)

    for i, (viewers, ratings) in enumerate(film_ratings):
        _validate_sparse_group(viewers, ratings, num_viewers, f"film[{i}]")
        if len(viewers) == 0:
            Q[i] = 0.0
            continue
        P_i = P[viewers]
        A = P_i.T @ P_i + reg_eye
        b = P_i.T @ ratings
        Q[i] = np.linalg.solve(A, b)

    return Q


def fit_als_sparse(
    viewer_ratings: Sequence[tuple[np.ndarray, np.ndarray]],
    film_ratings: Sequence[tuple[np.ndarray, np.ndarray]],
    num_viewers: int,
    num_films: int,
    d: int = 5,
    lambda_reg: float = 5.0,
    num_sweeps: int = 20,
    seed: int = 42,
    check_monotonicity: bool = True,
    tol: float | None = None,
    return_history: bool = False,
):
    """
    Train Ridge ALS on pre-grouped sparse interactions.

    When check_monotonicity=True (default), verifies that J(P, Q) never increases
    after either half of a sweep. Set return_history=True to also receive the
    half-sweep objective trace.
    """
    num_viewers = _validate_positive_int(num_viewers, "num_viewers")
    num_films = _validate_positive_int(num_films, "num_films")
    d = _validate_positive_int(d, "d")
    num_sweeps = _validate_positive_int(num_sweeps, "num_sweeps")
    lam = _validate_lambda(lambda_reg)
    tol_val = _validate_tol(tol)
    if len(viewer_ratings) != num_viewers:
        raise ValueError(
            f"viewer_ratings length ({len(viewer_ratings)}) != num_viewers ({num_viewers})."
        )
    if len(film_ratings) != num_films:
        raise ValueError(
            f"film_ratings length ({len(film_ratings)}) != num_films ({num_films})."
        )

    rng = np.random.default_rng(seed)
    P = rng.normal(0.0, 0.1, size=(num_viewers, d))
    Q = rng.normal(0.0, 0.1, size=(num_films, d))

    track_obj = check_monotonicity or return_history or (tol_val is not None)
    history: list[float] = []
    if track_obj:
        history.append(compute_objective_sparse(viewer_ratings, P, Q, lam))

    for sweep in range(1, num_sweeps + 1):
        prev_sweep_obj = history[-1] if track_obj else None

        update_viewers_sparse(viewer_ratings, P, Q, lam)
        if track_obj:
            obj_p = compute_objective_sparse(viewer_ratings, P, Q, lam)
            if check_monotonicity and obj_p > history[-1] + MONOTONICITY_TOL:
                raise RuntimeError(
                    f"Sparse objective increased after viewer update (sweep {sweep}): "
                    f"{history[-1]:.10f} -> {obj_p:.10f}"
                )
            history.append(obj_p)

        update_films_sparse(film_ratings, P, Q, lam)
        if track_obj:
            obj_q = compute_objective_sparse(viewer_ratings, P, Q, lam)
            if check_monotonicity and obj_q > history[-1] + MONOTONICITY_TOL:
                raise RuntimeError(
                    f"Sparse objective increased after film update (sweep {sweep}): "
                    f"{history[-1]:.10f} -> {obj_q:.10f}"
                )
            history.append(obj_q)

            if tol_val is not None and prev_sweep_obj is not None:
                if abs(prev_sweep_obj - obj_q) <= tol_val:
                    break

    if return_history:
        return P, Q, history
    return P, Q
