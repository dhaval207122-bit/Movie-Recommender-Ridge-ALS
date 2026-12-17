import numpy as np


def compute_objective(R: np.ndarray, P: np.ndarray, Q: np.ndarray, lambda_reg: float) -> float:
    """
    Global Ridge ALS objective strictly over observed (non-NaN) ratings:
    J(P, Q) = sum_{(u,i) in Omega} (r_ui - p_u^T q_i)^2 + lambda * (||P||_F^2 + ||Q||_F^2)
    """
    mask = ~np.isnan(R)
    preds = P @ Q.T
    sq_err = np.sum((R[mask] - preds[mask]) ** 2)
    reg = lambda_reg * (np.sum(P ** 2) + np.sum(Q ** 2))
    return float(sq_err + reg)


def update_viewers(R: np.ndarray, P: np.ndarray, Q: np.ndarray, lambda_reg: float) -> np.ndarray:
    """Fix Q, solve the d x d Ridge system for each viewer u."""
    d = Q.shape[1]
    eye_d = np.eye(d)
    for u in range(P.shape[0]):
        films = np.where(~np.isnan(R[u]))[0]
        if len(films) == 0:
            P[u] = 0.0  # Minimizes lambda * ||p_u||^2 when no ratings exist
            continue
        Q_u = Q[films]
        r_u = R[u, films]
        A = Q_u.T @ Q_u + lambda_reg * eye_d
        b = Q_u.T @ r_u
        P[u] = np.linalg.solve(A, b)
    return P


def update_films(R: np.ndarray, P: np.ndarray, Q: np.ndarray, lambda_reg: float) -> np.ndarray:
    """Fix P, solve the d x d Ridge system for each film i."""
    d = P.shape[1]
    eye_d = np.eye(d)
    for i in range(Q.shape[0]):
        viewers = np.where(~np.isnan(R[:, i]))[0]
        if len(viewers) == 0:
            Q[i] = 0.0
            continue
        P_i = P[viewers]
        r_i = R[viewers, i]
        A = P_i.T @ P_i + lambda_reg * eye_d
        b = P_i.T @ r_i
        Q[i] = np.linalg.solve(A, b)
    return Q


def fit_als_dense(
    R: np.ndarray,
    d: int = 2,
    lambda_reg: float = 0.1,
    num_sweeps: int = 15,
    seed: int = 42,
):
    """Run alternating exact viewer/film updates and record objective at every half-sweep."""
    rng = np.random.default_rng(seed)
    num_viewers, num_films = R.shape
    P = rng.normal(0.0, 0.1, size=(num_viewers, d))
    Q = rng.normal(0.0, 0.1, size=(num_films, d))

    history = [compute_objective(R, P, Q, lambda_reg)]

    for _ in range(num_sweeps):
        update_viewers(R, P, Q, lambda_reg)
        obj_p = compute_objective(R, P, Q, lambda_reg)
        assert obj_p <= history[-1] + 1e-10, f"Objective increased after viewer step: {history[-1]} -> {obj_p}"
        history.append(obj_p)

        update_films(R, P, Q, lambda_reg)
        obj_q = compute_objective(R, P, Q, lambda_reg)
        assert obj_q <= history[-1] + 1e-10, f"Objective increased after film step: {history[-1]} -> {obj_q}"
        history.append(obj_q)

    return P, Q, history

def update_viewers_sparse(
    viewer_ratings: list, P: np.ndarray, Q: np.ndarray, lambda_reg: float
) -> np.ndarray:
    """Fix Q, solve the d x d Ridge system for each viewer u using pre-grouped ratings."""
    d = Q.shape[1]
    reg_eye = lambda_reg * np.eye(d)
    for u, (films, ratings) in enumerate(viewer_ratings):
        if len(films) == 0:
            P[u] = 0.0
            continue
        Q_u = Q[films]
        A = Q_u.T @ Q_u + reg_eye
        b = Q_u.T @ ratings
        P[u] = np.linalg.solve(A, b)
    return P


def update_films_sparse(
    film_ratings: list, P: np.ndarray, Q: np.ndarray, lambda_reg: float
) -> np.ndarray:
    """Fix P, solve the d x d Ridge system for each film i using pre-grouped ratings."""
    d = P.shape[1]
    reg_eye = lambda_reg * np.eye(d)
    for i, (viewers, ratings) in enumerate(film_ratings):
        if len(viewers) == 0:
            Q[i] = 0.0
            continue
        P_i = P[viewers]
        A = P_i.T @ P_i + reg_eye
        b = P_i.T @ ratings
        Q[i] = np.linalg.solve(A, b)
    return Q


def fit_als_sparse(
    viewer_ratings: list,
    film_ratings: list,
    num_viewers: int,
    num_films: int,
    d: int = 5,
    lambda_reg: float = 5.0,
    num_sweeps: int = 15,
    seed: int = 42,
):
    """Train Ridge ALS on pre-grouped sparse MovieLens interactions."""
    rng = np.random.default_rng(seed)
    P = rng.normal(0.0, 0.1, size=(num_viewers, d))
    Q = rng.normal(0.0, 0.1, size=(num_films, d))

    for _ in range(num_sweeps):
        update_viewers_sparse(viewer_ratings, P, Q, lambda_reg)
        update_films_sparse(film_ratings, P, Q, lambda_reg)

    return P, Q
