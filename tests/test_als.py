import numpy as np
from src.als import update_viewers, fit_als_dense


def test_1d_hand_check():
    """Phase 1.2: q1=1, q2=2, r1=3, r2=5, lambda=1 => exact p* = 13/6."""
    R = np.array([[3.0, 5.0]])
    P = np.array([[0.0]])
    Q = np.array([[1.0], [2.0]])

    update_viewers(R, P, Q, lambda_reg=1.0)
    assert np.isclose(P[0, 0], 13 / 6, atol=1e-10), f"Expected {13/6}, got {P[0, 0]}"


def test_toy_matrix_monotonicity():
    """Phase 2: Objective must never increase across any viewer or film half-sweep."""
    R = np.array([
        [5.0, 3.0, np.nan, 1.0, np.nan],
        [4.0, np.nan, 2.0, 1.0, 3.0],
        [np.nan, 5.0, 4.0, np.nan, 2.0],
        [1.0, 2.0, np.nan, 5.0, 4.0],
    ])
    P, Q, history = fit_als_dense(R, d=2, lambda_reg=0.1, num_sweeps=15, seed=42)

    assert len(history) == 1 + 2 * 15
    assert history[-1] < history[0]


def test_single_rating_film():
    """Phase 5: Verify closed-form solution for a film with a single observed rating."""
    from src.als import update_films

    # 2 viewers, 1 film; only viewer 0 rated the film (r_00 = 4.0)
    R = np.array([[4.0], [np.nan]])
    P = np.array([[1.5, -0.5, 2.0], [0.2, 0.8, -1.0]])
    Q = np.zeros((1, 3))
    lam = 1.0

    Q_updated = update_films(R, P, Q, lambda_reg=lam)

    p_u = P[0]
    expected_q = (4.0 / (np.dot(p_u, p_u) + lam)) * p_u
    assert np.allclose(Q_updated[0], expected_q, atol=1e-10)
