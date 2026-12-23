"""
Phase 1: 1D Analytical Hand-Check Verification.

Problem from the Project 12 brief:
    Two film factors q_1 = 1, q_2 = 2; viewer ratings r_1 = 3, r_2 = 5; penalty lambda = 1.
    Minimise J(p) = (3 - p)^2 + (5 - 2p)^2 + p^2 = 6p^2 - 26p + 34.

Exact hand solution:
    J'(p) = 12p - 26 = 0  ==>  p* = 13 / 6  (approx 2.166667),  J''(p) = 12 > 0.

This script verifies both dense and sparse viewer updates against p* = 13/6.
"""

from __future__ import annotations

import numpy as np

from src.als import compute_objective, update_viewers, update_viewers_sparse


def verify_1d_hand_check() -> None:
    q = np.array([[1.0], [2.0]], dtype=float)
    r = np.array([[3.0, 5.0]], dtype=float)
    lam = 1.0

    # Analytical solution
    p_unregularised = (1.0 * 3.0 + 2.0 * 5.0) / (1.0 ** 2 + 2.0 ** 2)
    p_exact = 13.0 / 6.0

    # Dense solver check
    P_dense = np.array([[0.0]], dtype=float)
    update_viewers(r, P_dense, q, lambda_reg=lam)

    # Sparse solver check
    viewer_ratings = [(np.array([0, 1], dtype=np.int64), np.array([3.0, 5.0], dtype=float))]
    P_sparse = np.array([[0.0]], dtype=float)
    update_viewers_sparse(viewer_ratings, P_sparse, q, lambda_reg=lam)

    err_dense = abs(P_dense[0, 0] - p_exact)
    err_sparse = abs(P_sparse[0, 0] - p_exact)

    if err_dense > 1e-12 or err_sparse > 1e-12:
        raise RuntimeError(
            f"1D hand-check mismatch: dense={P_dense[0, 0]}, sparse={P_sparse[0, 0]}, exact={p_exact}"
        )

    # Objective J_viewer(p) at optimal p* (excluding film penalty lambda*||Q||^2 = 5)
    j_total = compute_objective(r, P_dense, q, lambda_reg=lam)
    j_viewer_only = j_total - lam * float(np.sum(q ** 2))
    j_expected = 6.0 * (p_exact ** 2) - 26.0 * p_exact + 34.0

    print("Phase 1: 1D Analytical Hand-Check")
    print("-" * 46)
    print(f"Film factors q       : [1, 2]")
    print(f"Observed ratings r   : [3, 5], lambda = {lam}")
    print(f"Unregularised p (l=0): {p_unregularised:.6f} (13/5)")
    print(f"Exact ridge p* (l=1) : {p_exact:.10f} (13/6)")
    print(f"Dense solver p*      : {P_dense[0, 0]:.10f} (abs err = {err_dense:.2e})")
    print(f"Sparse solver p*     : {P_sparse[0, 0]:.10f} (abs err = {err_sparse:.2e})")
    print(f"Viewer objective J(p*): {j_viewer_only:.10f} (exact = {j_expected:.10f})")
    print("Status               : PASSED (ridge shrinkage confirmed: 2.6000 -> 2.1667)")


if __name__ == "__main__":
    verify_1d_hand_check()
