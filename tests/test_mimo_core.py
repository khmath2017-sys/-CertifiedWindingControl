from __future__ import annotations

from fractions import Fraction as Fr

import numpy as np

from nonlinear_lyapunov.mimo_core import (
    frobenius_ub,
    is_pd_rational_ldlt,
    lyapunov_decay_margin,
    mimo_eps_nn_bound,
    min_eigenvalue_lb_ldlt,
)


def test_ldlt_positive_definite_3x3():
    P = [
        [Fr(4), Fr(1), Fr(0)],
        [Fr(1), Fr(3), Fr(1, 2)],
        [Fr(0), Fr(1, 2), Fr(2)],
    ]
    assert is_pd_rational_ldlt(P) is True
    lam_min = min_eigenvalue_lb_ldlt(P)
    assert lam_min > Fr(3, 2)


def test_ldlt_rejects_non_symmetric_and_non_pd():
    non_sym = [
        [Fr(4), Fr(1), Fr(0)],
        [Fr(2), Fr(3), Fr(0)],
        [Fr(0), Fr(0), Fr(2)],
    ]
    assert is_pd_rational_ldlt(non_sym) is False

    singular = [
        [Fr(2), Fr(2), Fr(0)],
        [Fr(2), Fr(2), Fr(0)],
        [Fr(0), Fr(0), Fr(1)],
    ]
    assert is_pd_rational_ldlt(singular) is False

    indefinite = [
        [Fr(2), Fr(0), Fr(0)],
        [Fr(0), Fr(-1), Fr(0)],
        [Fr(0), Fr(0), Fr(3)],
    ]
    assert is_pd_rational_ldlt(indefinite) is False
    assert min_eigenvalue_lb_ldlt(indefinite) == Fr(0)


def test_lyapunov_decay_margin_and_mimo_eps_nn():
    A = [
        [Fr(-2), Fr(1), Fr(0)],
        [Fr(0), Fr(-3), Fr(1)],
        [Fr(0), Fr(0), Fr(-4)],
    ]
    P = [
        [Fr(1), Fr(0), Fr(0)],
        [Fr(0), Fr(1), Fr(0)],
        [Fr(0), Fr(0), Fr(1)],
    ]
    Q_margin = lyapunov_decay_margin(A, P, Fr(1))
    assert is_pd_rational_ldlt(Q_margin) is True

    # 3-input, 2-output tanh network empirical remainder vs certified bound
    W1 = [[Fr(1, 2), Fr(-1, 3), Fr(1, 4)], [Fr(-1, 4), Fr(2, 5), Fr(1, 5)]]
    W2 = [[Fr(3, 5), Fr(-2, 5)], [Fr(1, 5), Fr(4, 5)]]
    r = Fr(1, 10)
    eps = mimo_eps_nn_bound([W1, W2], r)
    assert eps > 0

    W1_np = np.array([[float(x) for x in row] for row in W1])
    W2_np = np.array([[float(x) for x in row] for row in W2])
    J0 = W2_np @ W1_np
    rng = np.random.default_rng(123)
    for _ in range(100):
        x = rng.normal(size=3)
        x = x / np.linalg.norm(x) * float(r)
        nn_x = W2_np @ np.tanh(W1_np @ x)
        rem = np.linalg.norm(nn_x - J0 @ x)
        assert rem <= float(eps) * np.linalg.norm(x)
    assert frobenius_ub(P) > Fr(17, 10)
