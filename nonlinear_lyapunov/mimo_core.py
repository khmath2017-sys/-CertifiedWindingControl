from __future__ import annotations

from fractions import Fraction as Fr
from typing import List

from .verifier import spec_norm_ub, sqrt_ub


def is_pd_rational_ldlt(M: List[List[Fr]]) -> bool:
    """Exact rational LDL^T check for symmetric positive definiteness (M = M^T > 0)."""
    n = len(M)
    if n == 0 or any(len(row) != n for row in M):
        return False
    for i in range(n):
        for j in range(i + 1, n):
            if M[i][j] != M[j][i]:
                return False

    L = [[Fr(0)] * n for _ in range(n)]
    D = [Fr(0)] * n
    for j in range(n):
        L[j][j] = Fr(1)
        s = sum((L[j][k] * L[j][k] * D[k] for k in range(j)), Fr(0))
        D[j] = M[j][j] - s
        if D[j] <= 0:
            return False
        for i in range(j + 1, n):
            s_ij = sum((L[i][k] * L[j][k] * D[k] for k in range(j)), Fr(0))
            L[i][j] = (M[i][j] - s_ij) / D[j]
    return True


def mat_mul(A: List[List[Fr]], B: List[List[Fr]]) -> List[List[Fr]]:
    """Exact rational matrix multiplication A * B."""
    n, m, p = len(A), len(B), len(B[0])
    return [[sum((A[i][k] * B[k][j] for k in range(m)), Fr(0)) for j in range(p)] for i in range(n)]


def mat_transpose(A: List[List[Fr]]) -> List[List[Fr]]:
    """Exact matrix transpose A^T."""
    return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]


def frobenius_ub(A: List[List[Fr]]) -> Fr:
    """Exact rational upper bound on Frobenius norm ||A||_F."""
    return sqrt_ub(sum((x * x for row in A for x in row), Fr(0)))


def lyapunov_decay_margin(A: List[List[Fr]], P: List[List[Fr]], gamma: Fr) -> List[List[Fr]]:
    """Compute exact symmetric matrix Q_margin = -(A^T P + P A + gamma * I)."""
    n = len(P)
    ATP = mat_mul(mat_transpose(A), P)
    PA = mat_mul(P, A)
    return [
        [-ATP[i][j] - PA[i][j] - (gamma if i == j else Fr(0)) for j in range(n)]
        for i in range(n)
    ]


def min_eigenvalue_lb_ldlt(P: List[List[Fr]], iters: int = 24) -> Fr:
    """
    Certify a positive rational lower bound lam_min > 0 on lambda_min(P)
    via binary search and exact rational LDL^T verification of (P - lam * I) > 0.
    """
    if not is_pd_rational_ldlt(P):
        return Fr(0)
    n = len(P)
    hi = min(P[i][i] for i in range(n))
    lo = Fr(0)
    for _ in range(iters):
        mid = (lo + hi) / 2
        shifted = [[P[i][j] - (mid if i == j else Fr(0)) for j in range(n)] for i in range(n)]
        if is_pd_rational_ldlt(shifted):
            lo = mid
        else:
            hi = mid
    return lo


def mimo_eps_nn_bound(Ws: List[List[List[Fr]]], r: Fr) -> Fr:
    """
    Rigorous rational Lipschitz remainder bound for a multi-input, multi-output
    tanh MLP on ||x||_2 <= r:
        ||NN(x) - NN(0) - J(0)x||_2 <= eps_nn * ||x||_2.
    """
    norms = [spec_norm_ub(W) for W in Ws]
    prod = Fr(1)
    for n in norms:
        prod *= n
    dz, tot = Fr(r), Fr(0)
    for n in norms[:-1]:
        dz = n * dz
        tot += dz
    return Fr(77, 100) * prod * tot
