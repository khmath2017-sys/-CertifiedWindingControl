from __future__ import annotations

import datetime as dt
import json
from fractions import Fraction as Fr
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .gfm_inverter_verifier import (
    GFM_SCHEMA_VERSION,
    GFM_SYSTEM_TYPE,
    GFM_TOOL_VERSION,
    trusted_check_gfm,
)
from .train_and_certify import weights_to_fr
from .verifier import compute_certificate_hash


def solve_continuous_lyapunov_num(A_np: np.ndarray, Q_np: np.ndarray) -> List[List[Fr]]:
    """
    Untrusted numerical solver for A^T P + P A = -Q using Kronecker product
    (I_n kron A^T + A^T kron I_n) vec(P) = -vec(Q), rounded to exact rationals.
    """
    n = A_np.shape[0]
    I_n = np.eye(n)
    kron_sys = np.kron(I_n, A_np.T) + np.kron(A_np.T, I_n)
    vec_p = np.linalg.solve(kron_sys, -Q_np.reshape(-1, order="F"))
    P_num = vec_p.reshape((n, n), order="F")
    P_sym = 0.5 * (P_num + P_num.T)
    return [[Fr(int(round(float(P_sym[i, j]) * 10000)), 10000) for j in range(n)] for i in range(n)]


def actual_nn_jacobian_num(Ws_np: List[np.ndarray], bs_np: List[np.ndarray]) -> np.ndarray:
    """Compute actual Jacobian J(0) of the trained tanh MLP at x = 0."""
    a = np.zeros(Ws_np[0].shape[1], dtype=np.float64)
    J = np.eye(len(a), dtype=np.float64)
    for W, b in zip(Ws_np[:-1], bs_np[:-1]):
        z = W.astype(np.float64) @ a + b.astype(np.float64)
        a = np.tanh(z)
        sech2 = 1.0 - a * a
        J = (sech2[:, None] * W.astype(np.float64)) @ J
    return Ws_np[-1].astype(np.float64) @ J


def train_gfm_controller(
    hidden: int = 16,
    seed: int = 7,
    steps: int = 1800,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Untrusted trainer for a 3-state, 2-output tanh GFM inverter controller."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-0.12, 0.12, size=(3000, 3)).astype(np.float32)
    K = np.array(
        [
            [-2.5, -3.5, -0.5],
            [-0.5, -0.3, -3.0],
        ],
        dtype=np.float32,
    )
    Y = (X @ K.T).astype(np.float32)

    W1 = rng.normal(0.0, 0.25, size=(hidden, 3)).astype(np.float32)
    b1 = np.zeros(hidden, dtype=np.float32)
    W2 = rng.normal(0.0, 0.25, size=(2, hidden)).astype(np.float32)
    b2 = np.zeros(2, dtype=np.float32)

    lr = np.float32(5e-2)

    N = np.float32(len(X))
    for _ in range(steps):
        z1 = X @ W1.T + b1
        h1 = np.tanh(z1)
        pred = h1 @ W2.T + b2
        err = (pred - Y) * (np.float32(2.0) / N)
        dW2 = err.T @ h1
        db2 = err.sum(axis=0)
        dh1 = (err @ W2) * (np.float32(1.0) - h1 * h1)
        dW1 = dh1.T @ X
        db1 = dh1.sum(axis=0)
        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2
    b1.fill(0.0)
    b2.fill(0.0)
    return [W1, W2], [b1, b2]
    
def find_max_gfm_radius(
    Ws: List[List[List[Fr]]],
    bs: List[List[Fr]],
    P_cand: List[List[Fr]],
    plant: Dict[str, Fr],
    delta_impl: Fr,
    u_max: List[Fr],
    r_hi: Fr = Fr(1, 5),
    iters: int = 16,
) -> Optional[Fr]:
    """Find a valid GFM radius inside the feasibility window and refine upward."""
    candidates = [
        Fr(1, 20),
        Fr(1, 30),
        Fr(1, 40),
        Fr(1, 50),
        Fr(1, 75),
        Fr(1, 100),
        Fr(1, 150),
        Fr(1, 200),
        Fr(1, 300),
        Fr(1, 500),
    ]
    lo: Optional[Fr] = None
    hi: Fr = r_hi
    for r_try in candidates:
        if r_try > r_hi:
            continue
        if trusted_check_gfm(Ws, bs, P_cand, plant, r_try, delta_impl, u_max)["ok"]:
            lo = r_try
            break
        hi = r_try

    if lo is None:
        return None

    best: Fr = lo
    for _ in range(iters):
        mid = (lo + hi) / 2
        if trusted_check_gfm(Ws, bs, P_cand, plant, mid, delta_impl, u_max)["ok"]:
            best = mid
            lo = mid
        else:
            hi = mid
    return best




def build_gfm_certificate(
    Ws: List[List[List[Fr]]],
    bs: List[List[Fr]],
    P_cand: List[List[Fr]],
    plant: Dict[str, Fr],
    r: Fr,
    u_max: List[Fr],
    delta_impl: Fr,
    created_utc: Optional[str] = None,
) -> Dict[str, Any]:
    res = trusted_check_gfm(Ws, bs, P_cand, plant, r, delta_impl, u_max)
    if not res["ok"]:
        raise ValueError(f"GFM certificate rejected by TCB: {res['reasons']}")

    timestamp = created_utc or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    cert: Dict[str, Any] = {
        "schema_version": GFM_SCHEMA_VERSION,
        "tool_version": GFM_TOOL_VERSION,
        "system_type": GFM_SYSTEM_TYPE,
        "created_utc": timestamp,
        "plant": {k: str(Fr(v)) for k, v in plant.items()},
        "r": str(Fr(r)),
        "u_max": [str(Fr(u)) for u in u_max],
        "delta_impl": str(Fr(delta_impl)),
        "weights": [[[str(x) for x in row] for row in layer] for layer in Ws],
        "biases": [[str(x) for x in layer] for layer in bs],
        "P": [[str(x) for x in row] for row in P_cand],
        "rho_min": str(res["rho_min"]),
        "c_star": str(res["c_star"]),
        "inner_level": str(res["inner"]),
    }
    cert["sha256"] = compute_certificate_hash(cert)
    return cert


def default_gfm_plant() -> Dict[str, Fr]:
    de = Fr(1, 5)
    Vs, Vg, X0 = Fr(1), Fr(1), Fr(1)
    from mpmath import iv

    from .verifier import iv_bounds, iv_q

    iv.dps = 60
    s_lo, s_hi = iv_bounds(iv.sin(iv_q(de)))
    c_lo, c_hi = iv_bounds(iv.cos(iv_q(de)))
    sin0 = (s_lo + s_hi) / 2
    cos0 = (c_lo + c_hi) / 2
    return {
            "M0": Fr(1),
        "dM": Fr(1, 2000),
        "D0": Fr(2),
        "dD": Fr(1, 2000),
        "X0": X0,
        "dX": Fr(1, 2000),
        "Vg": Vg,
        "Vs": Vs,
        "delta_eq": de,
        "tau_v": Fr(1),
        "kq": Fr(1, 2),
        "P_star": Vs * Vg * sin0 / X0,
        "Q_star": (Vs * Vs - Vs * Vg * cos0) / X0,
        "w_max": Fr(1, 5000),
    }


def generate_reference_gfm(out_path: str = "artifacts/reference_gfm_certificate.json") -> Dict[str, Any]:
    plant = default_gfm_plant()
    Ws_np, bs_np = train_gfm_controller()
    Ws, bs = weights_to_fr(Ws_np, bs_np)

    J0 = actual_nn_jacobian_num(Ws_np, bs_np)
    de = float(plant["delta_eq"])
    X0 = float(plant["X0"])
    M0 = float(plant["M0"])
    D0 = float(plant["D0"])
    tau_v = float(plant["tau_v"])
    kq = float(plant["kq"])
    K_pd, K_pv = np.cos(de) / X0, np.sin(de) / X0
    K_qd, K_qv = np.sin(de) / X0, (2.0 - np.cos(de)) / X0
    A_num = np.array(
        [
            [0.0, 1.0, 0.0],
            [(-K_pd + J0[0, 0]) / M0, (-D0 + J0[0, 1]) / M0, (-K_pv + J0[0, 2]) / M0],
            [(-kq * K_qd + J0[1, 0]) / tau_v, J0[1, 1] / tau_v, (-1.0 - kq * K_qv + J0[1, 2]) / tau_v],
        ]
    )
    P_cand = solve_continuous_lyapunov_num(A_num, 0.65 * np.eye(3))
    r_star = find_max_gfm_radius(Ws, bs, P_cand, plant, Fr(1, 10000), [Fr(2), Fr(2)])
    if r_star is None:
        raise RuntimeError("Failed to find positive certified radius for trained GFM controller")
    r_cert = r_star * Fr(4, 5)
    cert = build_gfm_certificate(
        Ws,
        bs,
        P_cand,
        plant,
        r=r_cert,
        u_max=[Fr(2), Fr(2)],
        delta_impl=Fr(1, 10000),
        created_utc="2026-12-22T00:00:00Z",
    )
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(cert, f, indent=2)
    return cert

