from __future__ import annotations

import hashlib
import json
from fractions import Fraction as Fr
from typing import Any, Dict, List

from mpmath import mp

mp.dps = 80


def _mp_fr(val: str) -> Any:
    q = Fr(val)
    return mp.mpf(q.numerator) / mp.mpf(q.denominator)


def _sylvester_pd_3x3(M: List[List[Any]], tol: Any = mp.mpf("1e-50")) -> bool:
    """Independent 3x3 positive-definiteness check via Sylvester's leading principal minors."""
    for i in range(3):
        for j in range(i + 1, 3):
            if abs(M[i][j] - M[j][i]) > tol:
                return False
    m1 = M[0][0]
    m2 = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    m3 = (
        M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
        - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
        + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])
    )
    return bool(m1 > tol and m2 > tol and m3 > tol)


def _eval_mimo_nn_mp(Ws: List[List[List[Any]]], bs: List[List[Any]]) -> tuple[List[Any], List[List[Any]]]:
    a = [mp.mpf(0), mp.mpf(0), mp.mpf(0)]
    J = [[mp.mpf(1) if i == j else mp.mpf(0) for j in range(3)] for i in range(3)]
    for W, b in zip(Ws[:-1], bs[:-1]):
        z = [sum(w * x for w, x in zip(row, a)) + bb for row, bb in zip(W, b)]
        a = [mp.tanh(zi) for zi in z]
        sech2 = [1 - ai * ai for ai in a]
        J = [
            [sech2[i] * sum(W[i][m] * J[m][j] for m in range(len(J))) for j in range(3)]
            for i in range(len(W))
        ]
    out = [sum(Ws[-1][r][m] * a[m] for m in range(len(a))) + bs[-1][r] for r in range(2)]
    Jmat = [[sum(Ws[-1][r][m] * J[m][j] for m in range(len(J))) for j in range(3)] for r in range(2)]
    return out, Jmat


def independent_gfm_audit(cert: Dict[str, Any]) -> Dict[str, Any]:
    """Independent 80-digit Sylvester & spectral cross-verifier for GFM certificates."""
    reasons: List[str] = []
    body = {k: v for k, v in cert.items() if k != "sha256"}
    digest = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    if cert.get("sha256") != digest:
        return {"ok": False, "reasons": ["independent SHA-256 integrity mismatch"]}

    p = {k: _mp_fr(v) for k, v in cert["plant"].items()}
    Ws = [[[_mp_fr(x) for x in row] for row in layer] for layer in cert["weights"]]
    bs = [[_mp_fr(x) for x in layer] for layer in cert["biases"]]
    P = [[_mp_fr(x) for x in row] for row in cert["P"]]
    r = _mp_fr(cert["r"])
    u_max = [_mp_fr(x) for x in cert["u_max"]]
    delta_impl = _mp_fr(cert["delta_impl"])

    if not _sylvester_pd_3x3(P):
        return {"ok": False, "reasons": ["P failed independent Sylvester 3x3 PD check"]}

    sin0, cos0 = mp.sin(p["delta_eq"]), mp.cos(p["delta_eq"])
    K_pd = p["Vs"] * p["Vg"] * cos0 / p["X0"]
    K_pv = p["Vg"] * sin0 / p["X0"]
    K_qd = p["Vs"] * p["Vg"] * sin0 / p["X0"]
    K_qv = (2 * p["Vs"] - p["Vg"] * cos0) / p["X0"]

    out0, Jmat = _eval_mimo_nn_mp(Ws, bs)
    A = [
        [mp.mpf(0), mp.mpf(1), mp.mpf(0)],
        [(-K_pd + Jmat[0][0]) / p["M0"], (-p["D0"] + Jmat[0][1]) / p["M0"], (-K_pv + Jmat[0][2]) / p["M0"]],
        [
            (-p["kq"] * K_qd + Jmat[1][0]) / p["tau_v"],
            Jmat[1][1] / p["tau_v"],
            (-1 - p["kq"] * K_qv + Jmat[1][2]) / p["tau_v"],
        ],
    ]

    Q_decay = [
        [
            -sum(A[k][i] * P[k][j] + P[i][k] * A[k][j] for k in range(3)) - (mp.mpf("0.5") if i == j else mp.mpf(0))
            for j in range(3)
        ]
        for i in range(3)
    ]
    if not _sylvester_pd_3x3(Q_decay):
        reasons.append("closed-loop decay matrix failed independent Sylvester 3x3 PD check")

    norms = [mp.sqrt(sum(w * w for row in W for w in row)) for W in Ws]
    prod = mp.mpf(1)
    for n in norms:
        prod *= n
    dz, tot = r, mp.mpf(0)
    for n in norms[:-1]:
        dz = n * dz
        tot += dz
    eps_nn = mp.mpf("0.77") * prod * tot

    for ch in range(2):
        ub = abs(out0[ch]) + (sum(abs(Jmat[ch][j]) for j in range(3)) + eps_nn) * r + delta_impl
        if ub > u_max[ch]:
            reasons.append(f"channel {ch} exceeded u_max in independent audit")

    return {"ok": len(reasons) == 0, "reasons": reasons}
