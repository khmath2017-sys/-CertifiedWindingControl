from __future__ import annotations

import hashlib
import json
from fractions import Fraction as Fr
from math import isqrt
from typing import Any, Dict, List, Tuple

from mpmath import iv, mp
TOOL_VERSION = "1.1.0"
SCHEMA_VERSION = "1.1"
TOOL_VERSION = "1.1.0"
SCHEMA_VERSION = "1.1"

iv.dps = 60
mp.dps = 50


def sqrt_ub(q: Fr | int, S: int = 10**9) -> Fr:
    q_fr = Fr(q)
    if q_fr < 0:
        raise ValueError("sqrt_ub requires non-negative input")
    n = -((-q_fr.numerator * S * S) // q_fr.denominator)
    return Fr(isqrt(n) + 1, S)


def fr_from_raw(t: Tuple[int, int, int, int]) -> Fr:
    sign, man, ex, bc = t
    if man == 0:
        if bc != 0:
            raise ValueError("Non-finite interval endpoint encountered")
        return Fr(0)
    v = Fr(int(man)) * (Fr(2) ** int(ex))
    return -v if sign else v


def iv_q(q: Fr) -> Any:
    return iv.mpf(q.numerator) / iv.mpf(q.denominator)


def iv_tanh(x: Any) -> Any:
    e = iv.exp(2 * x)
    return (e - 1) / (e + 1)


def iv_bounds(interval_val: Any) -> Tuple[Fr, Fr]:
    lo, hi = interval_val._mpi_
    return fr_from_raw(lo), fr_from_raw(hi)


def spec_norm_ub(W: List[List[Fr]]) -> Fr:
    m, n = len(W), len(W[0])
    fro2 = sum((w * w for row in W for w in row), Fr(0))
    cands = [sqrt_ub(fro2)]
    n1 = max((sum((abs(W[i][j]) for i in range(m)), Fr(0)) for j in range(n)), default=Fr(0))
    ninf = max((sum((abs(w) for w in row), Fr(0)) for row in W), default=Fr(0))
    cands.append(sqrt_ub(n1 * ninf))
    if min(m, n) <= 2:
        if n <= m:
            G = [[sum((W[k][i] * W[k][j] for k in range(m)), Fr(0)) for j in range(n)] for i in range(n)]
        else:
            G = [[sum((W[i][k] * W[j][k] for k in range(n)), Fr(0)) for j in range(m)] for i in range(m)]
        if len(G) == 1:
            cands.append(sqrt_ub(G[0][0]))
        else:
            tr = G[0][0] + G[1][1]
            det = G[0][0] * G[1][1] - G[0][1] * G[1][0]
            lam = (tr + sqrt_ub(tr * tr - 4 * det)) / 2
            cands.append(sqrt_ub(lam))
    return min(cands)


def net_at_zero(Ws: List[List[List[Fr]]], bs: List[List[Fr]]) -> Tuple[Any, List[Any]]:
    n_in = len(Ws[0][0])
    a = [iv.mpf(0)] * n_in
    J = [[iv.mpf(1) if i == j else iv.mpf(0) for j in range(n_in)] for i in range(n_in)]
    for W, b in zip(Ws[:-1], bs[:-1]):
        z = [sum((iv_q(w) * x for w, x in zip(row, a)), iv.mpf(0)) + iv_q(bb) for row, bb in zip(W, b)]
        a = [iv_tanh(zi) for zi in z]
        D = [1 - ai * ai for ai in a]
        J = [
            [D[i] * sum((iv_q(W[i][m]) * J[m][j] for m in range(len(J))), iv.mpf(0)) for j in range(n_in)]
            for i in range(len(W))
        ]
    W_last, b_last = Ws[-1], bs[-1]
    out = sum((iv_q(w) * x for w, x in zip(W_last[0], a)), iv.mpf(0)) + iv_q(b_last[0])
    Jrow = [sum((iv_q(W_last[0][m]) * J[m][j] for m in range(len(J))), iv.mpf(0)) for j in range(n_in)]
    return out, Jrow


def eps_nn_bound(Ws: List[List[List[Fr]]], r: Fr) -> Fr:
    norms = [spec_norm_ub(W) for W in Ws]
    prod = Fr(1)
    for n in norms:
        prod *= n
    dz, tot = Fr(r), Fr(0)
    for n in norms[:-1]:
        dz = n * dz
        tot += dz
    return Fr(77, 100) * prod * tot


def trusted_check(
    Ws: List[List[List[Fr]]],
    bs: List[List[Fr]],
    plant: Dict[str, Fr],
    r: Fr,
    delta_impl: Fr,
    u_max: Fr,
) -> Dict[str, Any]:
    a0, d0, da, dd = Fr(plant["a0"]), Fr(plant["d0"]), Fr(plant["da"]), Fr(plant["dd"])
    r_fr = Fr(r)
    delta_fr = Fr(delta_impl)
    umax_fr = Fr(u_max)
    res: Dict[str, Any] = {"ok": False, "reasons": [], "r": r_fr}

    if r_fr <= 0 or da < 0 or dd < 0 or delta_fr < 0 or umax_fr <= 0:
        res["reasons"].append("invalid non-positive radius, bound, or negative uncertainty")
        return res

    out, Jrow = net_at_zero(Ws, bs)
    lo, hi = iv_bounds(out)
    c0 = max(abs(lo), abs(hi))
    Jlo_hi = [iv_bounds(x) for x in Jrow]
    Jnom = [(lo + hi) / 2 for lo, hi in Jlo_hi]
    eps_J = sum(((hi - lo) / 2 for lo, hi in Jlo_hi), Fr(0))
    kp, kd = -Jnom[0], -Jnom[1]
    s, t = kp - a0, kd + d0
    res.update(c0=c0, Jnom=Jnom, eps_J=eps_J, s=s, t=t)

    if not (s > 0 and t > 0):
        res["reasons"].append(f"nominal linearisation not Hurwitz (s={float(s):.4f}, t={float(t):.4f})")
        return res

    p12 = Fr(1) / (2 * s)
    p22 = (1 + s) / (2 * s * t)
    p11 = t / (2 * s) + (1 + s) / (2 * t)
    P = [[p11, p12], [p12, p22]]
    A = [[Fr(0), Fr(1)], [-s, -t]]

    for i in range(2):
        for j in range(2):
            val = sum((A[k][i] * P[k][j] + P[i][k] * A[k][j] for k in range(2)), Fr(0))
            if val != (-1 if i == j else 0):
                res["reasons"].append("exact Lyapunov identity A^T P + P A = -I failed")
                return res

    det = p11 * p22 - p12 * p12
    trP = p11 + p22
    if not (p11 > 0 and det > 0):
        res["reasons"].append("matrix P is not positive definite")
        return res

    lam_min, lam_max = det / trP, trP
    e2 = sqrt_ub(p12 * p12 + p22 * p22)
    eps_nn = eps_nn_bound(Ws, r_fr)
    a_hi = a0 + da
    eps_tot = eps_nn + eps_J + a_hi * r_fr * r_fr / 6 + da + dd
    kappa = 1 - 2 * e2 * eps_tot
    res.update(P=P, eps_nn=eps_nn, eps_tot=eps_tot, kappa=kappa, lam_min=lam_min, lam_max=lam_max, e2=e2)

    if kappa <= 0:
        res["reasons"].append(
            f"perturbation too large: 1 - 2|Pe2|*eps_tot = {float(kappa):.4f} <= 0 (eps_tot={float(eps_tot):.3f})"
        )
        return res

    c_tot = c0 + delta_fr
    rho_min = 2 * e2 * c_tot / kappa
    c_star = lam_min * r_fr * r_fr
    inner = lam_max * rho_min * rho_min
    res.update(c_tot=c_tot, rho_min=rho_min, c_star=c_star, inner=inner)

    if not inner < c_star:
        res["reasons"].append(
            f"residual offset too large: ultimate ball not inside E (inner={float(inner):.3e} >= c*={float(c_star):.3e})"
        )
        return res

    u_bound = c0 + (abs(Jnom[0]) + abs(Jnom[1]) + eps_J + eps_nn) * r_fr + delta_fr
    res["u_bound"] = u_bound
    if not u_bound <= umax_fr:
        res["reasons"].append(f"actuator limit may be hit: bound {float(u_bound):.3f} > u_max={float(umax_fr):.3f}")
        return res

    res["ok"] = True
    return res


def compute_certificate_hash(payload: Dict[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_certificate_dict(cert: Dict[str, Any]) -> Dict[str, Any]:
    required = {
        "schema_version",
        "tool_version",
        "created_utc",
        "plant",
        "r",
        "u_max",
        "delta_impl",
        "weights",
        "biases",
        "P",
        "rho_min",
        "c_star",
        "inner_level",
        "sha256",
    }
    missing = required - set(cert.keys())
    if missing:
        return {"ok": False, "reasons": [f"missing certificate fields: {sorted(missing)}"]}

    if cert["schema_version"] != SCHEMA_VERSION:
        return {"ok": False, "reasons": [f"unsupported schema_version: {cert['schema_version']}"]}

    expected_hash = compute_certificate_hash(cert)
    if cert["sha256"] != expected_hash:
        return {"ok": False, "reasons": ["SHA-256 integrity check failed (certificate modified)"]}

    try:
        plant = {k: Fr(v) for k, v in cert["plant"].items()}
        Ws = [[[Fr(x) for x in row] for row in layer] for layer in cert["weights"]]
        bs = [[Fr(x) for x in layer] for layer in cert["biases"]]
        r = Fr(cert["r"])
        u_max = Fr(cert["u_max"])
        delta_impl = Fr(cert["delta_impl"])
    except Exception as exc:
        return {"ok": False, "reasons": [f"malformed rational encoding in certificate: {exc}"]}

    res = trusted_check(Ws, bs, plant, r, delta_impl, u_max)
    if not res["ok"]:
        return res

    P_cert = [[Fr(x) for x in row] for row in cert["P"]]
    if P_cert != res["P"]:
        return {"ok": False, "reasons": ["stored Lyapunov matrix P does not match exact recomputation"]}
    if Fr(cert["c_star"]) != res["c_star"]:
        return {"ok": False, "reasons": ["stored c_star does not match exact recomputation"]}
    if Fr(cert["rho_min"]) != res["rho_min"]:
        return {"ok": False, "reasons": ["stored rho_min does not match exact recomputation"]}
    if Fr(cert["inner_level"]) != res["inner"]:
        return {"ok": False, "reasons": ["stored inner_level does not match exact recomputation"]}

    return res


def load_and_verify_certificate(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cert = json.load(f)
    return verify_certificate_dict(cert)
