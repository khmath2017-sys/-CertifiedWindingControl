from __future__ import annotations

import json
from fractions import Fraction as Fr
from typing import Any, Dict, List, Tuple

from mpmath import iv

from .mimo_core import (
    frobenius_ub,
    is_pd_rational_ldlt,
    lyapunov_decay_margin,
    mimo_eps_nn_bound,
    min_eigenvalue_lb_ldlt,
)
from .verifier import compute_certificate_hash, iv_bounds, iv_q, iv_tanh, sqrt_ub

GFM_TOOL_VERSION = "1.2.0"
GFM_SCHEMA_VERSION = "1.2"
GFM_SYSTEM_TYPE = "grid_forming_inverter_3d"

iv.dps = 60


def gfm_net_at_zero(Ws: List[List[List[Fr]]], bs: List[List[Fr]]) -> Tuple[List[Any], List[List[Any]]]:
    """Interval enclosure of 2-output NN(0) and 2x3 Jacobian J(0) for a tanh MLP."""
    if len(Ws[0][0]) != 3 or len(Ws[-1]) != 2:
        raise ValueError("GFM controller must have 3 inputs [d_delta, d_omega, d_V] and 2 outputs [u_P, u_Q]")
    n_in = 3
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
    out = [
        sum((iv_q(W_last[r][m]) * a[m] for m in range(len(a))), iv.mpf(0)) + iv_q(b_last[r])
        for r in range(2)
    ]
    Jmat = [
        [sum((iv_q(W_last[r][m]) * J[m][j] for m in range(len(J))), iv.mpf(0)) for j in range(3)]
        for r in range(2)
    ]
    return out, Jmat
def trusted_check_gfm(
    Ws: List[List[List[Fr]]],
    bs: List[List[Fr]],
    P_cand: List[List[Fr]],
    plant: Dict[str, Fr],
    r: Fr,
    delta_impl: Fr,
    u_max: List[Fr],
) -> Dict[str, Any]:
    """Exact rational & interval Lyapunov verifier for a 3-state Grid-Forming Inverter."""
    res: Dict[str, Any] = {"ok": False, "reasons": [], "r": Fr(r)}
    try:
        M0, dM = Fr(plant["M0"]), Fr(plant["dM"])
        D0, dD = Fr(plant["D0"]), Fr(plant["dD"])
        X0, dX = Fr(plant["X0"]), Fr(plant["dX"])
        Vg, Vs = Fr(plant["Vg"]), Fr(plant["Vs"])
        delta_eq = Fr(plant["delta_eq"])
        tau_v, kq = Fr(plant["tau_v"]), Fr(plant["kq"])
        P_star = Fr(plant["P_star"])
        Q_star = Fr(plant["Q_star"])
        w_max = Fr(plant.get("w_max", Fr(0)))
    except KeyError as exc:
        res["reasons"].append(f"missing plant parameter: {exc}")
        return res

    r_fr = Fr(r)
    delta_fr = Fr(delta_impl)
    if (
        r_fr <= 0
        or dM < 0
        or dD < 0
        or dX < 0
        or delta_fr < 0
        or w_max < 0
        or M0 - dM <= 0
        or D0 - dD <= 0
        or X0 - dX <= 0
        or tau_v <= 0
        or Vg <= 0
        or Vs <= 0
        or len(u_max) != 2
        or Fr(u_max[0]) <= 0
        or Fr(u_max[1]) <= 0
    ):
        res["reasons"].append("invalid physical parameters, bounds, or non-positive radius")
        return res

    if not is_pd_rational_ldlt(P_cand):
        res["reasons"].append("candidate Lyapunov matrix P failed exact rational LDL^T check")
        return res

    de_iv = iv_q(delta_eq)
    sin_lo, sin_hi = iv_bounds(iv.sin(de_iv))
    cos_lo, cos_hi = iv_bounds(iv.cos(de_iv))
    sin0 = (sin_lo + sin_hi) / 2
    cos0 = (cos_lo + cos_hi) / 2
    eps_trig0 = max((sin_hi - sin_lo) / 2, (cos_hi - cos_lo) / 2)

    P_eq_nom = Vs * Vg * sin0 / X0
    Q_eq_nom = (Vs * Vs - Vs * Vg * cos0) / X0
    eq_tol = (Vs * Vg / X0) * eps_trig0 + Fr(1, 10**12)
    if abs(P_star - P_eq_nom) > eq_tol or abs(Q_star - Q_eq_nom) > eq_tol:
        res["reasons"].append("equilibrium setpoints (P_star, Q_star) inconsistent with (Vs, delta_eq, X0)")
        return res
    K_pd = Vs * Vg * cos0 / X0
    K_pv = Vg * sin0 / X0
    K_qd = Vs * Vg * sin0 / X0
    K_qv = (2 * Vs - Vg * cos0) / X0

    try:
        out_iv, J_iv = gfm_net_at_zero(Ws, bs)
    except ValueError as exc:
        res["reasons"].append(str(exc))
        return res

    c0_vec = [max(abs(iv_bounds(oi)[0]), abs(iv_bounds(oi)[1])) for oi in out_iv]
    c0 = sqrt_ub(sum((c * c for c in c0_vec), Fr(0)))

    Jnom = [[Fr(0)] * 3 for _ in range(2)]
    Jerr = [[Fr(0)] * 3 for _ in range(2)]
    for i in range(2):
        for j in range(3):
            lo, hi = iv_bounds(J_iv[i][j])
            Jnom[i][j] = (lo + hi) / 2
            Jerr[i][j] = (hi - lo) / 2
    eps_J = frobenius_ub(Jerr)

    A = [
        [Fr(0), Fr(1), Fr(0)],
        [(-K_pd + Jnom[0][0]) / M0, (-D0 + Jnom[0][1]) / M0, (-K_pv + Jnom[0][2]) / M0],
        [(-kq * K_qd + Jnom[1][0]) / tau_v, Jnom[1][1] / tau_v, (-1 - kq * K_qv + Jnom[1][2]) / tau_v],
    ]

    gamma = Fr(1, 2)
    Q_margin = lyapunov_decay_margin(A, P_cand, gamma)
    if not is_pd_rational_ldlt(Q_margin):
        res["reasons"].append("closed-loop nominal decay -(A^T P + P A + 0.5 I) failed LDL^T check")
        return res

    lam_max = sum((P_cand[i][i] for i in range(3)), Fr(0))
    lam_min = min_eigenvalue_lb_ldlt(P_cand, iters=24)
    if lam_min <= 0:
        res["reasons"].append("failed to certify positive lower eigenvalue bound lam_min > 0")
        return res

    M_lo, D_lo, X_lo = M0 - dM, D0 - dD, X0 - dX
    eps_nn = mimo_eps_nn_bound(Ws, r_fr)
    j0_row0 = abs(Jnom[0][0]) + abs(Jnom[0][1]) + abs(Jnom[0][2])

    rem_p = (
        (Vs * Vg / X_lo) * (r_fr / 2 + eps_trig0)
        + (Vg / X_lo) * r_fr
        + (dX / (X0 * X_lo)) * (Vs * Vg + Vg * r_fr)
        + (dM / (M0 * M_lo)) * (K_pd + K_pv + D0 + j0_row0)
        + dD / M_lo
        + (eps_nn + eps_J) / M_lo
    )
    rem_q = (
        kq
        * (
            (Vs * Vg / X_lo) * (r_fr / 2 + eps_trig0)
            + (2 * r_fr / X_lo)
            + (dX / (X0 * X_lo)) * (Vs * Vg + 2 * Vs + r_fr)
        )
        + (eps_nn + eps_J) / tau_v
    )
    eps_tot = sqrt_ub(rem_p * rem_p + rem_q * rem_q)

    eq_shift_p = (Vs * Vg * dX) / (X0 * X_lo)
    eq_shift_q = kq * ((Vs * Vs + Vs * Vg) * dX) / (X0 * X_lo)
    dist_tot = c0 + delta_fr + w_max + sqrt_ub(eq_shift_p * eq_shift_p + eq_shift_q * eq_shift_q)

    PB = [
        [P_cand[0][1] / M_lo, P_cand[0][2] / tau_v],
        [P_cand[1][1] / M_lo, P_cand[1][2] / tau_v],
        [P_cand[2][1] / M_lo, P_cand[2][2] / tau_v],
    ]
    pb_norm = frobenius_ub(PB)
    kappa = gamma - 2 * pb_norm * eps_tot
    res.update(
        P=P_cand,
        eps_nn=eps_nn,
        eps_tot=eps_tot,
        kappa=kappa,
        lam_min=lam_min,
        lam_max=lam_max,
        dist_tot=dist_tot,
    )

    if kappa <= 0:
        res["reasons"].append(f"perturbation margin exhausted: kappa={float(kappa):.4f} <= 0")
        return res

    rho_min = 2 * pb_norm * dist_tot / kappa
    c_star = lam_min * r_fr * r_fr
    inner = lam_max * rho_min * rho_min
    res.update(rho_min=rho_min, c_star=c_star, inner=inner)

    if not inner < c_star:
        res["reasons"].append("ultimate invariant ball not strictly inside ellipsoid E")
        return res

    u_bounds: List[Fr] = []
    for ch in range(2):
        j_l1 = sum((abs(Jnom[ch][j]) + Jerr[ch][j] for j in range(3)), Fr(0))
        ub = c0_vec[ch] + (j_l1 + eps_nn) * r_fr + delta_fr
        u_bounds.append(ub)
        if ub > Fr(u_max[ch]):
            res["reasons"].append(f"channel {ch} actuator limit exceeded: {float(ub):.3f} > {float(u_max[ch]):.3f}")
            return res

    res["u_bounds"] = u_bounds
    res["ok"] = True
    return res
def verify_gfm_certificate_dict(cert: Dict[str, Any]) -> Dict[str, Any]:
    """Audit a serialized GFM JSON certificate from scratch."""
    required = {
        "schema_version",
        "tool_version",
        "system_type",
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
        return {"ok": False, "reasons": [f"missing GFM certificate fields: {sorted(missing)}"]}
    if cert["schema_version"] != GFM_SCHEMA_VERSION:
        return {"ok": False, "reasons": [f"unsupported schema_version: {cert['schema_version']}"]}
    if cert["system_type"] != GFM_SYSTEM_TYPE:
        return {"ok": False, "reasons": [f"unsupported system_type: {cert['system_type']}"]}

    if cert["sha256"] != compute_certificate_hash(cert):
        return {"ok": False, "reasons": ["SHA-256 integrity check failed (certificate modified)"]}

    try:
        plant = {k: Fr(v) for k, v in cert["plant"].items()}
        Ws = [[[Fr(x) for x in row] for row in layer] for layer in cert["weights"]]
        bs = [[Fr(x) for x in layer] for layer in cert["biases"]]
        P_cand = [[Fr(x) for x in row] for row in cert["P"]]
        r = Fr(cert["r"])
        u_max = [Fr(x) for x in cert["u_max"]]
        delta_impl = Fr(cert["delta_impl"])
    except Exception as exc:
        return {"ok": False, "reasons": [f"malformed rational encoding: {exc}"]}

    res = trusted_check_gfm(Ws, bs, P_cand, plant, r, delta_impl, u_max)
    if not res["ok"]:
        return res

    if Fr(cert["c_star"]) != res["c_star"]:
        return {"ok": False, "reasons": ["stored c_star does not match exact recomputation"]}
    if Fr(cert["rho_min"]) != res["rho_min"]:
        return {"ok": False, "reasons": ["stored rho_min does not match exact recomputation"]}
    if Fr(cert["inner_level"]) != res["inner"]:
        return {"ok": False, "reasons": ["stored inner_level does not match exact recomputation"]}
    return res


def load_and_verify_gfm_certificate(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cert = json.load(f)
    return verify_gfm_certificate_dict(cert)
