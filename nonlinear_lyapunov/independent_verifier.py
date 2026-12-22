"""
Independent Cross-Verifier for NNControlVerifier (v1.1.0).
Uses high-precision mpmath (80 dps), Routh-Hurwitz stability criteria,
and direct quadratic eigenvalue roots to independently audit any JSON certificate
without calling `verifier.py` routines.
"""

from __future__ import annotations

import hashlib
import json
from fractions import Fraction as Fr
from typing import Any, Dict, List

from mpmath import mp

mp.dps = 80


def _mp_from_str(val: str) -> Any:
q = Fr(val)
return mp.mpf(q.numerator) / mp.mpf(q.denominator)


def _mp_tanh(x: Any) -> Any:
return mp.tanh(x)


def _eval_nn_and_jac_mp(Ws: List[List[List[Any]]], bs: List[List[Any]]) -> tuple[Any, List[Any]]:
"""Independent forward & Jacobian evaluation at x=0 using 80-digit mpf."""
a = [mp.mpf(0), mp.mpf(0)]
J = [[mp.mpf(1), mp.mpf(0)], [mp.mpf(0), mp.mpf(1)]]
for W, b in zip(Ws[:-1], bs[:-1]):
z = [sum(w * x for w, x in zip(row, a)) + bb for row, bb in zip(W, b)]
a = [_mp_tanh(zi) for zi in z]
sech2 = [1 - ai * ai for ai in a]
J = [
[sech2[i] * sum(W[i][m] * J[m][j] for m in range(len(J))) for j in range(2)]
for i in range(len(W))
]
out = sum(w * x for w, x in zip(Ws[-1][0], a)) + bs[-1][0]
Jrow = [sum(Ws[-1][0][m] * J[m][j] for m in range(len(J))) for j in range(2)]
return out, Jrow
def independent_audit(cert: Dict[str, Any]) -> Dict[str, Any]:
"""Independent verification via Routh-Hurwitz & 80-digit arithmetic."""
reasons: List[str] = []

body = {k: v for k, v in cert.items() if k != "sha256"}
digest = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
if cert.get("sha256") != digest:
return {"ok": False, "reasons": ["independent SHA-256 mismatch"]}

a0 = _mp_from_str(cert["plant"]["a0"])
d0 = _mp_from_str(cert["plant"]["d0"])
da = _mp_from_str(cert["plant"]["da"])
dd = _mp_from_str(cert["plant"]["dd"])
r = _mp_from_str(cert["r"])
u_max = _mp_from_str(cert["u_max"])
delta_impl = _mp_from_str(cert["delta_impl"])

Ws = [[[_mp_from_str(x) for x in row] for row in layer] for layer in cert["weights"]]
bs = [[_mp_from_str(x) for x in layer] for layer in cert["biases"]]
P = [[_mp_from_str(x) for x in row] for row in cert["P"]]

out0, Jrow = _eval_nn_and_jac_mp(Ws, bs)
c0 = abs(out0)

# Closed-loop characteristic polynomial: lambda^2 + alpha_1 * lambda + alpha_0 = 0
# Routh-Hurwitz for 2nd order requires alpha_1 > 0 and alpha_0 > 0
alpha_1 = d0 - Jrow[1]
alpha_0 = -a0 - Jrow[0]
if not (alpha_1 > 0 and alpha_0 > 0):
reasons.append(f"Routh-Hurwitz failed: alpha_1={float(alpha_1):.4f}, alpha_0={float(alpha_0):.4f}")
return {"ok": False, "reasons": reasons}

# Check A^T P + P A + I = 0 residual
A = [[mp.mpf(0), mp.mpf(1)], [-alpha_0, -alpha_1]]
max_lyap_err = mp.mpf(0)
for i in range(2):
for j in range(2):
val = sum(A[k][i] * P[k][j] + P[i][k] * A[k][j] for k in range(2)) + (1 if i == j else 0)
max_lyap_err = max(max_lyap_err, abs(val))
if max_lyap_err > mp.mpf("1e-55"):
reasons.append(f"Lyapunov equation residual too high: {float(max_lyap_err):.2e}")

# Exact eigenvalues of symmetric 2x2 matrix P
tr = P[0][0] + P[1][1]
det = P[0][0] * P[1][1] - P[0][1] * P[1][0]
disc = tr * tr - 4 * det
if det <= 0 or tr <= 0 or disc < 0:
reasons.append("P failed independent positive-definiteness check")
return {"ok": False, "reasons": reasons}

lam_min_exact = (tr - mp.sqrt(disc)) / 2
lam_max_exact = (tr + mp.sqrt(disc)) / 2

# Independent Frobenius-based Lipschitz check & bound consistency
e2 = mp.sqrt(P[0][1] ** 2 + P[1][1] ** 2)
norms = [mp.sqrt(sum(w * w for row in W for w in row)) for W in Ws]
prod = mp.mpf(1)
for n in norms:
prod *= n
dz, tot = r, mp.mpf(0)
for n in norms[:-1]:
dz = n * dz
tot += dz
eps_nn = mp.mpf("0.77") * prod * tot
eps_tot = eps_nn + (a0 + da) * (r**2) / 6 + da + dd
kappa = 1 - 2 * e2 * eps_tot
if kappa <= 0:
reasons.append("independent kappa <= 0")
return {"ok": False, "reasons": reasons}

rho_min = 2 * e2 * (c0 + delta_impl) / kappa
c_star = lam_min_exact * (r**2)
inner = lam_max_exact * (rho_min**2)
if not inner < c_star:
reasons.append("independent ultimate ball containment failed")

u_bound = c0 + (abs(Jrow[0]) + abs(Jrow[1]) + eps_nn) * r + delta_impl
if not u_bound <= u_max:
reasons.append("independent actuator bound exceeded")

return {
"ok": len(reasons) == 0,
"reasons": reasons,
"routh_hurwitz": (float(alpha_1), float(alpha_0)),
"lam_min_exact": float(lam_min_exact),
"lam_max_exact": float(lam_max_exact),
"lyap_residual": float(max_lyap_err),
}
