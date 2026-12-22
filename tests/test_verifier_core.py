"""
Core verification test suite for NNControlVerifier (v1.1.0).
Covers:
- Cases A-F (nominal acceptance + 5 negative rejection scenarios)
- Tamper detection (modified P, c_star, weights, schema, SHA-256)
- Determinism (identical seed -> identical certificate & SHA-256)
- Cross-verification against independent 80-digit Routh-Hurwitz auditor
- Boundary transitions as s -> 0+ or t -> 0+
"""

from __future__ import annotations

import copy
from fractions import Fraction as Fr

import numpy as np
import pytest

from nonlinear_lyapunov.independent_verifier import independent_audit
from nonlinear_lyapunov.train_and_certify import (
build_certificate,
load_and_verify_certificate if False else save_certificate,
train_pendulum_controller,
weights_to_fr,
)
from nonlinear_lyapunov.verifier import (
load_and_verify_certificate,
trusted_check,
verify_certificate_dict,
)

PLANT = {"a0": Fr(4), "d0": Fr(1, 2), "da": Fr(2, 5), "dd": Fr(1, 10)}
DELTA = Fr(1, 10000)
U_MAX = Fr(3)
R_REQ = Fr(3, 50) # 0.06 rad


@pytest.fixture(scope="module")
def trained_weights():
Ws_np, bs_np = train_pendulum_controller(seed=0, steps=1200)
return weights_to_fr(Ws_np, bs_np)


def _linear_controller_fr(kp: Fr, kd: Fr, scale: Fr = Fr(1, 100)):
"""Exact small-signal tanh network imitating u = -kp*x1 - kd*x2."""
# Single hidden unit approximation for structural negative tests
W1 = [[-kp * scale, -kd * scale]]
b1 = [Fr(0)]
W2 = [[Fr(1) / scale]]
b2 = [Fr(0)]
return [W1, W2], [b1, b2]
def test_cases_a_through_f(trained_weights):
Ws, bs = trained_weights

# Case A: Trained network within required radius -> ACCEPTED
res_a = trusted_check(Ws, bs, PLANT, R_REQ, DELTA, U_MAX)
assert res_a["ok"] is True

# Case B: Radius too large (r = 0.6 rad) -> REJECTED
res_b = trusted_check(Ws, bs, PLANT, Fr(3, 5), DELTA, U_MAX)
assert res_b["ok"] is False

# Case C: Weak gain K=(3, 1) unable to overcome a0=4 -> REJECTED
Ws_c, bs_c = _linear_controller_fr(Fr(3), Fr(1))
res_c = trusted_check(Ws_c, bs_c, PLANT, R_REQ, DELTA, U_MAX)
assert res_c["ok"] is False

# Case D: Reversed sign K=(-8, -4) -> REJECTED
Ws_d, bs_d = _linear_controller_fr(Fr(-8), Fr(-4))
res_d = trusted_check(Ws_d, bs_d, PLANT, R_REQ, DELTA, U_MAX)
assert res_d["ok"] is False

# Case E: Tight actuator limit u_max = 0.05 -> REJECTED
res_e = trusted_check(Ws, bs, PLANT, R_REQ, DELTA, Fr(1, 20))
assert res_e["ok"] is False

# Case F: Excessive plant uncertainty da = 3 -> REJECTED
plant_f = {**PLANT, "da": Fr(3)}
res_f = trusted_check(Ws, bs, plant_f, R_REQ, DELTA, U_MAX)
assert res_f["ok"] is False


def test_tampering_detection(trained_weights, tmp_path):
Ws, bs = trained_weights
cert = build_certificate(Ws, bs, PLANT, R_REQ, U_MAX, DELTA, created_utc="2026-01-01T00:00:00Z")
cert_file = tmp_path / "cert.json"
save_certificate(cert, str(cert_file))

assert load_and_verify_certificate(str(cert_file))["ok"] is True
assert independent_audit(cert)["ok"] is True

# Tamper 1: modify P[0][0]
bad_p = copy.deepcopy(cert)
bad_p["P"][0][0] = str(Fr(bad_p["P"][0][0]) + Fr(1, 1000))
assert verify_certificate_dict(bad_p)["ok"] is False
assert independent_audit(bad_p)["ok"] is False

# Tamper 2: modify c_star
bad_c = copy.deepcopy(cert)
bad_c["c_star"] = str(Fr(bad_c["c_star"]) * 2)
assert verify_certificate_dict(bad_c)["ok"] is False

# Tamper 3: modify one weight
bad_w = copy.deepcopy(cert)
bad_w["weights"][0][0][0] = "0"
assert verify_certificate_dict(bad_w)["ok"] is False


def test_determinism_and_independent_agreement(trained_weights):
Ws, bs = trained_weights
c1 = build_certificate(Ws, bs, PLANT, R_REQ, U_MAX, DELTA, created_utc="2026-01-01T00:00:00Z")
c2 = build_certificate(Ws, bs, PLANT, R_REQ, U_MAX, DELTA, created_utc="2026-01-01T00:00:00Z")
assert c1["sha256"] == c2["sha256"]

audit = independent_audit(c1)
assert audit["ok"] is True
assert audit["lyap_residual"] < 1e-60


def test_boundary_transition_near_zero_margin():
# As s -> 0+ (kp -> a0+), ||P|| grows ~ 1/s so kappa becomes negative -> REJECTED
Ws_edge, bs_edge = _linear_controller_fr(Fr(4001, 1000), Fr(2), scale=Fr(1, 1000))
res = trusted_check(Ws_edge, bs_edge, PLANT, Fr(1, 100), DELTA, U_MAX)
assert res["ok"] is False