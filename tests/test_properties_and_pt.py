from __future__ import annotations

import copy
from fractions import Fraction as Fr

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from nonlinear_lyapunov.train_and_certify import (
    build_certificate,
    load_pt_weights,
    weights_to_fr,
)
from nonlinear_lyapunov.verifier import (
    fr_from_raw,
    sqrt_ub,
    trusted_check,
    verify_certificate_dict,
)

PLANT = {"a0": Fr(4), "d0": Fr(1, 2), "da": Fr(2, 5), "dd": Fr(1, 10)}
DELTA = Fr(1, 10000)
U_MAX = Fr(3)


def _simulate_trajectory(W1, b1, W2, b2, x0, a, d, dt=0.002, steps=400):
    x = np.array(x0, dtype=np.float64)
    traj = [x.copy()]
    for _ in range(steps):
        u = float((W2 @ np.tanh(W1 @ x + b1) + b2)[0])
        dx1 = x[1]
        dx2 = a * np.sin(x[0]) - d * x[1] + u
        x = x + dt * np.array([dx1, dx2])
        traj.append(x.copy())
    return np.array(traj)


@settings(max_examples=20, deadline=None)
@given(
    kp=st.floats(min_value=8.0, max_value=18.0, allow_nan=False, allow_infinity=False),
    kd=st.floats(min_value=3.0, max_value=9.0, allow_nan=False, allow_infinity=False),
    b_out=st.floats(min_value=-1e-4, max_value=1e-4, allow_nan=False, allow_infinity=False),
)
def test_hypothesis_certified_trajectories_stay_inside_ellipsoid(kp, kd, b_out):
    scale = 0.05
    W1 = np.array([[-kp * scale, -kd * scale]], dtype=np.float32)
    b1 = np.array([0.0], dtype=np.float32)
    W2 = np.array([[1.0 / scale]], dtype=np.float32)
    b2 = np.array([b_out], dtype=np.float32)

    Ws, bs = weights_to_fr([W1, W2], [b1, b2])
    r = Fr(1, 25)
    res = trusted_check(Ws, bs, PLANT, r, DELTA, U_MAX)
    if res["ok"]:
        P = np.array([[float(res["P"][i][j]) for j in range(2)] for i in range(2)])
        c_star = float(res["c_star"])
        x0 = [np.sqrt(c_star / P[0, 0]) * 0.98, 0.0]
        traj = _simulate_trajectory(W1, b1, W2, b2, x0, a=4.4, d=0.4)
        vals = np.einsum("ni,ij,nj->n", traj, P, traj)
        assert np.max(vals) <= c_star * 1.001


def test_load_real_pt_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1))
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor([[-0.6, -0.25]] + [[0.01, -0.01]] * 7))
        model[0].bias.zero_()
        model[2].weight.copy_(torch.tensor([[20.0] + [0.0] * 7]))
        model[2].bias.zero_()

    pt_path = tmp_path / "model.pt"
    torch.save(model.state_dict(), pt_path)

    Ws_np, bs_np = load_pt_weights(str(pt_path))
    Ws, bs = weights_to_fr(Ws_np, bs_np)
    res = trusted_check(Ws, bs, PLANT, Fr(1, 25), DELTA, U_MAX)
    assert res["ok"] is True


def test_verifier_edge_branches():
    with pytest.raises(ValueError):
        sqrt_ub(Fr(-1, 4))
    assert fr_from_raw((0, 0, 0, 0)) == Fr(0)
    with pytest.raises(ValueError):
        fr_from_raw((0, 0, 0, 1))

    W = [[[Fr(1), Fr(1)]], [[Fr(1)]]]
    b = [[Fr(0)], [Fr(0)]]
    assert trusted_check(W, b, PLANT, Fr(-1), DELTA, U_MAX)["ok"] is False

    b_large = [[Fr(0)], [Fr(1, 5)]]
    W_good = [[[-Fr(12, 20), -Fr(5, 20)]], [[Fr(20)]]]
    res_off = trusted_check(W_good, b_large, PLANT, Fr(1, 50), DELTA, U_MAX)
    assert res_off["ok"] is False

    assert verify_certificate_dict({})["ok"] is False
    cert = build_certificate(W_good, b, PLANT, Fr(1, 50), U_MAX, DELTA, created_utc="2026-01-01T00:00:00Z")
    bad_schema = copy.deepcopy(cert)
    bad_schema["schema_version"] = "0.9"
    assert verify_certificate_dict(bad_schema)["ok"] is False
    from nonlinear_lyapunov.verifier import compute_certificate_hash
    for field, val in [("P", [["0", "0"], ["0", "0"]]), ("c_star", "0"), ("rho_min", "0"), ("inner_level", "0")]:
        tampered = copy.deepcopy(cert)
        tampered[field] = val
        tampered["sha256"] = compute_certificate_hash(tampered)
        assert verify_certificate_dict(tampered)["ok"] is False
