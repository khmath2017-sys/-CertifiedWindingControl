from __future__ import annotations

import copy
from fractions import Fraction as Fr

import numpy as np
import pytest

from nonlinear_lyapunov.gfm_independent_verifier import independent_gfm_audit
from nonlinear_lyapunov.gfm_inverter_verifier import (
    load_and_verify_gfm_certificate,
    trusted_check_gfm,
    verify_gfm_certificate_dict,
)
from nonlinear_lyapunov.gfm_train_and_certify import (
    actual_nn_jacobian_num,
    build_gfm_certificate,
    default_gfm_plant,
    find_max_gfm_radius,
    generate_reference_gfm,
    solve_continuous_lyapunov_num,
    train_gfm_controller,
)
from nonlinear_lyapunov.mimo_core import is_pd_rational_ldlt
from nonlinear_lyapunov.train_and_certify import weights_to_fr


@pytest.fixture(scope="module")
def gfm_certified_bundle():
    plant = default_gfm_plant()
    Ws_np, bs_np = train_gfm_controller(seed=7, steps=1800)
    Ws, bs = weights_to_fr(Ws_np, bs_np)
    J0 = actual_nn_jacobian_num(Ws_np, bs_np)
    de = float(plant["delta_eq"])
    X0, M0, D0 = float(plant["X0"]), float(plant["M0"]), float(plant["D0"])
    tau_v, kq = float(plant["tau_v"]), float(plant["kq"])
    K_pd, K_pv = np.cos(de) / X0, np.sin(de) / X0
    K_qd, K_qv = np.sin(de) / X0, (2.0 - np.cos(de)) / X0
    A_num = np.array(
        [
            [0.0, 1.0, 0.0],
            [(-K_pd + J0[0, 0]) / M0, (-D0 + J0[0, 1]) / M0, (-K_pv + J0[0, 2]) / M0],
            [(-kq * K_qd + J0[1, 0]) / tau_v, J0[1, 1] / tau_v, (-1.0 - kq * K_qv + J0[1, 2]) / tau_v],
        ]
    )
    P_cand = solve_continuous_lyapunov_num(A_num, 0.65* np.eye(3))
    r_star = find_max_gfm_radius(Ws, bs, P_cand, plant, Fr(1, 10000), [Fr(2), Fr(2)])
    assert r_star is not None and r_star > 0
    return Ws, bs, P_cand, plant, r_star


def test_gfm_nominal_and_independent_agreement(gfm_certified_bundle, tmp_path):
    Ws, bs, P_cand, plant, r_star = gfm_certified_bundle
    assert is_pd_rational_ldlt(P_cand) is True

    r_cert = r_star * Fr(4, 5)
    cert = build_gfm_certificate(
        Ws, bs, P_cand, plant, r_cert, [Fr(2), Fr(2)], Fr(1, 10000), created_utc="2026-12-22T00:00:00Z"
    )
    cert_path = tmp_path / "gfm_cert.json"
    import json

    cert_path.write_text(json.dumps(cert), encoding="utf-8")
    assert load_and_verify_gfm_certificate(str(cert_path))["ok"] is True
    assert independent_gfm_audit(cert)["ok"] is True


def test_gfm_matrix_and_dimension_rejections(gfm_certified_bundle):
    Ws, bs, P_cand, plant, r_star = gfm_certified_bundle
    r_cert = r_star * Fr(4, 5)

    # Non-symmetric P rejected
    P_nonsym = copy.deepcopy(P_cand)
    P_nonsym[0][1] = P_nonsym[0][1] + Fr(1, 10)
    assert trusted_check_gfm(Ws, bs, P_nonsym, plant, r_cert, Fr(1, 10000), [Fr(2), Fr(2)])["ok"] is False

    # Singular / non-PD P rejected
    P_sing = [[Fr(1), Fr(1), Fr(0)], [Fr(1), Fr(1), Fr(0)], [Fr(0), Fr(0), Fr(1)]]
    assert trusted_check_gfm(Ws, bs, P_sing, plant, r_cert, Fr(1, 10000), [Fr(2), Fr(2)])["ok"] is False

    # Wrong input dimension (2 inputs instead of 3) rejected
    W_bad = [[[Fr(1), Fr(1)]], [[Fr(1), Fr(1)]]]
    b_bad = [[Fr(0)], [Fr(0), Fr(0)]]
    assert trusted_check_gfm(W_bad, b_bad, P_cand, plant, r_cert, Fr(1, 10000), [Fr(2), Fr(2)])["ok"] is False


def test_gfm_uncertainty_equilibrium_and_channel_saturation(gfm_certified_bundle):
    Ws, bs, P_cand, plant, r_star = gfm_certified_bundle
    r_cert = r_star * Fr(4, 5)

    # Excessive uncertainty in M, D, X exhausts margin -> REJECTED
    plant_unc = {**plant, "dM": Fr(1, 5), "dD": Fr(1), "dX": Fr(1, 10)}
    assert trusted_check_gfm(Ws, bs, P_cand, plant_unc, r_cert, Fr(1, 10000), [Fr(2), Fr(2)])["ok"] is False

    # Inconsistent equilibrium P_star -> REJECTED
    plant_bad_eq = {**plant, "P_star": plant["P_star"] + Fr(1, 2)}
    assert trusted_check_gfm(Ws, bs, P_cand, plant_bad_eq, r_cert, Fr(1, 10000), [Fr(2), Fr(2)])["ok"] is False

    # Independent channel saturation: u_P tight -> REJECTED
    assert trusted_check_gfm(Ws, bs, P_cand, plant, r_cert, Fr(1, 10000), [Fr(1, 1000), Fr(2)])["ok"] is False
    # Independent channel saturation: u_Q tight -> REJECTED
    assert trusted_check_gfm(Ws, bs, P_cand, plant, r_cert, Fr(1, 10000), [Fr(2), Fr(1, 1000)])["ok"] is False

    # Radius exceeding r* -> REJECTED
    assert trusted_check_gfm(Ws, bs, P_cand, plant, Fr(1), Fr(1, 10000), [Fr(2), Fr(2)])["ok"] is False


def test_gfm_tampering_and_reference_generation(gfm_certified_bundle, tmp_path):
    Ws, bs, P_cand, plant, r_star = gfm_certified_bundle
    cert = build_gfm_certificate(
        Ws, bs, P_cand, plant, r_star * Fr(4, 5), [Fr(2), Fr(2)], Fr(1, 10000), created_utc="2026-12-22T00:00:00Z"
    )

    # Tamper network weight
    bad_w = copy.deepcopy(cert)
    bad_w["weights"][0][0][0] = "0"
    assert verify_gfm_certificate_dict(bad_w)["ok"] is False
    assert independent_gfm_audit(bad_w)["ok"] is False

    # Tamper plant parameter X0
    bad_plant = copy.deepcopy(cert)
    bad_plant["plant"]["X0"] = "1/2"
    assert verify_gfm_certificate_dict(bad_plant)["ok"] is False
    assert independent_gfm_audit(bad_plant)["ok"] is False

    # End-to-end reference GFM generation
    out_file = tmp_path / "reference_gfm_certificate.json"
    ref_cert = generate_reference_gfm(str(out_file))
    assert load_and_verify_gfm_certificate(str(out_file))["ok"] is True
    assert independent_gfm_audit(ref_cert)["ok"] is True
