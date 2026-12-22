# Requirements Traceability Matrix (v1.1.0)

| Requirement ID | Description | Verification Test(s) | Source File |
| :--- | :--- | :--- | :--- |
| **REQ-01** | Accept nominal trained `tanh` controller within certified region $r \le r^*$. | `test_cases_a_through_f` (Case A) | `tests/test_verifier_core.py` |
| **REQ-02** | Reject radius exceeding certified nonlinear bound ($r = 0.6\text{ rad}$). | `test_cases_a_through_f` (Case B) | `tests/test_verifier_core.py` |
| **REQ-03** | Reject non-Hurwitz / insufficient-gain or sign-inverted controllers. | `test_cases_a_through_f` (Cases C, D) | `tests/test_verifier_core.py` |
| **REQ-04** | Reject certificates violating actuator saturation $u_{\max}$. | `test_cases_a_through_f` (Case E) | `tests/test_verifier_core.py` |
| **REQ-05** | Reject excessive parametric plant uncertainty ($\Delta a, \Delta d$). | `test_cases_a_through_f` (Case F) | `tests/test_verifier_core.py` |
| **REQ-06** | Detect any post-issuance modification to $P$, $c^*$, weights, or schema. | `test_tampering_detection`, `test_verifier_edge_branches` | `tests/test_verifier_core.py`, `tests/test_properties_and_pt.py` |
| **REQ-07** | Guarantee deterministic certificate serialization and SHA-256 digest. | `test_determinism_and_independent_agreement` | `tests/test_verifier_core.py` |
| **REQ-08** | Cross-check certificate via independent 80-digit Routh-Hurwitz auditor. | `test_determinism_and_independent_agreement` | `tests/test_verifier_core.py` |
| **REQ-09** | Reject ill-conditioned systems near stability boundary ($s \to 0^+$). | `test_boundary_transition_near_zero_margin` | `tests/test_verifier_core.py` |
| **REQ-10** | Empirical trajectories of accepted controllers remain inside $E$. | `test_hypothesis_certified_trajectories_stay_inside_ellipsoid` | `tests/test_properties_and_pt.py` |
| **REQ-11** | Extract and verify real PyTorch `.pt` checkpoint files. | `test_load_real_pt_checkpoint` | `tests/test_properties_and_pt.py` |
