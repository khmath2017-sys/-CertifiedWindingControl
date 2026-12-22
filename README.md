# NNControlVerifier (v1.1.0)

**A tool for generating and auditing local stability certificates for `tanh` neural network controllers under explicit modeling assumptions.**

[![License: MIT](https://shields.io)](LICENSE)

## Limitations & Assumptions of Use

Before using or citing any certificate produced by this repository, note the following strict boundaries:

* **Local Validity Only:** Certificates establish **local ultimate boundedness** inside a certified invariant ellipsoid \(E = \{x \in \mathbb{R}^2 : x^T P x \le c^*\} \subseteq \{x : \Vert{}x\Vert{}_2 \le r\}\) around the origin—not global asymptotic stability.
* **Continuous-Time Idealized Plant:** The proof assumes a continuous-time nonlinear inverted pendulum \(\ddot{x}_1 = a \sin(x_1) - d \dot{x}_1 + u\) with bounded parametric uncertainty \(a \in [a_0 - \Delta a, a_0 + \Delta a]\) and \(d \in [d_0 - \Delta d, d_0 + \Delta d]\). Discrete sampling delays, sensor noise, and actuator dynamics are **not** modeled.
* **Assumed Implementation Gap (`delta_impl`):** The proof applies to the exact mathematical function defined by the serialized `float32` weights. Discrepancies between mathematical evaluation and target hardware execution are bounded by the user-declared parameter `delta_impl` (assumed, not formally proved).
* **Untrusted Generator vs. Trusted Verifier:** Training and radius search (`nonlinear_lyapunov/train_and_certify.py`) are **untrusted**. Only `nonlinear_lyapunov/verifier.py` (audited against `nonlinear_lyapunov/independent_verifier.py`) determines certificate validity.

See [`docs/assumptions.md`](docs/assumptions.md) and [`docs/threats.md`](docs/threats.md) for full details.

---

## Repository Architecture

```text
NNControlVerifier/
├── nonlinear_lyapunov/
│ ├── verifier.py # Trusted Computing Base (TCB): exact rational/interval Lyapunov check
│ ├── independent_verifier.py # Independent 80-digit mpmath + Routh-Hurwitz cross-verifier
│ ├── train_and_certify.py # Untrusted controller training, r* binary search & JSON builder
│ └── verify_certificate.py # Standalone CLI certificate auditor (no training dependencies)
├── tests/ # Pytest suite (cases A-F, tampering, Hypothesis, .pt loading)
├── docs/ # Formal assumptions, line-mapped theory, traceability & threats
├── legacy/ # Archived v1.0 spectral winding script (retained for reference only)
└── artifacts/ # Reference JSON certificate and verification plots
```

---

## Quick Start

### 1. Audit an Existing Certificate (Standalone)
```bash
python -m nonlinear_lyapunov.verify_certificate artifacts/reference_certificate.json
```

### 2. Run the Full Test Suite
```bash
pytest --cov=nonlinear_lyapunov.verifier --cov-report=term-missing
```

---

## Theoretical Background & Citation

The primary certificate relies on exact rational solutions to the Lyapunov equation $A^T P + P A = -I$, 60-digit interval enclosures (`mpmath.iv`) for $\mathrm{NN}(0)$ and $\nabla\mathrm{NN}(0)$, and rigorous spectral norm upper bounds (`spec_norm_ub`) to bound residual nonlinearities on $\|x\|_2 \le r$.

For background on auxiliary polygonal-leash spectral winding checks used as a secondary diagnostic, see:
* K. H. Math, *Certified Spectral Stability of Neural-Network-Controlled PDEs via Exact Rational Winding Numbers* (conditional linear analysis; does not establish nonlinear wave stability).

See [`docs/theory.md`](docs/theory.md) for numbered mathematical conditions mapped directly to lines of code in `verifier.py`.
