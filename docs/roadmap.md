# NNControlVerifier Strategic Architecture & Roadmap

## Core Architectural Principle
**Frozen Core + Pluggable Plant Verifiers + Untrusted AI Generators**

- **Frozen Core (`nonlinear_lyapunov/verifier.py`):** Remains unmodified across releases to preserve backward compatibility and the mathematical validity of all previously issued certificates.
- **Shared Rational Algebra (`nonlinear_lyapunov/mimo_core.py`):** Provides exact rational $LDL^T$ positive-definiteness checks, matrix operations, and multi-input multi-output (MIMO) Lipschitz remainder bounds.
- **Untrusted AI Generators (`train_and_certify.py`, `gfm_train_and_certify.py`, or external LLMs such as Claude/GPT/open-source models):** May propose controller weights and candidate Lyapunov matrices, but hold **zero authority** to approve certificates. Only the trusted rational verifiers and independent cross-auditors determine acceptance.

---

## Version Roadmap (`v1.1.0` $\rightarrow$ `v2.0.0`)

| Version | Milestone | Scope & Technical Capabilities |
| :--- | :--- | :--- |
| **`v1.1.0`** *(Preserved)* | **Inverted Pendulum** | 2D state space, 1D control input, exact closed-loop Lyapunov identity $A^T P + PA = -I$, 80-digit Routh-Hurwitz independent cross-auditor. |
| **`v1.2.0`** *(Current)* | **Grid-Forming (GFM) Inverter** | 3D coupled nonlinear state $(\Delta\delta, \Delta\omega, \Delta V)$, 2D control $(u_P, u_Q)$, parametric uncertainty in $(M, D, X)$, equilibrium power-balance verification, per-channel saturation, exact rational $LDL^T$ decay proof, and 80-digit Sylvester minor independent auditor. |
| **`v1.3.0`** *(Planned)* | **Generic MIMO Core** | Dimension-agnostic $n$-state, $m$-input verification engine driven by declarative symbolic/interval dynamics specifications. |
| **`v1.4.0`** *(Planned)* | **Robust Parametric Extensions** | Polytopic and multi-parameter interval branch-and-bound enclosures over large uncertainty boxes. |
| **`v1.5.0`** *(Planned)* | **Discrete-Time & Sampled-Data** | Formal Lyapunov decrease proofs accounting for zero-order-hold sampling periods $T_s$ and bounded computational latency. |
| **`v2.0.0`** *(Vision)* | **General Neural Control Verification Platform** | Multi-plant, multi-architecture certification engine with standardized JSON schemas and programmatic audit APIs. |

---

## Integrity & Regulatory Disclaimers
1. **Integrity Digest vs. Identity Signature:** The `sha256` field stored in every certificate is a **canonical data integrity digest** that detects post-issuance tampering or corruption; it is **not** a PKI/X.509 cryptographic identity signature authenticating the author's legal identity.
2. **Mathematical Proof vs. Regulatory Certification:** An accepted certificate proves local ultimate boundedness strictly under the continuous-time modeling assumptions documented in [`docs/assumptions.md`](assumptions.md); it does **not** constitute industrial safety certification (e.g., IEC 61508, DO-178C, or IEEE 1547 grid interconnection compliance), which requires hardware-in-the-loop and regulatory testing.
