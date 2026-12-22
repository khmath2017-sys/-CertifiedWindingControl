# Changelog

## - 2026-12-22
### Added
- Separated Trusted Computing Base (`nonlinear_lyapunov/verifier.py`) from untrusted training (`train_and_certify.py`).
- Added standalone CLI auditor (`nonlinear_lyapunov/verify_certificate.py`) and independent 80-digit Routh-Hurwitz cross-verifier (`independent_verifier.py`).
- Added deterministic JSON certificate schema (`v1.1`) with rational weights, explicit `delta_impl`, UTC timestamp, and canonical SHA-256 digest.
- Added comprehensive `pytest` suite including negative cases (A–F), tamper detection, Hypothesis property tests, and `.pt` checkpoint loading.
- Added industrial engineering documentation under `docs/` (`assumptions.md`, `theory.md`, `traceability.md`, `threats.md`), `SECURITY.md`, and `CITATION.cff`.

### Changed
- Renamed repository from `CertifiedWindingControl` to `NNControlVerifier` to accurately reflect Lyapunov verification as the primary proof engine.
- Archived `v1.0` spectral script under `legacy/` with explicit deprecation and modeling warnings.
- Replaced overstated claims in `README.md` with explicit operational assumptions and limitations.

## - 2026-03-01
- Initial release of polygonal-leash winding number spectral stability script (`pytorch_pinn_certifier.py`).
