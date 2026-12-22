# Security & Soundness Policy

## Reporting a Soundness Vulnerability
In formal verification software, a **soundness bug**—any case where `verifier.py` returns `ok: True` for an unstable controller or a malformed/tampered certificate—is treated as a critical security vulnerability.

If you discover a mathematical flaw, interval-rounding discrepancy, or hash-verification bypass:
1. **Do not** open a public issue with an exploit payload before notifying the maintainer.
2. Report the exact JSON certificate or weight matrices privately via GitHub Security Advisories on this repository.
3. Include the Python version, `mpmath` version, and the minimal reproducing script.
