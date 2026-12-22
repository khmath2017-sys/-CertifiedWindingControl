"""
Standalone CLI Certificate Auditor for NNControlVerifier (v1.1.0).
Reads a JSON certificate file and runs both the primary exact rational verifier
and the independent 80-digit Routh-Hurwitz cross-verifier without training.
"""

from __future__ import annotations

import json
import sys

from .independent_verifier import independent_audit
from .verifier import load_and_verify_certificate


def main(argv: list[str] | None = None) -> int:
args = argv if argv is not None else sys.argv[1:]
if len(args) != 1:
print("Usage: python -m nonlinear_lyapunov.verify_certificate <path/to/certificate.json>")
return 2

cert_path = args[0]
primary = load_and_verify_certificate(cert_path)
with open(cert_path, "r", encoding="utf-8") as f:
cert_data = json.load(f)
secondary = independent_audit(cert_data)

if primary["ok"] and secondary["ok"]:
print(f"ACCEPTED: {cert_path}")
print(f" r = {float(primary['r']):.6f} rad")
print(f" rho_min = {float(primary['rho_min']):.6f} rad")
print(f" u_bound = {float(primary['u_bound']):.6f}")
print(f" sha256 = {cert_data['sha256']}")
return 0

print(f"REJECTED: {cert_path}")
for reason in primary.get("reasons", []):
print(f" [primary] {reason}")
for reason in secondary.get("reasons", []):
print(f" [secondary] {reason}")
return 1


if __name__ == "__main__":
raise SystemExit(main()