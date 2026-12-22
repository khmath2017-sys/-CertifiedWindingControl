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
        print(f"  r          = {float(primary['r']):.6f} rad")
        print(f"  rho_min    = {float(primary['rho_min']):.6f} rad")
        print(f"  u_bound    = {float(primary['u_bound']):.6f}")
        print(f"  sha256     = {cert_data['sha256']}")
        return 0

    print(f"REJECTED: {cert_path}")
    for reason in primary.get("reasons", []):
        print(f"  [primary]   {reason}")
    for reason in secondary.get("reasons", []):
        print(f"  [secondary] {reason}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
    def find_max_radius(
    Ws: List[List[List[Fr]]],
    bs: List[List[Fr]],
    plant: Dict[str, Fr],
    delta_impl: Fr,
    u_max: Fr,
    r_hi: Fr = Fr(1, 2),
    iters: int = 18,
) -> Optional[Fr]:
    lo, hi = Fr(0), r_hi
    best: Optional[Fr] = None
    for _ in range(iters):
        mid = (lo + hi) / 2
        if trusted_check(Ws, bs, plant, mid, delta_impl, u_max)["ok"]:
            best = mid
            lo = mid
        else:
            hi = mid
    return best


def build_certificate(
    Ws: List[List[List[Fr]]],
    bs: List[List[Fr]],
    plant: Dict[str, Fr],
    r: Fr,
    u_max: Fr,
    delta_impl: Fr,
    created_utc: Optional[str] = None,
) -> Dict[str, Any]:
    res = trusted_check(Ws, bs, plant, r, delta_impl, u_max)
    if not res["ok"]:
        raise ValueError(f"Cannot build certificate; verification failed: {res['reasons']}")

    timestamp = created_utc or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    cert: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool_version": TOOL_VERSION,
        "created_utc": timestamp,
        "plant": {k: str(Fr(v)) for k, v in plant.items()},
        "r": str(Fr(r)),
        "u_max": str(Fr(u_max)),
        "delta_impl": str(Fr(delta_impl)),
        "weights": [[[str(x) for x in row] for row in layer] for layer in Ws],
        "biases": [[str(x) for x in layer] for layer in bs],
        "P": [[str(x) for x in row] for row in res["P"]],
        "rho_min": str(res["rho_min"]),
        "c_star": str(res["c_star"]),
        "inner_level": str(res["inner"]),
    }
    cert["sha256"] = compute_certificate_hash(cert)
    return cert


def save_certificate(cert: Dict[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cert, f, indent=2)

