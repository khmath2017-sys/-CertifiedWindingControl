"""
UNTRUSTED GENERATOR: Training, PyTorch/NumPy weight extraction, binary search
for maximum certified radius r*, and JSON certificate generation.
NOTE: Nothing in this module is part of the Trusted Computing Base (TCB).
Final acceptance depends strictly on `nonlinear_lyapunov/verifier.py`.
"""

from __future__ import annotations

import datetime as dt
import json
import struct
from fractions import Fraction as Fr
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .verifier import (
SCHEMA_VERSION,
TOOL_VERSION,
compute_certificate_hash,
trusted_check,
)


def f32_to_fr(x: float) -> Fr:
"""Exact rational value of an IEEE-754 float32 scalar."""
val = float(np.float32(x))
return Fr(struct.unpack(">f", struct.pack(">f", val))[0])


def weights_to_fr(
Ws_np: List[np.ndarray], bs_np: List[np.ndarray]
) -> Tuple[List[List[List[Fr]]], List[List[Fr]]]:
Ws = [[[f32_to_fr(float(x)) for x in row] for row in W] for W in Ws_np]
bs = [[f32_to_fr(float(x)) for x in b] for b in bs_np]
return Ws, bs


def load_pt_weights(path: str) -> Tuple[List[np.ndarray], List[np.ndarray]]:
"""Extract float32 weights/biases from a PyTorch state_dict or Sequential model."""
import torch

obj = torch.load(path, map_location="cpu", weights_only=True) if hasattr(torch, "load") else None
if hasattr(obj, "state_dict"):
sd = obj.state_dict()
elif isinstance(obj, dict):
sd = obj
else:
raise ValueError("Unsupported .pt checkpoint format; expected state_dict or nn.Module")

w_keys = [k for k in sd.keys() if k.endswith(".weight")]
b_keys = [k for k in sd.keys() if k.endswith(".bias")]
if len(w_keys) != len(b_keys) or not w_keys:
raise ValueError("Checkpoint must contain matching Linear .weight and .bias tensors")

Ws = [sd[k].detach().cpu().float().numpy().astype(np.float32) for k in w_keys]
bs = [sd[k].detach().cpu().float().numpy().astype(np.float32) for k in b_keys]
return Ws, bs
def train_pendulum_controller(
a0: float = 4.0,
d0: float = 0.5,
hidden: int = 16,
seed: int = 0,
steps: int = 1200,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
"""Train a 2 -> hidden -> 1 tanh MLP to imitate LQR gain K = [12.0, 5.0]."""
rng = np.random.default_rng(seed)
X = rng.uniform(-0.35, 0.35, size=(2000, 2)).astype(np.float32)
K_lqr = np.array([12.0, 5.0], dtype=np.float32)
Y = -(X @ K_lqr).reshape(-1, 1).astype(np.float32)

try:
import torch
import torch.nn as nn

torch.manual_seed(seed)
model = nn.Sequential(nn.Linear(2, hidden), nn.Tanh(), nn.Linear(hidden, 1))
opt = torch.optim.Adam(model.parameters(), lr=5e-3)
xt = torch.from_numpy(X)
yt = torch.from_numpy(Y)
for _ in range(steps):
opt.zero_grad()
loss = ((model(xt) - yt) ** 2).mean()
loss.backward()
opt.step()
Ws = [p.detach().cpu().float().numpy().astype(np.float32) for p in [model[0].weight, model[2].weight]]
bs = [p.detach().cpu().float().numpy().astype(np.float32) for p in [model[0].bias, model[2].bias]]
return Ws, bs
except ImportError:
W1 = (rng.normal(0, 0.3, size=(hidden, 2))).astype(np.float32)
b1 = np.zeros(hidden, dtype=np.float32)
W2 = (rng.normal(0, 0.3, size=(1, hidden))).astype(np.float32)
b2 = np.zeros(1, dtype=np.float32)
lr = np.float32(5e-3)
N = np.float32(len(X))
for _ in range(steps):
z1 = X @ W1.T + b1
h1 = np.tanh(z1)
pred = h1 @ W2.T + b2
err = (pred - Y) * (np.float32(2.0) / N)
dW2 = err.T @ h1
db2 = err.sum(axis=0)
dh1 = (err @ W2) * (np.float32(1.0) - h1 * h1)
dW1 = dh1.T @ X
db1 = dh1.sum(axis=0)
W1 -= lr * dW1
b1 -= lr * db1
W2 -= lr * dW2
b2 -= lr * db2
return [W1, W2], [b1, b2]
def find_max_radius(
Ws: List[List[List[Fr]]],
bs: List[List[Fr]],
plant: Dict[str, Fr],
delta_impl: Fr,
u_max: Fr,
r_hi: Fr = Fr(1, 2),
iters: int = 18,
) -> Optional[Fr]:
"""Binary search for largest verified radius r*."""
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
"""Run trusted_check and serialize a self-contained, SHA-256 signed certificate."""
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
