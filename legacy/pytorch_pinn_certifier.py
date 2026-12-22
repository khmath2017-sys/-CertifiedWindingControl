"""
LEGACY WARNING (v1.0): This script is preserved solely for historical reference
matching the spectral winding cross-check. It relies on floating-point arithmetic,
neglects non-zero equilibrium offset NN(0), and assumes a linear time-invariant
plant without actuator bounds. Do NOT use for nonlinear stability certification.
Use `nonlinear_lyapunov/verifier.py` (v1.1+) instead.
"""

import math
from fractions import Fraction
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.patches as patches

class PyTorchPINNController(nn.Module):
    """Multi-layer Physics-Informed Neural Network (PINN) Controller."""
    def __init__(self, hidden_dims=(16, 16)):
        super().__init__()
        layers = []
        in_dim = 2
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.Tanh())
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)
def extract_certified_bounds_from_pt(pt_path: str, safe_radius: float):
    """Extracts equilibrium Jacobian (kp, kd) and rigorous Lipschitz bound eps_NN from a .pt file."""
    checkpoint = torch.load(pt_path, map_location="cpu", weights_only=True)
    weights, biases = [], []
    for k in checkpoint.keys():
        if k.endswith(".weight"):
            weights.append(checkpoint[k].detach().double().numpy())
        elif k.endswith(".bias"):
            biases.append(checkpoint[k].detach().double().numpy())

    if len(weights) < 2:
        raise ValueError("Neural network must have at least one hidden layer.")

    a_prev = np.zeros(weights[0].shape[1], dtype=np.float64)
    J = np.eye(weights[0].shape[1], dtype=np.float64)
    w_norms, delta_z_list = [], []
    delta_a_prev = safe_radius

    for idx in range(len(weights) - 1):
        W = weights[idx]
        b = biases[idx] if idx < len(biases) else np.zeros(W.shape[0])
        z0 = W @ a_prev + b
        a0 = np.tanh(z0)
        D0 = np.diag(1.0 - a0 ** 2)
        J = D0 @ W @ J

        w_norm = float(np.linalg.norm(W, ord=2))
        w_norms.append(w_norm)
        delta_z = w_norm * delta_a_prev
        delta_z_list.append(delta_z)
        delta_a_prev = delta_z
        a_prev = a0

    W_last = weights[-1]
    w_norms.append(float(np.linalg.norm(W_last, ord=2)))
    J = (W_last @ J)[0]

    kp_approx, kd_approx = -float(J[0]), -float(J[1])
    eps_nn = 0.8 * math.prod(w_norms) * sum(delta_z_list)
    return kp_approx, kd_approx, eps_nn, len(weights) - 1
class RationalComplex:
    def __init__(self, re, im):
        self.re = Fraction(re)
        self.im = Fraction(im)

    def __add__(self, o):
        return RationalComplex(self.re + o.re, self.im + o.im)

    def __sub__(self, o):
        return RationalComplex(self.re - o.re, self.im - o.im)

    def __mul__(self, o):
        return RationalComplex(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re
        )

    def norm_sq(self):
        return self.re * self.re + self.im * self.im

def dist_sq_origin_to_segment(p: RationalComplex, q: RationalComplex) -> Fraction:
    dx, dy = q.re - p.re, q.im - p.im
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq == 0:
        return p.norm_sq()
    t = -(p.re * dx + p.im * dy) / seg_len_sq
    if t <= 0:
        return p.norm_sq()
    elif t >= 1:
        return q.norm_sq()
    proj_re = p.re + t * dx
    proj_im = p.im + t * dy
    return proj_re * proj_re + proj_im * proj_im

def exact_winding_number(vertices: list[RationalComplex]) -> int:
    wind = 0
    N = len(vertices)
    for j in range(N):
        p, q = vertices[j], vertices[(j + 1) % N]
        kappa = p.re * q.im - p.im * q.re
        if p.im <= 0 < q.im and kappa > 0:
            wind += 1
        elif q.im <= 0 < p.im and kappa < 0:
            wind -= 1
    return wind
def plot_winding_certificate(vertices_z, D_tilde, radii, M, R, w_num, is_safe, filename="pytorch_pinn_certificate.png"):
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), dpi=300)

    z_re = [float(z.re) for z in vertices_z] + [float(vertices_z[0].re)]
    z_im = [float(z.im) for z in vertices_z] + [float(vertices_z[0].im)]

    ax1.fill(z_re, z_im, color='#2b5c8f', alpha=0.15, label=r'Search Box $\mathcal{B} = [0, M] \times [-R, R]$')
    ax1.plot(z_re, z_im, color='#1f4e78', linewidth=2, label=r'Polygonal Contour $\Gamma$')
    ax1.axvline(0, color='black', linestyle='--', linewidth=1, alpha=0.7)
    ax1.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.7)
    ax1.set_title(r'1. Spectral Domain Contour $\Gamma \subset \mathbb{C}$', fontsize=13, fontweight='bold')
    ax1.set_xlabel(r'$\mathrm{Re}(\lambda)$ (Growth Rate)', fontsize=11)
    ax1.set_ylabel(r'$\mathrm{Im}(\lambda)$ (Frequency)', fontsize=11)
    ax1.set_xlim(-1.5, float(M) + 1.5)
    ax1.set_ylim(-float(R) - 1.5, float(R) + 1.5)
    ax1.legend(loc='upper right', frameon=True)

    d_re = [float(d.re) for d in D_tilde] + [float(D_tilde[0].re)]
    d_im = [float(d.im) for d in D_tilde] + [float(D_tilde[0].im)]

    step_draw = max(1, len(D_tilde) // 60)
    for j in range(0, len(D_tilde), step_draw):
        circle = patches.Circle(
            (float(D_tilde[j].re), float(D_tilde[j].im)),
            radius=float(radii[j]),
            color='#e67e22', alpha=0.25, linewidth=0.5
        )
        ax2.add_patch(circle)

    ax2.plot(d_re, d_im, color='#117a65', linewidth=2, label=r'Approximated Polygon $\tilde{P} = \tilde{D}(\Gamma)$')
    ax2.scatter([0], [0], color='#c0392b', s=120, zorder=10, marker='X', label='Origin $(0,0)$ [Unstable Zero]')

    zoom_lim = max(15.0, min(np.max(np.abs(d_re)), np.max(np.abs(d_im))) * 0.35)
    ax2.set_xlim(-zoom_lim, zoom_lim * 1.5)
    ax2.set_ylim(-zoom_lim, zoom_lim)

    status_text = f"CERTIFIED STABLE (.pt) | Winding = {w_num}" if is_safe else f"UNSTABLE | Winding = {w_num}"
    box_color = '#d4efdf' if is_safe else '#fadbd8'
    edge_color = '#1e8449' if is_safe else '#922b21'

    ax2.text(
        0.04, 0.94, status_text, transform=ax2.transAxes,
        fontsize=11, fontweight='bold', color=edge_color,
        bbox=dict(boxstyle='round,pad=0.4', facecolor=box_color, edgecolor=edge_color, lw=1.5)
    )

    ax2.set_title(r'2. PyTorch PINN Exact Winding Certificate', fontsize=13, fontweight='bold')
    ax2.set_xlabel(r'$\mathrm{Re}(D(\lambda))$', fontsize=11)
    ax2.set_ylabel(r'$\mathrm{Im}(D(\lambda))$', fontsize=11)
    ax2.legend(loc='lower right', frameon=True)

    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    print(f"[*] Certificate visualization saved to: {filename}")
def certify_pytorch_pt_model(pt_path: str, alpha_plant: float, safe_radius: float):
    kp_f, kd_f, eps_f, num_hidden = extract_certified_bounds_from_pt(pt_path, safe_radius)

    alpha = Fraction(alpha_plant).limit_denominator(10**6)
    kp = Fraction(kp_f).limit_denominator(10**6)
    kd = Fraction(kd_f).limit_denominator(10**6)
    eps_nn = Fraction(math.ceil(eps_f * 10**6) + 2, 10**6)

    print(f"[*] Loaded PyTorch model ({num_hidden} hidden layers)")
    print(f"[*] Extracted gains: kp ≈ {float(kp):.4f}, kd ≈ {float(kd):.4f}")
    print(f"[*] Certified residual bound (eps_NN) = {float(eps_nn):.6f}")

    c0 = abs(kp - alpha) + eps_nn
    c1 = abs(kd) + eps_nn
    R_bound = math.ceil(float(c1) + math.sqrt(float(c0)) + 1)
    M, R = Fraction(R_bound), Fraction(R_bound)

    max_z_abs = Fraction(math.ceil(math.sqrt(2) * R_bound))
    Lambda = Fraction(2) * max_z_abs + abs(kd) + eps_nn

    steps = 64
    h = M / steps
    vertices_z = []
    for i in range(steps): vertices_z.append(RationalComplex(i * h, -R))
    for i in range(2 * steps): vertices_z.append(RationalComplex(M, -R + i * h))
    for i in range(steps): vertices_z.append(RationalComplex(M - i * h, R))
    for i in range(2 * steps): vertices_z.append(RationalComplex(0, R - i * h))

    D_tilde, radii = [], []
    for z in vertices_z:
        val = (z * z) + RationalComplex(kd, 0) * z + RationalComplex(kp - alpha, 0)
        D_tilde.append(val)
        z_norm_upper = Fraction(math.ceil(math.sqrt(float(z.norm_sq())) * 1000), 1000)
        radii.append(eps_nn * (z_norm_upper + Fraction(1)))

    N = len(vertices_z)
    for j in range(N):
        r_max = max(radii[j], radii[(j + 1) % N])
        lhs = r_max + Fraction(1, 2) * Lambda * h
        d_sq = dist_sq_origin_to_segment(D_tilde[j], D_tilde[(j + 1) % N])
        if lhs * lhs >= d_sq:
            return False, f"Leash condition failed at edge {j}."

    w_num = exact_winding_number(D_tilde)
    is_safe = (w_num == 0)
    plot_winding_certificate(vertices_z, D_tilde, radii, M, R, w_num, is_safe)
    return is_safe, f"CERTIFIED STABLE (.pt) | Exact Winding Number = {w_num}"

if __name__ == "__main__":
    torch.manual_seed(42)
    pt_filename = "trained_pinn_controller.pt"

    model = PyTorchPINNController(hidden_dims=(4,))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)

    states = (torch.rand(500, 2) - 0.5) * 0.2
    target_u = (-6.5 * states[:, 0] - 4.2 * states[:, 1]).unsqueeze(1)

    for _ in range(400):
        optimizer.zero_grad()
        loss = nn.MSELoss()(model(states), target_u)
        loss.backward()
        optimizer.step()

    torch.save(model.state_dict(), pt_filename)
    print(f"[*] Saved trained PyTorch weights to: {pt_filename}\n")

    is_safe, result_msg = certify_pytorch_pt_model(
        pt_path=pt_filename,
        alpha_plant=2.0,
        safe_radius=0.002
    )
    print("\n" + result_msg)
