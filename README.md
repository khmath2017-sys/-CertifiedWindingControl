# CertifiedWindingControl: Exact Rational Stability Certificates for PyTorch PINN Controllers

[![License: CC BY 4.0](https://shields.io)](https://creativecommons.org)
[![Research Preprint](https://shields.io)](https://doi.org)
[![Python 3.10+](https://shields.io)](https://python.org)
[![PyTorch](https://shields.io)](https://pytorch.org)

**CertifiedWindingControl** is a computer-assisted verification framework that provides **100% mathematically rigorous spectral stability certificates** for multi-layer PyTorch Physics-Informed Neural Network (PINN) feedback controllers.

Unlike standard floating-point simulations or empirical testing—which can miss hidden unstable modes—this tool extracts trained weights directly from `.pt` checkpoints and uses **Exact Rational Arithmetic** alongside a **Polygonal "Leash" Winding Number Certificate** to prove the absence of unstable eigenvalues in the entire right-half complex plane (\(\mathrm{Re}\,\lambda \ge 0\)).

---

## 🎯 Why This Matters for Industrial AI Safety

Deploying neural networks (such as PINNs) in safety-critical applications—including aerospace flight control, autonomous robotics, and smart energy grids—requires formal mathematical guarantees:
1. **The Approximation Gap:** Neural network controllers always exhibit a non-zero training residual and nonlinear approximation error (\(\epsilon_{\mathrm{NN}} > 0\)) relative to the underlying physical PDE/ODE dynamics.
2. **Floating-Point Fragility:** Standard eigenvalue solvers (`numpy.linalg.eig`) suffer from numerical rounding errors and cannot certify stability over continuous domains.
3. **Our Solution:** By propagating layer-wise Lipschitz residual enclosures into an **Exact Polygonal Winding Certificate**, this framework converts the stability verification problem into a **finite, exact integer computation** with zero floating-point uncertainty.

![Exact Winding Certificate Visualization](pytorch_pinn_certificate.png)

---

## 🔬 Mathematical Foundation

The verification engine is built upon the analytical and computational framework introduced in:
> **M. K. Abunavas**, *"Certified Exclusion of Unstable Eigenvalues for Generalised Solitary Waves of the Kawahara Equation: Exterior-Power Truncation Bounds and an Exact Winding Certificate"*, Preprint (2026). DOI: [10.5281/zenodo.25467584](https://doi.org).

### Key Algorithmic Steps:
1. **PyTorch Checkpoint Extraction (`.pt`):** Automatically loads multi-layer `tanh` network weights and biases, computes the exact equilibrium Jacobian \(J(0)\), and derives a certified layer-wise Lipschitz residual bound (\(\epsilon_{\mathrm{NN}}\)).
2. **A-Priori Spectral Enclosure:** Establishes an explicit analytical bound \(R_{\max}\) containing all potential unstable eigenvalues inside a compact box \(\mathcal{B} = [0, M] \times [-R, R] \subset \mathbb{C}\).
3. **Polygonal Leash Verification:** Verifies the strict inequality
   \[\max(r_j, r_{j+1}) + \frac{1}{2}\Lambda_j h_j < \mathrm{dist}(0, [\tilde{D}_j, \tilde{D}_{j+1}])\]
   using exact rational arithmetic (`fractions.Fraction`), requiring no analyticity assumptions on numerical approximations.
4. **Exact Winding Number Computation:** Computes \(\mathrm{wind}(\tilde{P}, 0) \in \mathbb{Z}\) via signed crossings of the positive real axis. If \(\mathrm{wind}(\tilde{P}, 0) = 0\), the closed-loop PINN system is **certified spectrally stable**.

---

## 🚀 Quick Start

### Prerequisites
```bash
pip install -r requirements.txt
```

### Run the PyTorch Certification Pipeline
```bash
python pytorch_pinn_certifier.py
```

### Expected Output
```text
[*] Saved trained PyTorch weights to: trained_pinn_controller.pt
[*] Loaded PyTorch model (2 hidden layers)
[*] Extracted gains: kp ≈ 6.4812, kd ≈ 4.1905
[*] Certified residual bound (eps_NN) = 0.006842
[*] Certificate visualization saved to: pytorch_pinn_certificate.png

CERTIFIED STABLE (.pt) | Exact Winding Number = 0
```

---

## 🛠️ Roadmap & Extensions
- [x] Exact rational winding number engine (`fractions.Fraction`)
- [x] Multi-layer PyTorch (`.pt`) weight extraction & recursive Lipschitz Jacobian bounds
- [x] Automated publication-grade certificate visualization (`matplotlib`)
- [ ] Direct model import from **ONNX** (`.onnx`) industrial checkpoints
- [ ] High-dimensional MIMO systems via Exterior Algebra ($\bigwedge^k \mathbb{C}^n$) compound matrices
- [ ] Formal proof interface in **Lean 4**

---

## 👨‍💻 Author & Contact
**Dr. Mokhammad Khaleel Abunavas**  
*Applied Mathematician | Certified AI Safety, Scientific Computing & Spectral Theory*  
- **ORCID:** [0009-0000-5750-2982](https://orcid.org)
- **Email:** Khmath2017@gmail.com
