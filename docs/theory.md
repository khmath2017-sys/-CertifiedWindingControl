# Mathematical Conditions & Code Traceability (`verifier.py`)

Let $x = (x_1, x_2)^T \in \mathbb{R}^2$ denote angle and angular velocity, and let $u = \mathrm{NN}(x) + \delta(x)$ with $|\delta(x)| \le \delta_{\mathrm{impl}}$.

| Condition ID | Mathematical Requirement | Code Reference (`nonlinear_lyapunov/verifier.py`) |
| :--- | :--- | :--- |
| **C1 (Domain & Bounds)** | $r > 0$, $u_{\max} > 0$, $\Delta a \ge 0$, $\Delta d \ge 0$, $\delta_{\mathrm{impl}} \ge 0$. | Lines 99–101 (`trusted_check`) |
| **C2 (Zero Offset & Jacobian)** | Rigorous interval enclosures $c_0 \ge |\mathrm{NN}(0)|$ and $J_{\mathrm{nom}} \pm \epsilon_J \ni \nabla \mathrm{NN}(0)$ via 60-digit interval arithmetic (`mpmath.iv`). | Lines 65–81 (`net_at_zero`), Lines 103–107 |
| **C3 (Hurwitz Linearization)** | Nominal closed-loop matrix $A = \begin{bmatrix} 0 & 1 \\ -s & -t \end{bmatrix}$ has $s = -J_{\mathrm{nom},1} - a_0 > 0$ and $t = -J_{\mathrm{nom},2} + d_0 > 0$. | Lines 109–115 |
| **C4 (Exact Lyapunov Identity)** | Symmetric $P \succ 0$ satisfies $A^T P + P A = -I$ identically in exact rational arithmetic (`fractions.Fraction`). | Lines 117–133 |
| **C5 (Residual Nonlinearity Bound)** | Using $\sup_{z} |\tanh''(z)| = \frac{4}{3\sqrt{3}} < \frac{77}{100}$ and exact spectral norm upper bounds (`spec_norm_ub`), $\|\mathrm{NN}(x) - \mathrm{NN}(0) - J_{\mathrm{nom}}x\| \le (\epsilon_{\mathrm{NN}} + \epsilon_J)\|x\|_2$ on $\|x\|_2 \le r$. | Lines 42–63 (`spec_norm_ub`), Lines 83–93 (`eps_nn_bound`), Lines 137–139 |
| **C6 (Contraction Margin)** | Total perturbation $\epsilon_{\mathrm{tot}} = \epsilon_{\mathrm{NN}} + \epsilon_J + \frac{a_0 + \Delta a}{6}r^2 + \Delta a + \Delta d$ satisfies $\kappa = 1 - 2\|P e_2\|_2 \epsilon_{\mathrm{tot}} > 0$. | Lines 136–146 |
| **C7 (Ultimate Ball Containment)** | Ultimate radius $\rho_{\min} = \frac{2\|P e_2\|_2 (c_0 + \delta_{\mathrm{impl}})}{\kappa}$ satisfies $\lambda_{\max}(P)\rho_{\min}^2 < c^* = \lambda_{\min}(P)r^2$, ensuring $B_{\rho_{\min}} \subsetneq E \subseteq B_r$. | Lines 148–157 |
| **C8 (Actuator Saturation)** | Worst-case control effort $u_{\mathrm{bound}} = c_0 + (\|J_{\mathrm{nom}}\|_1 + \epsilon_J + \epsilon_{\mathrm{NN}})r + \delta_{\mathrm{impl}} \le u_{\max}$. | Lines 159–163 |
| **C9 (Cryptographic Integrity)** | Canonical SHA-256 digest matches all serialized rational weights, plant parameters, and Lyapunov invariants. | Lines 168–221 (`compute_certificate_hash`, `verify_certificate_dict`) |