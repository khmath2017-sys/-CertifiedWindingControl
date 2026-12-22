# Assumptions of Use & Operational Envelope (v1.1.0)

Every certificate generated and verified by **NNControlVerifier** is strictly conditional upon the following physical, mathematical, and implementation assumptions:

1. **Continuous-Time Plant Model:** The closed-loop proof models an inverted pendulum in continuous time:
$$\ddot{x}_1 = a \sin(x_1) - d \dot{x}_1 + u, \quad a \in [a_0 - \Delta a, a_0 + \Delta a], \quad d \in [d_0 - \Delta d, d_0 + \Delta d].$$
2. **Unmodeled Dynamics Excluded:** Discrete-time sampling jitter, sensor measurement noise, state-estimator lag, and actuator dynamics/delays are **not** included in the Lyapunov inequality.
3. **Bounded Parametric Uncertainty:** Plant parameters $(a, d)$ must remain strictly within the intervals declared in the certificate's `plant` block throughout operation.
4. **Implementation Gap (`delta_impl`):** The certificate proves properties for the exact mathematical function defined by the `float32` weights stored in `certificate.json`. Any discrepancy between this mathematical evaluation and the deployed embedded code (e.g., compiler optimizations, fast math, or fixed-point quantization) is bounded by the explicit certificate parameter `delta_impl` (assumed, not formally proved).
5. **Local Validity Inside $E$:** Ultimate boundedness holds **only** for trajectories initialized inside the certified invariant ellipsoid $E = \{x \in \mathbb{R}^2 : x^T P x \le c^*\}$, where $E \subseteq \{x : \|x\|_2 \le r\}$. Behavior outside $E$ is uncertified.
6. **Network Architecture Restriction:** The controller must be a feed-forward multilayer perceptron composed exclusively of `Linear` layers with `tanh` hidden activations and a scalar linear output layer.
