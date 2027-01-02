# Plant Specification v1.0 (FROZEN)

**Project:** Certified Patient Envelopes for Hybrid RL Control of a Rehabilitation Elbow Exoskeleton

**Owner:** Muzammil (RL/Evaluation Lead & acting Member B) | **Member:** Hassaan (Classical Control Lead)

**Date:** 2026-11-24

**Status:** **FROZEN (v1.0)**. All open items (D1–D9) are resolved.

Everything in this specification is a binding contract. The vectorized Python plant (`plant/`), the MATLAB/Simulink twin (`simulink/exo_plant.slx`), and every controller (`controllers/`) are built strictly from this document. Any parameter, term, or behavior not specified here is excluded from v1.0.

## 1. Scope and Assumptions

* **Single degree of freedom:** Elbow flexion/extension in the sagittal plane ($1\text{-DOF}$).

* **Kinematic constraints:** The shoulder is fixed with the upper arm hanging vertically; the wrist is fixed; the forearm and hand form a single rigid body.

* **Rigid attachment:** The exoskeleton link is rigidly coupled to the forearm with zero strap compliance, backlash, or transmission stretch.

* **Passive patient:** Voluntary patient torque is identically zero ($\tau_{\text{vol}} = 0$). This is a stated scope limitation of v1.0.

* **Ideal torque actuation:** Actuator electrical dynamics are omitted. The actuator is modeled as an ideal torque source with command saturation, sub-sample transport delay, and reflected rotor inertia.

* **Zero external disturbances and zero payload:** External disturbance torque is $d = 0$, and handheld payload mass is $m_p = 0$ (Decision D4). All resistive patient dynamics arise from passive viscoelasticity, gravity, and velocity-dependent spasticity.

## 2. Coordinates, Units, and Sign Conventions

* **Units:** Strict SI units throughout ($\text{kg}$, $\text{m}$, $\text{s}$, $\text{rad}$, $\text{N}\cdot\text{m}$).

* **Joint angle (**$q$**):** Elbow flexion angle in $\text{rad}$. Full anatomical extension with the forearm hanging vertically downward defines $q = 0\text{ rad}$. Flexion is positive ($q > 0$); extension corresponds to decreasing $q$ ($\dot{q} < 0$).

* **Joint velocity and acceleration (**$\dot{q}, \ddot{q}$**):** First and second time derivatives of $q$ in $\text{rad/s}$ and $\text{rad/s}^2$.

* **Actuator torque (**$\tau$**):** Joint torque in $\text{N}\cdot\text{m}$, where $\tau > 0$ drives flexion.

* **Gravitational acceleration (**$g$**):** Fixed constant $g = 9.81\text{ m/s}^2$. Gravitational torque $m g l \sin(q)$ pulls the limb toward $q = 0$.

* **Stretch direction:** Elbow extension ($\dot{q} < 0$) lengthens the elbow flexors and triggers velocity-dependent spastic resistance.

## 3. Equations of Motion and Mathematical Derivations

Let the saturation operator be $\text{sat}(x) = \text{clip}(x, -\tau_{\max}, +\tau_{\max})$ and the smooth Coulomb friction velocity width be $\epsilon_f = 0.01\text{ rad/s}$.

### 3.1 Subsystem and Combined Dynamics

**Exoskeleton-side dynamics:**

$$
(J_{\text{exo}} + J_{\text{act}})\ddot{q} + b\dot{q} + \tau_c \tanh\left(\frac{\dot{q}}{\epsilon_f}\right) + m_{\text{exo}} g l_{\text{exo}} \sin(q) = \tau_{\text{applied}} - \tau_{\text{int}}
$$

**Limb-side dynamics (interaction torque transmitted to the patient):**

$$
\tau_{\text{int}} = I_f \ddot{q} + b_p \dot{q} + k_p(q - q_0) + m_f g l_c \sin(q) + \tau_{\text{sp}}(\dot{q})
$$

**Combined plant dynamics (integrated by the simulator):**

$$
J_{\text{tot}}\ddot{q} + (b + b_p)\dot{q} + \tau_c \tanh\left(\frac{\dot{q}}{\epsilon_f}\right) + k_p(q - q_0) + \tau_{\text{sp}}(\dot{q}) + G\sin(q) = \tau_{\text{applied}}
$$

where:

$$
J_{\text{tot}} = J_{\text{exo}} + J_{\text{act}} + I_f, \qquad G = (m_f l_c + m_{\text{exo}} l_{\text{exo}})g, \qquad \tau_{\text{applied}}(t) = \text{sat}\big(\tau_{\text{cmd}}(t - T_d)\big)
$$

**Velocity-dependent spasticity torque:**

$$
\tau_{\text{sp}}(\dot{q}) = -k_s \max(-\dot{q} - w_{\text{th}},\, 0)
$$

*(Note: Static Stribeck friction is excluded per Decision D3 to avoid unsourced parameters and ensure smooth numerical agreement between Python and Simulink.)*

### 3.2 Proofs and Physical Consistency Checks

**Proof 3.1 (Elimination of Internal Constraint Torque).**

Substituting the limb-side expression for $\tau_{\text{int}}$ into the right-hand side of the exoskeleton-side equation gives:

$$
(J_{\text{exo}} + J_{\text{act}})\ddot{q} + b\dot{q} + \tau_c \tanh\left(\frac{\dot{q}}{\epsilon_f}\right) + m_{\text{exo}} g l_{\text{exo}} \sin(q) = \tau_{\text{applied}} - \left[I_f \ddot{q} + b_p \dot{q} + k_p(q - q_0) + m_f g l_c \sin(q) + \tau_{\text{sp}}(\dot{q})\right]
$$

Grouping inertial terms $(J_{\text{exo}} + J_{\text{act}} + I_f)\ddot{q} = J_{\text{tot}}\ddot{q}$, viscous damping $(b + b_p)\dot{q}$, and gravitational terms $(m_f l_c + m_{\text{exo}} l_{\text{exo}})g\sin(q) = G\sin(q)$ yields the single combined ODE integrated by the plant, while retaining $\tau_{\text{int}}$ explicitly for clinical safety evaluation. $\blacksquare$

**Proof 3.2 (Spasticity Activation Domain and Sign).**

Consider the two kinematic regimes of $\dot{q}$:

1. *Flexion or sub-threshold extension (*$\dot{q} \ge -w_{\text{th}}$*):* Here $-\dot{q} - w_{\text{th}} \le 0$, so $\max(-\dot{q} - w_{\text{th}}, 0) = 0$ and $\tau_{\text{sp}}(\dot{q}) = 0$.

2. *Super-threshold extension (*$\dot{q} < -w_{\text{th}} \le 0$*):* Here $\vert{}\dot{q}\vert{} = -\dot{q} > w_{\text{th}}$, so $\max(-\dot{q} - w_{\text{th}}, 0) = \vert{}\dot{q}\vert{} - w_{\text{th}} > 0$. Because $k_s > 0$, $\tau_{\text{sp}}(\dot{q}) = -k_s(\vert{}\dot{q}\vert{} - w_{\text{th}}) < 0$ on the left-hand side of the combined ODE. Solving for acceleration:

$$
\ddot{q} = \frac{1}{J_{\text{tot}}}\Big[\tau_{\text{applied}} - \tau_{\text{sp}}(\dot{q}) - \dots\Big] = \frac{1}{J_{\text{tot}}}\Big[\tau_{\text{applied}} + k_s(\vert{}\dot{q}\vert{} - w_{\text{th}}) - \dots\Big]
$$

Thus $-\tau_{\text{sp}}(\dot{q}) > 0$ exerts a positive (flexion-directed) braking torque that opposes elbow extension. Per McCrea et al. (2003), linear velocity scaling is empirically validated for extension speeds of $30\text{--}180^\circ/\text{s}$ ($0.5236\text{--}3.1416\text{ rad/s}$) and angles of $60\text{--}165^\circ$. $\blacksquare$

**Proof 3.3 (Coordinate Transformation of Passive Rest Angle** $q_0$**).**

McCrea et al. (2003) define full elbow extension at $\theta_{\text{McCrea}} = 180^\circ$ with flexion decreasing toward $0^\circ$, reporting a passive elastic offset angle $\theta_{0,\text{McCrea}} \approx 100^\circ$. Mapping into the specification coordinate frame ($q = 0\text{ rad}$ at full extension, flexion positive):

$$
q_0 = \pi - \theta_{0,\text{McCrea}} = 180^\circ - 100^\circ = 80^\circ = 1.3963\text{ rad}
$$

which coincides with the midpoint of the $30^\circ\text{--}130^\circ$ functional elbow arc (Morrey et al., 1981). $\blacksquare$

## 4. Parameter Definitions and Uncertainty Budget

Parameter roles are classified as:

* $P$ **(Patient parameter):** Defines the certified envelope axes.

* $D$ **(Device parameter):** Sampled as nuisance uncertainty across trials; not plotted as envelope axes.

* $F$ **(Fixed constant):** Held deterministic at its nominal value.

| Symbol | Meaning | Unit | Nominal | Lower ($L$) | Upper ($U$) | Role | Sampled? | Distribution | GUM Row | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| $m_f$ | Forearm + hand mass | $\text{kg}$ | $1.557$ | $0.829$ | $2.286$ | $P$ | Yes (joint, Sec. 5) | Uniform (coupled $u$) | 5 | 
| $l_c$ | Forearm + hand COM distance | $\text{m}$ | $0.1807$ | $0.1580$ | $0.2033$ | $P$ | Yes (joint, Sec. 5) | Uniform (coupled $u$) | 6 | 
| $I_f$ | Forearm + hand inertia about elbow | $\text{kg}\cdot\text{m}^2$ | $0.0807$ | $0.0285$ | $0.1328$ | $P$ | Yes (joint, Sec. 5) | Uniform (coupled $u$) | 7 | 
| $k_p$ | Passive joint stiffness | $\text{N}\cdot\text{m}/\text{rad}$ | $0.8965$ | $0.013$ | $1.78$ | $P$ | Yes (independent) | $\mathcal{U}(L, U)$ | 8 | 
| $b_p$ | Passive joint damping | $\text{N}\cdot\text{m}\cdot\text{s}/\text{rad}$ | $0.025$ | $0.003$ | $0.047$ | $P$ | Yes (independent) | $\mathcal{U}(L, U)$ | 9 | 
| $k_s$ | Spasticity velocity gain ($70\text{ kg}$ ref.) | $\text{N}\cdot\text{m}\cdot\text{s}/\text{rad}$ | $0.75$ | $0.06$ | $1.45$ | $P$ | Yes (independent) | $\mathcal{U}(L, U)$ | 10 (D1) | 
| $w_{\text{th}}$ | Spasticity velocity threshold | $\text{rad/s}$ | $0.143$ | $0.0$ | $0.286$ | $P$ | Yes (independent) | $\mathcal{U}(L, U)$ | 11 (D1) | 
| $J_{\text{exo}}$ | Exoskeleton link inertia about elbow | $\text{kg}\cdot\text{m}^2$ | $0.02759$ | $0.02483$ | $0.03035$ | $D$ | Yes (independent) | $\mathcal{U}(L, U)$ | 12 | 
| $J_{\text{act}}$ | Actuator reflected inertia | $\text{kg}\cdot\text{m}^2$ | $0.039$ | $0.008$ | $0.070$ | $D$ | Yes (independent) | $\mathcal{U}(L, U)$ | 23 | 
| $b$ | Servo viscous friction | $\text{N}\cdot\text{m}\cdot\text{s}/\text{rad}$ | $0.32$ | $0.0$ | $0.64$ | $D$ | Yes (independent) | $\mathcal{U}(L, U)$ | 13 | 
| $\tau_c$ | Coulomb friction amplitude | $\text{N}\cdot\text{m}$ | $1.18$ | $0.59$ | $1.77$ | $D$ | Yes (independent) | $\mathcal{U}(L, U)$ | 14 | 
| $m_{\text{exo}}$ | Exoskeleton link mass | $\text{kg}$ | $0.9406$ | $0.8465$ | $1.0347$ | $D$ | Yes (independent) | $\mathcal{U}(L, U)$ | 21 | 
| $l_{\text{exo}}$ | Exoskeleton link COM distance | $\text{m}$ | $0.1367$ | $0.1298$ | $0.1435$ | $D$ | Yes (independent) | $\mathcal{U}(L, U)$ | 22 | 
| $T_d$ | Command transport delay | $\text{ms}$ | $3$ | $1$ | $5$ | $D$ | Yes (discrete) | $\mathcal{U}\{1,2,3,4,5\}$ | 18 (D2) | 
| $\tau_{\max}$ | Actuator torque saturation limit | $\text{N}\cdot\text{m}$ | $11.18$ | $10.64$ | $11.74$ | $F$ | No (nominal) | Fixed | 17 | 
| $\sigma_q$ | Encoder quantization step | $\text{rad}$ | $2.557 \times 10^{-4}$ | — | — | $F$ | No (applied) | Fixed | 19 | 
| $q_0$ | Passive elastic rest angle | $\text{rad}$ | $1.3963$ | — | — | $F$ | No (nominal) | Fixed ($80^\circ$) | D5 | 
| $\epsilon_f$ | Coulomb $\tanh$ smoothing width | $\text{rad/s}$ | $0.01$ | — | — | $F$ | No (nominal) | Fixed | D3 | 

*Sources:* $k_s$ bounds from McCrea et al. (2003) normalized to a $70\text{ kg}$ reference body mass; $w_{\text{th}}$ bounds ($0\text{--}16.4^\circ/\text{s}$) from Schmit and Rymer (2001); anthropometric bounds ($m_f, l_c, I_f$) from de Leva (1996). Removed items: Stribeck velocity (row 15, D3), payload $m_p$ (row 16, D4), and servo load feedback (row 20, D9).

## 5. Sampling Rules

1. **Joint anthropometric coupling (**$u$**):** The three segment parameters $(m_f, l_c, I_f)$ are driven by a single latent size variable $u \sim \mathcal{U}(0, 1)$ via $x = L_x + u(U_x - L_x)$ for $x \in \{m_f, l_c, I_f\}$. This prevents anatomically impossible combinations (e.g., high mass with minimal inertia) and reduces the $7$ patient parameters to an **effective** $5$**-dimensional patient envelope** $(u, k_p, b_p, k_s, w_{\text{th}})$.

2. **Independent parameter draws:** Patient parameters $(k_p, b_p, k_s, w_{\text{th}})$ and device parameters $(J_{\text{exo}}, J_{\text{act}}, b, \tau_c, m_{\text{exo}}, l_{\text{exo}})$ are sampled independently from $\mathcal{U}(L, U)$. *(Note: Although* $b$ *and* $\tau_c$ *originate from a common datasheet estimate, independent uniform sampling is adopted in v1.0 and documented as a modeling assumption.)*

3. **Discrete transport delay:** $T_d$ is drawn uniformly from the integer set $\{1, 2, 3, 4, 5\}\text{ ms}$ (corresponding to $1$ to $5$ plant integration steps).

4. **Seeded reproducibility:** Each simulated patient-device instance is generated from an explicit NumPy `Generator` seed and logged alongside its full parameter vector.

## 6. Timing, Numerics, and Simulation Boundary Conditions

* **Plant integration:** Fixed-step $4\text{th}$-order Runge-Kutta ($\text{RK4}$) with integration step $\Delta t = 1\text{ ms}$ ($0.001\text{ s}$).

* **Controller execution rate:** $200\text{ Hz}$ ($T_s = 5\text{ ms} = 5\Delta t$). The controller is queried at discrete ticks $t_k = k T_s$ ($k = 0, 1, 2, \dots$), and its command $\tau_{\text{cmd}}[k]$ is held constant (zero-order hold) across the $5$ sub-steps $[t_k, t_k + 5\Delta t)$.

* **Saturation and sub-sample delay order:** At every controller tick, saturation is applied immediately: $\tau_{\text{sat}}[k] = \text{sat}(\tau_{\text{cmd}}[k])$. Inside the $1\text{ ms}$ plant loop at plant step $n \in \{0, 1, 2, \dots\}$, the applied torque is read from a circular FIFO buffer of length $D_n = T_d / \Delta t \in \{1, 2, 3, 4, 5\}$ steps: $\tau_{\text{applied}}[n] = \tau_{\text{sat,buf}}[n - D_n]$.

* **Initial conditions (**$t = 0$**):**

  * Mechanical state: $q(0) = q_{\text{ref}}(0) = 0.5236\text{ rad}$ ($30^\circ$) and $\dot{q}(0) = 0\text{ rad/s}$.

  * Delay buffer initialization: $\tau_{\text{sat,buf}}[n - D_n] = 0\text{ N}\cdot\text{m}$ for all $n < D_n$ (zero torque prior to $t = 0$).

* **Sensor quantization and finite-difference velocity:**

  * At tick $k$, the harness quantizes the true joint angle using round-to-nearest integer ticks:
    

    $$
    q_{\text{meas}}[k] = \text{round}\left(\frac{q(t_k)}{\sigma_q}\right)\sigma_q
    $$

  * No additive Gaussian sensor noise is injected; encoder quantization is the sole measurement noise source.

  * Discrete velocity is computed by backward difference on quantized positions, initialized to zero at $k = 0$:
    

    $$
    \dot{q}_{\text{meas}}[0] = 0\text{ rad/s}, \qquad \dot{q}_{\text{meas}}[k] = \frac{q_{\text{meas}}[k] - q_{\text{meas}}[k-1]}{T_s} \quad (k \ge 1)
    $$

* **Reference signals:** $q_{\text{ref}}(t_k), \dot{q}_{\text{ref}}(t_k), \ddot{q}_{\text{ref}}(t_k)$ are exact and noise-free.

**Proof 6.1 (Encoder Finite-Difference Velocity Noise Floor).**

Modeling quantization error $e_q[k] = q_{\text{meas}}[k] - q(t_k)$ as independent and uniformly distributed on $[-\sigma_q/2, +\sigma_q/2]$, its variance is $\text{Var}(e_q) = \sigma_q^2 / 12$. The velocity error $\Delta e_q / T_s = (e_q[k] - e_q[k-1]) / T_s$ therefore has RMS magnitude:

$$
\sigma_{\dot{q}} = \frac{\sqrt{2\,\text{Var}(e_q)}}{T_s} = \frac{\sigma_q}{\sqrt{6}\,T_s} = \frac{2.557 \times 10^{-4}\text{ rad}}{\sqrt{6} \times 0.005\text{ s}} \approx 0.0209\text{ rad/s}
$$

confirming the $\approx 0.02\text{ rad/s}$ RMS velocity noise floor provided to all controllers. $\blacksquare$

## 7. Controller Interface and Information Symmetry

Every classical and RL controller must inherit from the common vectorized base interface (`controllers/base.py`):

```
class Controller:
    def reset(self, n_envs: int, nominal_params: dict) -> None:
        ...

    def act(self, obs: dict) -> np.ndarray:
        # obs keys: "q", "qd", "q_ref", "qd_ref", "qdd_ref", "t"
        # Each array has shape (n_envs,), dtype float64
        # Returns: unconstrained torque command tau_cmd, shape (n_envs,)
        ...

```

**Information symmetry rules:**

1. Controllers receive only `obs` ($q_{\text{meas}}, \dot{q}_{\text{meas}}, q_{\text{ref}}, \dot{q}_{\text{ref}}, \ddot{q}_{\text{ref}}, t$) and the `nominal_params` dictionary (nominal column of Section 4).

2. Feedforward acceleration $\ddot{q}_{\text{ref}}$ is available to **all** controllers (Decision D6).

3. Controllers never observe sampled patient parameters $(m_f, l_c, I_f, k_p, b_p, k_s, w_{\text{th}})$, sampled device parameters, unquantized states $(q, \dot{q})$, or interaction torque $\tau_{\text{int}}$.

4. Saturation, delay, and quantization are applied exclusively by the harness.

## 8. Reference Trajectories and Clinical Specification (Decision D7)

### 8.1 Passive-Following Reference Trajectories

All tasks start at $q_{\text{ref}}(0) = 30^\circ = 0.5236\text{ rad}$ with $\dot{q}_{\text{ref}}(0) = 0\text{ rad/s}$ and sweep the $30^\circ\text{--}130^\circ$ ($0.5236\text{--}2.2689\text{ rad}$) functional arc (Morrey et al., 1981):

* **Task A (Quintic Minimum-Jerk Reach, Hold, and Return):**

  For a movement segment of duration $T_{\text{move}}$ starting at $t_0$ from $q_{\text{start}}$ to $q_{\text{end}}$ with normalized time $\tau = (t - t_0)/T_{\text{move}} \in [0, 1]$:
  

  $$
  q_{\text{ref}}(t) = q_{\text{start}} + (q_{\text{end}} - q_{\text{start}})(10\tau^3 - 15\tau^4 + 6\tau^5)
  $$

  
  Each trial consists of five segments: (1) $0.5\text{ s}$ hold at $q_a = 30^\circ$; (2) flexion from $30^\circ$ to $q_b = 130^\circ$ over $T_{\text{move}}$; (3) $1.0\text{ s}$ hold at $130^\circ$; (4) extension from $130^\circ$ to $30^\circ$ over $T_{\text{move}}$; (5) $0.5\text{ s}$ hold at $30^\circ$.

  * **Task A-Slow:** $T_{\text{move}} = 4.0\text{ s}$, total duration $T_{\text{end}} = 10.0\text{ s}$.

  * **Task A-Fast:** $T_{\text{move}} = 2.0\text{ s}$, total duration $T_{\text{end}} = 6.0\text{ s}$.

* **Task B (Continuous Negative-Cosine Sinusoid):**

  Two complete cycles of a cosine trajectory centered at $q_{\text{mid}} = 80^\circ = 1.3963\text{ rad}$ with amplitude $A = 50^\circ = 0.8727\text{ rad}$:
  

  $$
  q_{\text{ref}}(t) = q_{\text{mid}} - A\cos(2\pi f t), \qquad t \in [0, T_{\text{end}}], \quad T_{\text{end}} = \frac{2}{f}
  $$

  * **Task B-Slow:** $f = 0.2\text{ Hz}$, total duration $T_{\text{end}} = 10.0\text{ s}$.

  * **Task B-Fast:** $f = 0.4\text{ Hz}$, total duration $T_{\text{end}} = 5.0\text{ s}$.

**Proof 8.1 (Trajectory Boundary Smoothness and McCrea Validity Bounds).**

1. *Smooth start:* For Task B, $q_{\text{ref}}(0) = 80^\circ - 50^\circ\cos(0) = 30^\circ = q(0)$ and $\dot{q}_{\text{ref}}(0) = 2\pi f A \sin(0) = 0 = \dot{q}(0)$, eliminating initial step discontinuities.

2. *Peak velocities:* For the quintic polynomial $s(\tau) = 10\tau^3 - 15\tau^4 + 6\tau^5$, $\dot{s}(\tau) = 30\tau^2(1-\tau)^2$ achieves its maximum at $\tau = 0.5$ with $\dot{s}(0.5) = 30/16 = 1.875$. Over $\vert{}q_b - q_a\vert{} = 100^\circ$ ($1.7453\text{ rad}$):

   * **A-Slow (**$T_{\text{move}} = 4.0\text{ s}$**):** $\vert{}\dot{q}_{\text{ref}}\vert{}_{\max} = 1.875 \times 100^\circ / 4.0 = 46.88^\circ/\text{s}$ ($0.8181\text{ rad/s}$).

   * **A-Fast (**$T_{\text{move}} = 2.0\text{ s}$**):** $\vert{}\dot{q}_{\text{ref}}\vert{}_{\max} = 1.875 \times 100^\circ / 2.0 = 93.75^\circ/\text{s}$ ($1.6362\text{ rad/s}$).
     For Task B, $\vert{}\dot{q}_{\text{ref}}\vert{}_{\max} = 2\pi f A$ with $A = 50^\circ$:

   * **B-Slow (**$f = 0.2\text{ Hz}$**):** $\vert{}\dot{q}_{\text{ref}}\vert{}_{\max} = 2\pi(0.2)(50^\circ) = 62.83^\circ/\text{s}$ ($1.0966\text{ rad/s}$).

   * **B-Fast (**$f = 0.4\text{ Hz}$**):** $\vert{}\dot{q}_{\text{ref}}\vert{}_{\max} = 2\pi(0.4)(50^\circ) = 125.66^\circ/\text{s}$ ($2.1932\text{ rad/s}$).
     All four tasks exceed the upper spasticity threshold $w_{\text{th},\max} = 0.286\text{ rad/s} = 16.39^\circ/\text{s}$ during extension while remaining strictly inside McCrea et al.'s $[30^\circ/\text{s}, 180^\circ/\text{s}]$ linear validation range. $\blacksquare$

### 8.2 Signed Clinical Specification Margin

Each simulated rollout is evaluated over discrete plant samples $t \in [0, T_{\text{end}}]$ via three dimensionless sub-margins:

$$
m_{\text{rom}} = \frac{\min\big(\min_t q(t) - q_{\min},\; q_{\max} - \max_t q(t)\big)}{q_{\max} - q_{\min}}
$$

$$
m_{\text{track}} = \frac{e_{\max} - \text{RMS}\big(q(t) - q_{\text{ref}}(t)\big)}{e_{\max}}
$$

$$
m_{\text{int}} = \frac{\tau_{\text{int,max}} - \max_t |\tau_{\text{int}}(t)|}{\tau_{\text{int,max}}}
$$

$$
\text{margin} = \min(m_{\text{rom}},\; m_{\text{track}},\; m_{\text{int}})
$$

A trial satisfies the clinical specification if and only if $\text{margin} \ge 0$. Here $\tau_{\text{int,max}} = \gamma_\tau \max_t |\tau_{\text{int,ideal}}(t)|$, where $\tau_{\text{int,ideal}}(t)$ is the exact limb-side torque required to track the reference trajectory for that specific patient:

$$
\tau_{\text{int,ideal}}(t) = I_f \ddot{q}_{\text{ref}}(t) + b_p \dot{q}_{\text{ref}}(t) + k_p\big(q_{\text{ref}}(t) - q_0\big) + m_f g l_c \sin\big(q_{\text{ref}}(t)\big) + \tau_{\text{sp}}\big(\dot{q}_{\text{ref}}(t)\big)
$$

**Proof 8.2 (Well-Posedness of** $m_{\text{rom}}$ **and Necessity of Patient-Normalized Torque Scaling).**

1. *ROM span normalization:* Splitting $[q_{\min}, q_{\max}]$ into two one-sided margins $\min_t q - q_{\min} \ge 0$ and $q_{\max} - \max_t q \ge 0$ normalized by the positive arc width $q_{\max} - q_{\min} > 0$ avoids division by zero when $q_{\min} = 0$ and preserves shift invariance under coordinate offsets.

2. *Static gravity lower bound on* $\tau_{\text{int}}$*:* At $q = 90^\circ$ ($\sin q = 1$), the heaviest patient ($m_{f,\max} = 2.286\text{ kg}$, $l_{c,\max} = 0.2033\text{ m}$) requires a static gravity-support interaction torque of:
   

   $$
   \tau_{\text{grav},\max} = m_{f,\max}\, g\, l_{c,\max} = 2.286 \times 9.81 \times 0.2033 = 4.559\text{ N}\cdot\text{m}
   $$

   
   Any fixed global limit $\tau_{\text{int,max}} < 4.56\text{ N}\cdot\text{m}$ would automatically fail high-mass patients even under zero tracking error ($q \equiv q_{\text{ref}}$). Scaling $\tau_{\text{int,max}}$ by $\gamma_\tau > 1$ relative to $\max_t |\tau_{\text{int,ideal}}(t)|$ ensures that ideal tracking achieves $m_{\text{int}} = 1 - \gamma_\tau^{-1} > 0$ uniformly across all patient sizes. $\blacksquare$

### 8.3 Pre-Registered Thresholds and Sensitivity Sweep

All primary claims use the **Nominal** thresholds; **Strict** ($-50\%$ allowance) and **Lenient** ($+50\%$ allowance) sweeps verify rank stability of the controllers across threshold stringency.

| Requirement | Nominal (Pre-Registered) | Strict ($-50\%$ allowance) | Lenient ($+50\%$ allowance) | Basis | 
| ----- | ----- | ----- | ----- | ----- | 
| **ROM bounds** $[q_{\min}, q_{\max}]$ | $[25^\circ, 135^\circ]$ ($[0.4363, 2.3562]\text{ rad}$) | $[27.5^\circ, 132.5^\circ]$ ($[0.4800, 2.3126]\text{ rad}$) | $[22.5^\circ, 137.5^\circ]$ ($[0.3927, 2.3998]\text{ rad}$) | Morrey et al. (1981) $30\text{--}130^\circ$ arc + $\pm 5^\circ$ buffer (assumed) | 
| **Tracking bound** $e_{\max}$ | $0.050\text{ rad}$ RMS ($2.86^\circ$) | $0.025\text{ rad}$ RMS ($1.43^\circ$) | $0.075\text{ rad}$ RMS ($4.30^\circ$) | Assumed (informed by $0.032\text{ rad}$ PAM literature benchmark) | 
| **Torque multiplier** $\gamma_\tau$ | $1.50$ ($50\%$ headroom) | $1.25$ ($25\%$ headroom) | $1.75$ ($75\%$ headroom) | Assumed patient-normalized safety headroom | 

## 9. Population Splits, Sample Sizes, and RQ2 Grid Design (Decision D8)

To test Hypothesis H2 (degradation of pure RL near and beyond its training boundary) without data leakage, five strictly disjoint patient sets are defined:

| Split | Patient Parameter Support ($P$) | Device Support ($D$) | Sample Size $N$ | Role in Pipeline | 
| ----- | ----- | ----- | ----- | ----- | 
| **Training / Tuning** | Central $60\%$: $u \in [0.2, 0.8]$ and $[L + 0.2(U-L),\; L + 0.8(U-L)]$ on $(k_p, b_p, k_s, w_{\text{th}})$ | Full $[L, U]$ | $100$ trials (classical); continuous draws (RL) | Optuna classical tuning & RL domain randomization | 
| **Surrogate Fit** | Full $100\%$ GUM box ($u \in [0, 1]$, $[L, U]$) | Full $[L, U]$ | $1{,}000$ patients | Train margin surrogate $\hat{m}(x_P)$ | 
| **Conformal Calibration** | Full $100\%$ GUM box ($u \in [0, 1]$, $[L, U]$) | Full $[L, U]$ | $1{,}000$ patients | Compute split-conformal quantile at $1 - \alpha = 0.95$ | 
| **Held-Out Test** | Full $100\%$ GUM box ($u \in [0, 1]$, $[L, U]$) | Full $[L, U]$ | $1{,}000$ patients | Empirical coverage & certified volume (RQ1) | 
| **Shifted Test** | Documented GUM parameter shifts | Full $[L, U]$ | $1{,}000$ patients / scenario | Out-of-distribution coverage & shift recovery (RQ3) | 

**Proof 9.1 (Calibration Sample Size Precision).**

At target nominal coverage $1 - \alpha = 0.95$ with $N_{\text{cal}} = 1{,}000$ exchangeable calibration samples, the standard error of empirical coverage on an independent test set is bounded by the binomial standard deviation:

$$
\text{SE}(\hat{c}) \approx \sqrt{\frac{\alpha(1-\alpha)}{N_{\text{cal}}}} = \sqrt{\frac{0.05 \times 0.95}{1000}} \approx 0.00689 \quad (\pm 0.69\text{ percentage points})
$$

keeping finite-sample conformal variance under $0.7\%$ while executing well within the $1{,}000$-patients-per-minute runtime target. $\blacksquare$

**Proof 9.2 (Dimensionality Reduction for the RQ2 Exhaustive Grid Baseline).**

A uniform grid with $k = 10$ points per axis over all $d_P = 5$ effective patient dimensions requires $10^5 = 100{,}000$ grid nodes (or $20^5 = 3.2 \times 10^6$ nodes at $k = 20$), before averaging over device nuisance uncertainty $D$. Consequently, RQ2 evaluates sample efficiency against dense $20 \times 20$ grids ($400$ nodes each, averaged over $M$ device draws) on **two clinically primary 2D slices** with remaining patient axes held at nominal:

1. **Limb Size vs. Spasticity:** $(u, k_s) \in [0, 1] \times [0.06, 1.45]$.

2. **Passive Stiffness vs. Spasticity:** $(k_p, k_s) \in [0.013, 1.78] \times [0.06, 1.45]$. $\blacksquare$

## 10. Verification and Python–Simulink Cross-Check Protocol

1. **Analytic Pendulum Verification (Python Unit Test):**

   Setting $b = b_p = \tau_c = k_p = k_s = 0$, $\tau_{\text{cmd}} = 0$, and releasing from a small angle $q(0) = 0.05\text{ rad}$ with $\dot{q}(0) = 0$, the simulated oscillation period must match the linearized analytic pendulum period:
   

   $$
   T_{\text{analytic}} = 2\pi\sqrt{\frac{J_{\text{tot}}}{G}}
   $$

   
   to within $0.1\%$ relative error.

2. **Python vs. Simulink Equivalence:**

   Using identical nominal parameters, fixed-step $\text{RK4}$ at $\Delta t = 1\text{ ms}$, and identical open-loop step and sinusoidal torque inputs over $5.0\text{ s}$:
   

   $$
   \max_{t \in [0, 5]} \big|q_{\text{Py}}(t) - q_{\text{Sim}}(t)\big| \le 10^{-3}\text{ rad}, \qquad \text{RMS}\big(q_{\text{Py}} - q_{\text{Sim}}\big) \le 10^{-4}\text{ rad}
   $$

## 11. Freeze Sign-Off and Change Control

This specification is **FROZEN as v1.0** upon sign-off by **Muzammil** and **Hassaan**. No equation, parameter bound, sampling rule, timing constant, observation key, or clinical margin formula may be altered without mutual agreement from both leads and a dated entry in `spec/decision_log.md`.

## 12. Resolved Decision Audit Log (D1–D9)

| ID | Topic | Locked Resolution | 
| ----- | ----- | ----- | 
| **D1** | Spasticity parameters & body mass | $k_s \in [0.06, 1.45]\text{ N}\cdot\text{m}\cdot\text{s}/\text{rad}$ ($70\text{ kg}$ ref., McCrea et al., 2003); $w_{\text{th}} \in [0, 0.286]\text{ rad/s}$ (Schmit & Rymer, 2001). | 
| **D2** | Transport delay resolution | $T_d \in \{1, 2, 3, 4, 5\}\text{ ms}$ applied in whole $1\text{ ms}$ plant steps inside the integration loop after saturation. | 
| **D3** | Friction model | Smooth Coulomb $\tau_c \tanh(\dot{q}/\epsilon_f)$ ($\epsilon_f = 0.01\text{ rad/s}$) + viscous $b\dot{q}$; Stribeck term removed. | 
| **D4** | Handheld payload | $m_p = 0$ in v1.0; $m_p$ and $l_p$ removed from equations and parameter table. | 
| **D5** | Passive spring rest angle | $q_0 = 1.3963\text{ rad}$ ($80^\circ$), matching $\theta_{0,\text{McCrea}} = 100^\circ$ under $q_0 = \pi - \theta_0$. | 
| **D6** | Acceleration feedforward | $\ddot{q}_{\text{ref}}$ provided in `obs` and permitted for all controllers. | 
| **D7** | Trajectories & clinical margins | Tasks A-Slow/A-Fast (minimum-jerk $30^\circ\text{--}130^\circ$) and B-Slow/B-Fast (cosine $0.2/0.4\text{ Hz}$); span-normalized $m_{\text{rom}}$ and patient-normalized $\tau_{\text{int,max}} = 1.5\max_t\vert{}\tau_{\text{int,ideal}}\vert{}$ with $\pm 50\%$ allowance sweeps. | 
| **D8** | Training vs. calibration splits | Central $60\%$ patient box for training/tuning; full $100\%$ GUM box for surrogate ($1{,}000$), calibration ($1{,}000$), and test ($1{,}000$); $20 \times 20$ 2D slices for RQ2 grid comparison. | 
| **D9** | Servo load feedback | Excluded; no controller observes internal load feedback or $\tau_{\text{int}}$. | 
