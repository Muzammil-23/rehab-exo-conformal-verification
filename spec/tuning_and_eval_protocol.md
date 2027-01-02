# Tuning, Sampling, and Clinical Evaluation Protocol

**Project:** Certified Patient Envelopes for Hybrid RL Control of a Rehabilitation Elbow Exoskeleton

**Owners:** Muzammil (RL & Evaluation Lead) & Hassaan (Classical Control Lead)

**Date:** 2026-11-27

**Status:** **PRE-REGISTERED (v1.0)** — Companion protocol to frozen `spec/plant_spec.md` (v1.0).

This document defines the exact implementation rules for generating the central $60\%$ training distribution, sharing a common validation bank across classical and reinforcement learning (RL) tuning, enforcing clinical safety limits, and auditing the $100$-trial tuning budget across all controllers.

---

## 1. Generating the Central 60% Patient Samples (Training & Tuning)

To evaluate Hypothesis H2 (degradation of pure RL near and beyond its training boundary), every patient parameter axis $x \in P$ is restricted during training and hyperparameter tuning to the central $60\%$ of its full GUM range $[L_x, U_x]$, trimming $20\%$ from both the lower and upper tails:

$$
[L_{x,\text{train}},\; U_{x,\text{train}}] = \big[L_x + 0.2(U_x - L_x),\;\; L_x + 0.8(U_x - L_x)\big]
$$

Meanwhile, all $7$ device nuisance parameters ($J_{\text{exo}}, J_{\text{act}}, b, \tau_c, m_{\text{exo}}, l_{\text{exo}}, T_d$) continue to be sampled across their full $100\%$ GUM ranges $[L, U]$ so controllers are exposed to realistic hardware uncertainty during tuning.

### 1.1 Exact Training Sampling Equations & Bounds

1. **Coupled Anthropometrics ($m_f, l_c, I_f$):**
   A single latent anthropometric size variable is drawn per patient from $u \sim \mathcal{U}(0.2, 0.8)$ and mapped linearly across all three segment parameters simultaneously via $x = L_x + u(U_x - L_x)$:
   * Forearm + hand mass: $m_f \in [1.1202,\; 1.9946]\ \text{kg}$ (full GUM range: $[0.8288,\; 2.2861]\ \text{kg}$)
   * Forearm + hand COM distance: $l_c \in [0.1671,\; 0.1942]\ \text{m}$ (full GUM range: $[0.1580,\; 0.2033]\ \text{m}$)
   * Forearm + hand inertia: $I_f \in [0.0494,\; 0.1120]\ \text{kg}\cdot\text{m}^2$ (full GUM range: $[0.0285,\; 0.1328]\ \text{kg}\cdot\text{m}^2$)

2. **Independent Physiological Axes ($k_p, b_p, k_s, w_{\text{th}}$):**
   Each remaining patient parameter is drawn independently from a uniform distribution over its central $60\%$ interval using a single seeded NumPy `Generator`:
   * Passive joint stiffness: $k_p \sim \mathcal{U}(0.3664,\; 1.4266)\ \text{N}\cdot\text{m}/\text{rad}$ (full GUM range: $[0.013,\; 1.78]$)
   * Passive joint damping: $b_p \sim \mathcal{U}(0.0118,\; 0.0382)\ \text{N}\cdot\text{m}\cdot\text{s}/\text{rad}$ (full GUM range: $[0.003,\; 0.047]$)
   * Spasticity velocity gain: $k_s \sim \mathcal{U}(0.3380,\; 1.1720)\ \text{N}\cdot\text{m}\cdot\text{s}/\text{rad}$ (full GUM range: $[0.06,\; 1.45]$)
   * Spasticity velocity threshold: $w_{\text{th}} \sim \mathcal{U}(0.0572,\; 0.2288)\ \text{rad}/\text{s}$ (full GUM range: $[0.0,\; 0.286]$)

3. **Device Nuisance Parameters ($D$):**
   Sampled independently per patient-device instance across their full $100\%$ GUM bounds ($T_d \sim \mathcal{U}\{1, 2, 3, 4, 5\}\ \text{ms}$ in integer plant steps).

---

## 2. Common Patient Dataset for Classical and RL Tuning

To guarantee strict fairness and zero data leakage between controller tuning and conformal evaluation:

1. **Zero Overlap with Evaluation Sets:**
   No patient-device instance from the Surrogate Fit ($N = 1{,}000$), Conformal Calibration ($N = 1{,}000$), Held-Out Test ($N = 1{,}000$), or Population-Shift Test ($N = 1{,}000$ per scenario) sets may ever be accessed during classical gain tuning, RL hyperparameter search, or RL policy training.

2. **Common Validation Bank ($N_{\text{tune}} = 200$):**
   Prior to any controller tuning, the harness generates and saves a fixed, deterministic validation bank of $N_{\text{tune}} = 200$ patient-device pairs drawn from the central $60\%$ patient box (paired with full-range device parameters) using a locked RNG seed.
   * Every Optuna trial for **PID + Gravity Compensation**, **DOB-PID**, optional **Boundary-Layer SMC**, **Pure SAC**, and **Residual SAC** is scored on this **exact same $200$-patient bank** (Common Random Numbers).
   * Using identical patients removes Monte Carlo sampling variance between trials, ensuring that differences in objective score reflect controller performance alone.

3. **Online Domain Randomization Inside SAC Rollouts:**
   During each inner-loop RL training run ($300\text{k}$ environment steps), episode resets sample fresh patients online from the continuous central $60\%$ distribution rather than cycling over only the $200$ fixed patients. This prevents policy overfitting to a finite patient set while outer-loop hyperparameter trials are still ranked identically on the $200$-patient validation bank.

---

## 3. Clinical Specification Limits and Signed Margin

Every rollout over $t \in [0, T_{\text{end}}]$ is scored by a single dimensionless signed margin ($\text{margin} \ge 0$ indicates specification satisfaction):

$$
m_{\text{rom}} = \frac{\min\big(\min_t q(t) - q_{\min},\; q_{\max} - \max_t q(t)\big)}{q_{\max} - q_{\min}}
$$

$$
m_{\text{track}} = \frac{e_{\max} - \text{RMS}\big(q(t) - q_{\text{ref}}(t)\big)}{e_{\max}}
$$

$$
m_{\text{int}} = \frac{\tau_{\text{int,max}} - \max_t \vert\tau_{\text{int}}(t)\vert}{\tau_{\text{int,max}}}
$$

$$
\text{margin} = \min(m_{\text{rom}},\; m_{\text{track}},\; m_{\text{int}})
$$

where the interaction torque cap $\tau_{\text{int,max}} = \gamma_\tau \max_t \vert\tau_{\text{int,ideal}}(t)\vert$ is normalized to each patient's exact inverse-dynamics limb torque along the reference trajectory:

$$
\tau_{\text{int,ideal}}(t) = I_f \ddot{q}_{\text{ref}}(t) + b_p \dot{q}_{\text{ref}}(t) + k_p\big(q_{\text{ref}}(t) - q_0\big) + m_f g l_c \sin\big(q_{\text{ref}}(t)\big) + \tau_{\text{sp}}\big(\dot{q}_{\text{ref}}(t)\big)
$$

### 3.1 Pre-Registered Limits and Sensitivity Sweep

Primary envelope claims use the **Nominal** limits; **Strict** ($-50\%$ allowance) and **Lenient** ($+50\%$ allowance) sweeps verify that controller rankings remain invariant to threshold stringency.

| Clinical Requirement | Nominal (Pre-Registered) | Strict ($-50\%$ Allowance) | Lenient ($+50\%$ Allowance) | Engineering & Clinical Basis |
| :--- | :--- | :--- | :--- | :--- |
| **Range of Motion ($[q_{\min}, q_{\max}]$)** | $[25.0^\circ,\; 135.0^\circ]$ ($[0.4363,\; 2.3562]\ \text{rad}$) | $[27.5^\circ,\; 132.5^\circ]$ ($[0.4800,\; 2.3126]\ \text{rad}$) | $[22.5^\circ,\; 137.5^\circ]$ ($[0.3927,\; 2.3998]\ \text{rad}$) | Morrey et al. (1981) $30^\circ\text{--}130^\circ$ functional arc + $\pm 5^\circ$ nominal overshoot buffer |
| **Tracking Error ($e_{\max}$)** | $0.050\ \text{rad}$ RMS ($2.86^\circ$) | $0.025\ \text{rad}$ RMS ($1.43^\circ$) | $0.075\ \text{rad}$ RMS ($4.30^\circ$) | Upper bound on $\text{RMS}(q - q_{\text{ref}})$ across the trajectory |
| **Interaction Torque ($\tau_{\text{int,max}}$)** | $\gamma_\tau = 1.50 \times \max_t \vert\tau_{\text{int,ideal}}\vert$ | $\gamma_\tau = 1.25 \times \max_t \vert\tau_{\text{int,ideal}}\vert$ | $\gamma_\tau = 1.75 \times \max_t \vert\tau_{\text{int,ideal}}\vert$ | Patient-normalized safety headroom above static/dynamic limb support torque |

---

## 4. Managing the 100-Trial Controller Tuning Budget

All classical and RL controllers receive identical tuning effort managed through a unified Bayesian-optimization pipeline (`tuning/tune_classical.py` and `tuning/tune_rl.py`).

### 4.1 Equal Budget and Objective Rules

* **Optimizer & Trial Cap:** Every controller family is allocated an exact budget of **$100$ Optuna (Tree-structured Parzen Estimator, TPE) trials** with a locked sampler seed.
* **Unified Objective Function:** Each trial evaluates its candidate gain/hyperparameter vector across the $N_{\text{tune}} = 200$ common validation patients and reference task suite inside `eval/harness.py`, maximizing the **mean signed clinical margin**:

$$
J(\theta) = \frac{1}{N_{\text{tune}} \cdot N_{\text{tasks}}} \sum_{i=1}^{N_{\text{tune}}} \sum_{j=1}^{N_{\text{tasks}}} \text{margin}_{i,j}(\theta)
$$

* **Information Symmetry:** During tuning, every controller receives only the quantized observations $(q_{\text{meas}}, \dot{q}_{\text{meas}}, q_{\text{ref}}, \dot{q}_{\text{ref}}, \ddot{q}_{\text{ref}}, t)$ and the nominal parameter dictionary (`spec/plant_spec.md`, Section 4).

### 4.2 Ordered Tuning Workflow

1. **Stage 1 — Classical Controllers (Hassaan):**
   * Use MATLAB linearization, PID Tuner, and Bode margin analysis on the nominal plant to establish physically stable parameter search bounds.
   * Run $100$ Python Optuna trials in `tuning/tune_classical.py` for **PID + Gravity Compensation**, $100$ trials for **DOB-PID**, and (if included) $100$ trials for **Boundary-Layer SMC**.
   * Lock and export the best-performing classical gain dictionaries.

2. **Stage 2 — Pure Domain-Randomized SAC (Muzammil):**
   * Run $100$ Optuna trials in `tuning/tune_rl.py` over SAC hyperparameters (learning rate, network width, entropy target/coefficient, discount factor $\gamma$, reward weights), scoring each trial on the $200$-patient validation bank.
   * Train the winning hyperparameter configuration across **$10$ independent random seeds** ($300\text{k}$ steps each) for final evaluation.

3. **Stage 3 — Residual SAC (Muzammil):**
   * Load and freeze Hassaan's tuned **PID + Gravity Compensation** controller from Stage 1 as the fixed base controller.
   * Run $100$ Optuna trials in `tuning/tune_rl.py` to tune the residual policy hyperparameters and residual action scale on top of the frozen classical controller, scored on the same $200$-patient validation bank.
   * Train the winning Residual SAC configuration across **$10$ independent random seeds** ($300\text{k}$ steps each).

### 4.3 Mandatory Audit Logs (`tuning/logs/`)

Every tuning run writes an immutable structured log (`tuning/logs/<controller>_optuna.csv` and `.json`) containing:
* `trial_id` ($1$ through $100$) and Optuna trial state (`COMPLETE`, `PRUNED`, or `FAIL`)
* Candidate gains or hyperparameters $\theta$
* Mean objective score $J(\theta)$ and standard deviation across the $200$ patients
* Mean sub-margins ($\bar{m}_{\text{rom}}, \bar{m}_{\text{track}}, \bar{m}_{\text{int}}$) and empirical pass rate ($\text{margin} \ge 0$)
* Wall-clock runtime and RNG seeds for full reproducibility