

https://github.com/user-attachments/assets/8d1919b9-cf1f-401d-bae3-c091982a6cd2



# Furuta Pendulum Balancing using Reinforcement Learning

## Overview

I trained a controller for a rotary inverted pendulum (Furuta pendulum) using reinforcement learning in MuJoCo. A motor turns a horizontal arm, and a pendulum hangs freely from its tip. The motor only moves the arm, so the pendulum is balanced indirectly by moving the arm underneath it.

I worked on two cases:
1. **Balancing:** The pendulum starts upright and has to stay there.
2. **Swing-up:** The pendulum starts hanging down, has to be swung up, and then balanced.

Where $\theta$ is the arm angle and $\alpha$ is the pendulum angle ($\alpha = 0$ is upright).

> **Demo Video (Swing-up & Balancing):** [Watch on Google Drive](https://drive.google.com/file/d/1hA9mHWKhT7bVPjEKYcWV4nk9ErhU4Qwo/view?usp=sharing)

---

## Tech Stack

- **Python** 3.14
- **MuJoCo** (physics simulation)
- **Gymnasium** (environment interface)
- **Stable-Baselines3** (PPO)
- **PyTorch** (CPU)
- **TensorBoard** (training graphs)

---

## Environment

I modeled the arm and pendulum in an XML file for MuJoCo (`furuta.xml`) and wrapped it as a Gymnasium environment.

- **Observation (7 values):** $\sin\theta$, $\cos\theta$, $\sin\alpha$, $\cos\alpha$, $\dot{\theta}$, $\dot{\alpha}$, previous action
- **Action:** Continuous scalar in $[-1, 1]$ representing motor torque on the arm
- **Reward:**
  - **Balancing:**
    $$r = 1 + \cos(\alpha) - 0.1\,\theta^2 - 0.01\,\dot{\alpha}^2 - 0.005\,\dot{\theta}^2 - 0.01\,a^2$$
  - **Swing-up (final version):**
    $$\text{upright} = \left(\frac{1 + \cos\alpha}{2}\right)^2$$
    $$r = \max\Big(0,\; \text{upright} - 0.01\,\theta^2 - 0.001\,\dot{\alpha}^2 - 0.001\,\dot{\theta}^2 - 0.01\,a^2\Big)$$

I squared the `upright` term because with the initial reward the pendulum learned to spin round and round, which paid about half as much as balancing and was much easier to find.

---

## Algorithm & Hyperparameters

I used **PPO** from Stable-Baselines3 with an `MlpPolicy` (two hidden layers) because it handles continuous actions, is stable, and works well with default settings. Everything not listed below uses the SB3 default.

| Hyperparameter | Balancing | Swing-up Run 1 | Swing-up Run 2 (Final) |
| :--- | :--- | :--- | :--- |
| Timesteps | 300,000 | 4,000,000 | 3,000,000 |
| Gamma ($\gamma$) | 0.995 | 0.995 | 0.995 |
| Learning rate | `3e-4` | `3e-4` | `1e-4` decaying to `0` |
| Parallel envs | 1 | 1 | 8 (`SubprocVecEnv`) |
| Steps per update | 2048 | 2048 | 8192 (`1024 × 8`) |
| Batch size | 64 | 64 | 256 |
| Clip range | 0.2 | 0.2 | 0.1 |
| Network | `64 × 64` | `64 × 64` | `128 × 128` |

---

## Results

- **Balancing:** The pendulum stayed upright for all 1000 steps in every test episode, with a reward of ~2000.
- **Swing-up, Run 1:** Learned to swing up early, but the evaluation reward oscillated heavily during training and the pendulum mostly spun round and round. Testing three checkpoints for 50 episodes each showed two were good and one was bad despite being only 200k steps apart—the good ones were lucky, not stable.

  ![Swing-up Run 1 Eval Reward](assets/run1_eval_reward.png)

- **Swing-up, Run 2 (Final):** Changed the reward and trained with smaller, steadier updates (8 parallel envs, decaying learning rate, tighter clip range). Evaluation reward rose to ~910 by 900k steps and stayed steady, ending at ~922. It swings up and balances consistently.

  ![Swing-up Run 2 Eval Reward](assets/run2_eval_reward.png)

---

## Problems I Ran Into

1. **Pendulum spun instead of balancing:** The initial reward paid too much for spinning, so I changed the upright term to $\left(\frac{1 + \cos\alpha}{2}\right)^2$.
2. **Unstable training / oscillating reward:** Updates were too noisy with 1 env and a fixed learning rate, so I switched to 8 parallel environments, a lower decaying learning rate, and a tighter clip range (`0.1`).
3. **Policy generalization:** The balancing-only policy failed at swing-up because it had never seen the hanging position, so I trained a separate swing-up policy.

---

## Repository Structure

```text
.
├── only_balancing/
│   ├── furuta.xml          # MuJoCo model
│   ├── furuta_env.py       # Gymnasium environment (balancing)
│   ├── train.py            # PPO training script
│   ├── test.py             # Evaluation / visualization script
│   └── furuta_ppo.zip      # Trained balancing policy
├── swingup_balancing/
│   ├── furuta.xml          # MuJoCo model
│   ├── furuta_env.py       # Base Gymnasium environment
│   ├── swingup_env_v2.py   # Swing-up environment (final reward)
│   ├── train_swingup_v2.py # PPO training script (final)
│   ├── swingup_test_v2.py  # Evaluation / visualization script
│   └── swingup_v2_ppo.zip  # Trained swing-up policy
├── requirements.txt
└── README.md
```

---

## How to Run

Install dependencies:
```bash
pip install -r requirements.txt
```

Test the **balancing** policy:
```bash
cd only_balancing
python test.py
```

Test the **swing-up & balancing** policy:
```bash
cd swingup_balancing
python swingup_test_v2.py
```

---

## Roadmap

- [x] **Phase 1 — Simulation:** Train and verify balancing and swing-up policies in MuJoCo.
- [ ] **Phase 2 — Sim-to-Real:** Build the physical Furuta pendulum hardware and transfer/deploy the trained RL policy to real life.
