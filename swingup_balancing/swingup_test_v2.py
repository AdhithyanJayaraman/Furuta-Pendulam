import sys
import numpy as np
from gymnasium.wrappers import TimeLimit
from stable_baselines3 import PPO
from swingup_env_v2 import SwingUpEnvV2

# Pass a model path as an argument, or edit the default below
MODEL = sys.argv[1] if len(sys.argv) > 1 else "swingup_v2_ppo"
N_EPISODES = 5

model = PPO.load(MODEL, device="cpu")
env = TimeLimit(SwingUpEnvV2(render_mode="human"), max_episode_steps=1000)

for episode in range(N_EPISODES):
    obs, _ = env.reset(seed=episode)
    total, steps, upright, done = 0.0, 0, 0, False
    last_al, turns = env.unwrapped.data.qpos[1], 0.0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        total += reward
        steps += 1
        upright += obs[3] > np.cos(0.2)          # obs[3] = cos(pendulum angle)
        al = env.unwrapped.data.qpos[1]
        turns += abs(al - last_al)               # total pendulum rotation
        last_al = al
        done = terminated or truncated
    print(f"episode {episode}: steps={steps}, reward={total:.0f}, "
          f"upright={upright}/1000, rotations={turns / (2 * np.pi):.1f}")

env.close()