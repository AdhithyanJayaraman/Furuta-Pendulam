import numpy as np
from gymnasium.wrappers import TimeLimit
from stable_baselines3 import PPO
from furuta_env import FurutaEnv

model = PPO.load("furuta_ppo", device="cpu")
env = TimeLimit(FurutaEnv(render_mode="human"), max_episode_steps=1000)

for episode in range(5):
    obs, _ = env.reset(seed=episode)
    total, steps, done = 0.0, 0, False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        total += reward
        steps += 1
        done = terminated or truncated
    print(f"episode {episode}: steps={steps}, reward={total:.0f}")

env.close()