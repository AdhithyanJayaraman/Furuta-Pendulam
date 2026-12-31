from gymnasium.wrappers import TimeLimit
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from furuta_env import FurutaEnv

check_env(FurutaEnv())
env = Monitor(TimeLimit(FurutaEnv(), max_episode_steps=1000))
model = PPO("MlpPolicy", env, verbose=1, device="cpu")
model.learn(total_timesteps=300_000)
model.save("furuta_ppo")