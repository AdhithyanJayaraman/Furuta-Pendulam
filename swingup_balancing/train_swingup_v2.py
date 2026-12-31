from gymnasium.wrappers import TimeLimit
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor

from swingup_env_v2 import SwingUpEnvV2

N_ENVS = 8
TOTAL_STEPS = 3_000_000


class UprightLogger(BaseCallback):
    """Mean cos(pendulum angle) over all parallel envs: -1 = hanging, +1 = upright."""
    def _on_step(self):
        self.logger.record_mean("custom/cos_alpha", float(self.locals["new_obs"][:, 3].mean()))
        return True


def make_env():
    return TimeLimit(SwingUpEnvV2(), max_episode_steps=1000)


if __name__ == "__main__":
    # training env: 8 robots in parallel, reward normalised
    venv = make_vec_env(make_env, n_envs=N_ENVS, seed=0, vec_env_cls=SubprocVecEnv)
    venv = VecNormalize(venv, norm_obs=False, norm_reward=True)

    # evaluation env: one robot, nothing normalised
    eval_env = DummyVecEnv([lambda: Monitor(make_env())])
    eval_env = VecNormalize(eval_env, training=False, norm_obs=False, norm_reward=False)

    model = PPO(
        "MlpPolicy", venv,
        gamma=0.995,
        learning_rate=lambda progress: 1e-4 * progress,   # decays to 0
        n_steps=1024,            # x 8 envs = 8192 steps per update
        batch_size=256,
        clip_range=0.1,
        target_kl=0.02,
        policy_kwargs=dict(net_arch=[128, 128]),
        seed=0,
        device="cpu",
        verbose=0,
        tensorboard_log="logs",
    )

    # callbacks count calls, and each call is 8 steps, so divide the frequencies by N_ENVS
    callbacks = [
        UprightLogger(),
        CheckpointCallback(save_freq=100_000 // N_ENVS, save_path="checkpoints_v2",
                           name_prefix="swingup_v2", save_vecnormalize=True),
        EvalCallback(eval_env, eval_freq=50_000 // N_ENVS, n_eval_episodes=10,
                     best_model_save_path="best_model_v2", log_path="eval_logs_v2"),
    ]

    model.learn(total_timesteps=TOTAL_STEPS, callback=callbacks, tb_log_name="swingup_v2")
    model.save("swingup_v2_ppo")
    venv.save("vecnorm_v2.pkl")
    print("Training finished.")