#This file makes the mujoco model into an mujoco env
#This file helps us get the observation and performs the action if we mention what the action is

import numpy as np, mujoco, gymnasium as gym
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.spaces import Box
from pathlib import Path

class FurutaEnv(MujocoEnv):
    metadata = {"render_modes": ["human", "rgb_array", "depth_array"], "render_fps": 100}

    def __init__(self, render_mode=None):
        super().__init__(str(Path(__file__).parent / "furuta.xml"), frame_skip=5,
                         observation_space=Box(-np.inf, np.inf, (7,), np.float64),
                         render_mode=render_mode)
        self.prev_action = 0.0

    def _obs(self):
        th, al = self.data.qpos
        return np.array([np.sin(th), np.cos(th), np.sin(al), np.cos(al),
                         *self.data.qvel, self.prev_action])

    def step(self, action):
        a = float(np.clip(action[0], -1, 1))
        self.do_simulation([a], self.frame_skip)
        th, al = self.data.qpos
        th_dot, al_dot = self.data.qvel
        al = np.arctan2(np.sin(al), np.cos(al))
        reward = (1 + np.cos(al) - 0.1*th**2 - 0.01*al_dot**2
                  - 0.005*th_dot**2 - 0.01*a**2)
        terminated = bool(abs(al) > 0.2 or abs(th) > np.pi/2)
        self.prev_action = a
        if self.render_mode == "human":
            self.render()
        return self._obs(), float(reward), terminated, False, {}

    def reset_model(self):
        noise = self.np_random.uniform(-0.05, 0.05, 2)
        self.set_state(noise, np.zeros(2))
        self.prev_action = 0.0
        return self._obs()

