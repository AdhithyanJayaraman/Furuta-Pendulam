import numpy as np
from furuta_env import FurutaEnv


class SwingUpEnvV2(FurutaEnv):
    def step(self, action):
        obs, _, _, _, info = super().step(action)
        th, al = self.data.qpos
        th_dot, al_dot = self.data.qvel

        upright = ((1 + np.cos(al)) / 2) ** 2   # 1 at top, ~0.375 average when spinning
        reward = (upright
                  - 0.01 * th**2
                  - 0.001 * al_dot**2
                  - 0.001 * th_dot**2
                  - 0.01 * self.prev_action**2)
        reward = max(float(reward), 0.0)

        terminated = bool(abs(th) > np.pi)      # arm limit only
        return obs, reward, terminated, False, info

    def reset_model(self):
        qpos = np.array([0.0, np.pi]) + self.np_random.uniform(-0.05, 0.05, 2)
        self.set_state(qpos, np.zeros(2))       # start hanging down
        self.prev_action = 0.0
        return self._obs()