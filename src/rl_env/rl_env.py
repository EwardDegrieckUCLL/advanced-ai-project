import gymnasium as gym
import numpy as np
import python_anesthesia_simulator as pas
from gymnasium import spaces


class PasEvn(gym.Env):
    def __init__(self):
        super().__init__()
        self


class PasEnv2(gym.Env):
    STEP_TIME, STEPS_PER_ACTION, MAX_ACTIONS = (
        1,  # 1 step in seconds
        15,  # only change every 15 steps
        240,
    )
    MAX_RATE = 0.5  # in sim units, tune later

    def __init__(self, lam=0.01):
        self.lam = lam
        self.action_space = spaces.Box(0.0, 1.0, (1,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (3,), np.float32)

    def _obs(self):
        return np.array(
            [(self.bis - 50) / 50, self.dbis, self.u / self.U_MAX], np.float32
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        r = self.np_random
        p = pas.Patient(
            [
                r.integers(18, 70),
                r.integers(155, 195),
                r.integers(55, 90),
                r.integers(0, 2),
            ],
            ts=self.SIM_DT_S,
        )
        self.u, self.remi, self.nore = p.initialized_at_maintenance(
            50, 0, 80
        )  # args: check your 31 cell
        self.sim = pas.Simulator(p, save_signals=False, noise=True)
        self.bis, self.dbis, self.t = 50.0, 0.0, 0
        return self._obs(), {}

    def step(self, action):
        u_new = float(action[0]) * self.U_MAX
        err = 0.0
        prev = self.bis
        for _ in range(self.STEPS_PER_ACTION):
            self.bis, *_ = self.sim.one_step(u_new, self.remi, self.nore)
            err += abs(self.bis - 50)
        reward = (
            -err / self.STEPS_PER_ACTION - self.lam * abs(u_new - self.u) / self.U_MAX
        )
        self.dbis = (self.bis - prev) / 10
        self.u, self.t = u_new, self.t + 1
        return self._obs(), reward, False, self.t >= self.EP_LEN, {}
