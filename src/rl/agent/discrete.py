"""Discrete action wrapper for AReSEnv: action space -> Discrete()."""

import itertools

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.utils import units

# dose levels in clinical units (index 0 = drug off)
PPF_LEVELS = (0.0, 4.0, 8.0, 12.0, 500.0)  # (off, 3 rates, bolus) propofol, mg/kg/h
RFTN_LEVELS = (0.0, 0.1, 0.2, 75.0)  # (off, 2 rates, bolus) remifentanil, mcg/kg/min
NORE_LEVELS = (0.0, 0.05, 0.10, 0.15, 0.2)  # (off, 4 rates) norepinephrine, mcg/kg/min


class DiscreteDoseWrapper(gym.ActionWrapper):
    """Agent picks one of 5 x 4 x 5 = 100 dose combinations.

    Action index -> (propofol level, remifentanil level, norepinephrine level)
    """

    def __init__(
        self,
        env: gym.Env,
        ppf_levels=PPF_LEVELS,
        rftn_levels=RFTN_LEVELS,
        nore_levels=NORE_LEVELS,
    ):
        super().__init__(env)
        self.ppf_levels = tuple(ppf_levels)
        self.rftn_levels = tuple(rftn_levels)
        self.nore_levels = tuple(nore_levels)
        self.shape = (
            len(self.ppf_levels),
            len(self.rftn_levels),
            len(self.nore_levels),
        )
        self.combos = list(
            itertools.product(
                range(len(self.ppf_levels)),
                range(len(self.rftn_levels)),
                range(len(self.nore_levels)),
            )
        )
        self.action_space = spaces.Discrete(int(np.prod(self.shape)))

    def action(self, act):
        i, j, k = self.combos[int(act)]
        env = self.env.unwrapped
        weight = env.patient_data[1]

        ppf = units.mgkgh_to_mgs(self.ppf_levels[i], weight) / env.ppf_rate_max
        rftn = units.gamma_to_mcgs(self.rftn_levels[j], weight) / env.rftn_rate_max
        nore = self.nore_levels[k] / env.nore_gamma_max  # weight cancels out

        return np.clip([ppf, rftn, nore], 0.0, 1.0).astype(np.float32)
