import gymnasium as gym
import numpy as np
import src.utils.samples as samples
import python_anesthesia_simulator as pas

MAX_PPF = 15  # mg/kg/h
MAX_RFTN = 0.3  # gamma (mcg/kg/min)
MAX_NORE = 0.2  # gamma
MAX_STEPS = 500  # should never be reached


class AneSimEnv(gym.Env):
    def __init__(
        self,
        step_time: int = 10,
        surgeon_patience: int = 60,
        patient_characteristics: dict[int] | None = None,
        expected_surgery_time: int = 2700,
        surgery_events: bool = False,
        render_mode: bool = False,
        random_seed: int | None = None,
    ):
        # step time, surgeon patience and surgery time in seconds
        # random seed for reproducible simulation
        super().__init__()

        self.max_steps = MAX_STEPS

        self.step_time = step_time
        self.surgeon_patience = surgeon_patience
        self.surgeon_patience_steps = surgeon_patience / step_time

        self.patien_characteristics = patient_characteristics
        self.expected_surgery_time = expected_surgery_time

        self.surgery_events = surgery_events

        self.render_mode = render_mode

        self._rng = np.random.default_rng(random_seed)

        # pumps start at off
        self._agent_rates = np.zeros(3, dtype=np.float64)

        # initiate start state
        self._step_count = 0
        self.state = pas.Simulator()

        # observe current input and patient parameters
        self.observation_space = gym.spaces.Dict(
            {
                "agent": gym.spaces.Box(shape=(3,), dtype=np.float64),
                "patient": gym.spaces.Box(shape=(3,), dtype=np.float64),
            }
        )

        self.action_space = gym.spaces.Box(shape=(3,), dtype=np.float64)

    def _get_obs(self):
        patient_parameters = samples.get_parameters(self.simulator)
        return {"agent": self._agent_rates.copy(), "patient": patient_parameters}

    def _get_info(self):
        return {"step_count": self._step_count}

    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)

        # random generator
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        # create patient
        if self.patient_characteristics == None:
            self.patient = samples.create_random()
        else:
            self.patient = samples.create(**self.patient_characteristics)

        # get surgery time via expected time
        max_surgery_time = self.expected_surgery_time + (
            30 * 60
        )  # max 30 min longer than expected
        surgery_time = self._rng.normal(
            loc=self.expected_surgery_time, scale=10 * 60
        )  # std of 10 minutes
        self.surgery_time = int(np.clip(surgery_time, 0, max_surgery_time))

        # create random events during surgery
        ##

        return self._get_obs(), self._get_info()

    def step(self, action):
        return None
