import gymnasium as gym
import numpy as np
from gymnasium import spaces


class AReSEnv(gym.Env):
    metadata = {"render_modes": ["human", "terminal"]}

    def __init__(
        self,
        t_s=10,  # seconds
        patient_data: list[int] | None = None,  # list of patient characteristics
        intubation_time=180,  # seconds
        surgery_start=180,  # seconds
        surgery_duration=45,  # expected time, minutes
        ppf_rate_max=20,  # mg/s, max bolus
        ppf_rate_treshold=15,  # mg/kg/h, max rate
        rftn_rate_max=10,  # mcg/s, max bolus
        rftn_rate_treshold=0.3,  # mg/kg/h, max rate
        nore_gamma_max=0.3,  # mcg/kg/min
        emergency_time_required=60,  # seconds
        render_mode: str | None = None,
        random_seed: int | None = None,  # for reproducible simulations
    ):
        super().__init__()

        # patient
        self.patient_data = patient_data

        # operation
        self.intubation_time = intubation_time
        self.surgery_start = surgery_start
        self.surgery_duration = surgery_duration

        # drug rates
        self.ppf_rate_max = ppf_rate_max
        self.ppf_rate_treshold = ppf_rate_treshold
        self.rftn_rate_max = rftn_rate_max
        self.rftn_rate_treshold = rftn_rate_treshold
        self.nore_gamma_max = nore_gamma_max

        # task termination
        self.emergency_time_required = emergency_time_required

        # options
        self.render_mode = render_mode
        self.random_seed = random_seed

        # action space: 3D vector
        # [propofol, remifentanil, norepinephrine]
        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(3,), dtype=np.float32)

        # observation space:
        # current drug rates (3)
        # + initial patient state (4)
        # + current patient state (4)
        # + time to expected intubation and surgery start (2)
        # + time to expected next incision (1)
        # + time to expected final suture (1)
        # + time to expected surgery end (1)
        # = 16D vector
        obs_low = np.array(
            [
                0.0,  # propofol
                0.0,  # remifentanil
                0.0,  # norepinephrine
                0.0,  # initial BIS
                0.0,  # init WAV
                0.0,  # init MAP
                0.0,  # init HR
                0.0,  # current BIS
                0.0,  # current WAV
                0.0,  # current MAP
                0.0,  # current HR
                -np.inf,  # expected time to intubation
                -np.inf,  # ... surgery start
                -np.inf,  # ... incision
                -np.inf,  # ... final suture
                -np.inf,  # ... surgery end
            ],
            dtype=np.float32,
        )
        obs_high = np.array(
            [
                1.0,  # propofol
                1.0,  # remifentanil
                1.0,  # norepinephrine
                100.0,  # initial BIS
                100.0,  # init WAV
                +np.inf,  # init MAP
                +np.inf,  # init HR
                100.0,  # current BIS
                100.0,  # current WAV
                +np.inf,  # current MAP
                +np.inf,  # current HR
                +np.inf,  # expected time to intubation
                +np.inf,  # ... surgery start
                +np.inf,  # ... incision
                +np.inf,  # ... final suture
                +np.inf,  # ... surgery end
            ],
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=obs_low, high=obs_high, dtype=np.float32
        )
