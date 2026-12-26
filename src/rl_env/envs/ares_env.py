import gymnasium as gym
import numpy as np
from gymnasium import spaces
from collections import defaultdict

from src.utils import samples, units


class AReSEnv(gym.Env):
    metadata = {"render_modes": ["human", "terminal"]}

    def __init__(
        self,
        t_s=10,  # seconds
        patient_data: list[int] | None = None,  # list; height, weight, age, sex, BMI
        intubation_start=180,  # seconds
        surgery_start=180,  # seconds
        surgery_duration=45 * 60,  # seconds
        ppf_rate_max=20,  # mg/s, max rate incl. bolus
        ppf_mgkgh_treshold=15,  # mg/kg/h, max standard rate
        rftn_rate_max=10,  # mcg/s, max rate incl. bolus
        rftn_gamma_treshold=0.3,  # mcg/kg/min, max standard rate
        nore_gamma_max=0.3,  # mcg/kg/min
        emergency_time_required=60,  # seconds
        render_mode: str | None = None,
        random_seed: int | None = None,  # for reproducible simulations
    ):
        super().__init__()
        self.t_s = t_s

        # log events
        self.time = 0
        self.events = defaultdict(list)  # dict; value = time, key = list of events

        # patient
        self.patient_data = patient_data

        # operation
        self.intubation_start = intubation_start
        self.surgery_start = surgery_start
        self.surgery_duration = surgery_duration

        # drug rates
        self.ppf_rate_max = ppf_rate_max
        self.ppf_mgkgh_treshold = ppf_mgkgh_treshold
        self.rftn_rate_max = rftn_rate_max
        self.rftn_gamma_treshold = rftn_gamma_treshold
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

    def _action_to_rates(self, action):
        a_ppf, a_rftn, a_nore = np.asarray(action, dtype=np.float32)
        if self.patient_data is None:
            raise ValueError("There is no patient initialized!")
        pat_weight = self.patient_data[1]

        ppf_rate = a_ppf * self.ppf_rate_max
        # save propofol bolus in events
        ppf_mgkgh = units.mgs_to_mgkgh(ppf_rate, pat_weight)
        if ppf_mgkgh > self.ppf_mgkgh_treshold:
            ppf_mgs_treshold = units.mgkgh_to_mgs(self.ppf_mgkgh_treshold, pat_weight)
            ppf_bolus_mgs = ppf_rate - ppf_mgs_treshold
            ppf_bolus_mg = ppf_bolus_mgs * self.t_s
            self.events[self.time].append(
                f"Bolus propofol above {self.ppf_mgkgh_treshold} mg/kg/h: {ppf_bolus_mg} mg"
            )

        rftn_rate = a_rftn * self.rftn_rate_max
        # save remifentanil bolus in events
        rftn_gamma = units.mcgs_to_gamma(rftn_rate, pat_weight)
        if rftn_gamma > self.rftn_gamma_treshold:
            rftn_mcgs_treshold = units.gamma_to_mcgs(
                self.rftn_gamma_treshold, pat_weight
            )
            rftn_bolus_mcgs = rftn_rate - rftn_mcgs_treshold
            rftn_bolus_mcg = rftn_bolus_mcgs * self.t_s
            self.events[self.time].append(
                f"Bolus remifentanil above {self.rftn_gamma_treshold} mcg/kg/min: {rftn_bolus_mcg} mg"
            )

        nore_rate_max = units.gamma_to_mcgs(self.nore_gamma_max, pat_weight)
        nore_rate = a_nore * nore_rate_max

        return ppf_rate, rftn_rate, nore_rate

    def _build_stimuli(self):
        if self.random_seed:
            rng = np.random.default_rng(self.random_seed)
        else:
            rng = np.random.default_rng()

        # intubation
        start = samples.sample_time(self.intubation_start, std=15, rng=rng)
        intubation, intubation_event = samples.sample_intubation(start, rng)
        self.events = samples.merge_events(self.events, intubation_event)

        # surgery
        start = samples.sample_time(self.surgery_start, std=30, rng=rng)
        duration = samples.sample_time(self.surgery_duration, std=180, rng=rng)
        surgery, surgery_events = samples.sample_surgical_stimuli(start, duration, rng)
        self.events = samples.merge_events(self.events, surgery_events)

        # all stimuli
        stimuli = intubation | surgery
        return stimuli
