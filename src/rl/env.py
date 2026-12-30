from collections import defaultdict

import gymnasium as gym
import numpy as np
from AReS import DoHMeasure, Interaction, Simulator, SimulatorMode, VolumeStatus
from gymnasium import spaces

from src.rl import rl_reward as reward_module
from src.rl.render_tool import LiveHumanRenderer
from src.utils import samples, units

# BIS, WAV, MAP, HR
OUTPUT_MEAN = np.array([50.0, 50.0, 75.0, 70.0], dtype=np.float32)
OUTPUT_STD = np.array([20.0, 20.0, 15.0, 15.0], dtype=np.float32)
NOISE_STD = {"bis": 2.0, "wav": 2.0, "map": 3.0, "hr": 1.0}

# phases
PHASES = ("induction", "surgery", "emergence")


class AReSEnv(gym.Env):
    metadata = {"render_modes": ["human", "terminal"]}  # noqa: RUF012

    def __init__(
        self,
        t_s=10,  # seconds
        patient_data: list[float] | None = None,  # list; height, weight, age, sex, BMI
        variability_seed=42,  # PD, PK randomness
        intubation_start=180,  # seconds after sim start
        surgery_start=360,  # seconds after sim start
        surgery_duration=35 * 60,  # seconds
        ppf_rate_max=20,  # mg/s, max rate incl. bolus
        ppf_mgkgh_threshold=15,  # mg/kg/h, max standard rate
        rftn_rate_max=10,  # mcg/s, max rate incl. bolus
        rftn_gamma_threshold=0.3,  # mcg/kg/min, max standard rate
        nore_gamma_threshold=0.2,  # mcg/kg/min
        nore_gamma_max=0.3,  # mcg/kg/min
        surgeon_warning_time=8 * 60,  # seconds
        surgeon_warning_error=120,  # seconds
        warning_memory_span=20 * 60,  # seconds
        emergence_awake_steps=6,  # steps
        blood_loss_enabled: bool = True,
        render_mode: str | None = None,
        render_speed: float = 60.0,  # multiplier
        render_observed: bool = True,
        output_noise: bool = True,
        random_seed: int | None = None,  # for reproducible simulations
    ):
        super().__init__()
        self.t_s = int(t_s)

        # log events
        self.time = 0
        self.events = defaultdict(list)  # dict; value = time, key = list of events

        # patient
        self._fixed_patient_data = patient_data
        self.patient_data = patient_data
        self.variability_seed = variability_seed

        # operation
        self.intubation_start = intubation_start
        self.surgery_start = surgery_start  # expected
        self.real_surgery_start = None
        self.surgery_duration = surgery_duration
        self.real_surgery_end = None
        self._blood_loss_enabled = blood_loss_enabled
        self._volume_status = None

        # simulator
        self.sim = None
        self.simulation_time = None

        # drug rates
        self.ppf_rate_max = ppf_rate_max
        self.ppf_mgkgh_threshold = ppf_mgkgh_threshold
        self.rftn_rate_max = rftn_rate_max
        self.rftn_gamma_threshold = rftn_gamma_threshold
        self.nore_gamma_max = nore_gamma_max
        self.nore_gamma_threshold = nore_gamma_threshold

        # total (cumulative) doses
        self.cumulative_doses = np.zeros(3)

        # initialize agent and environment variables
        self._agent_action = np.zeros(3, dtype=np.float32)
        self._patient_initial = np.zeros(4, dtype=np.float32)
        self._patient_current = np.zeros(4, dtype=np.float32)
        self._patient_characteristics = np.zeros(5, dtype=np.float32)
        self._warning_values = np.array([0, 0, 0, -1], dtype=np.float32)

        # surgeon warning (at least what he promised to do)
        self.surgeon_warning_time = surgeon_warning_time
        self.surgeon_warning_error = surgeon_warning_error
        self.real_surgeon_warning = None

        # warning memory time; max lead ahead as keep in memory
        self.warning_memory_span = warning_memory_span

        # termination
        self.emergence_awake_steps = emergence_awake_steps
        self._awake_streak = 0

        # options
        self.render_mode = render_mode
        self.render_speed = render_speed
        self.render_observed = render_observed
        self._human_renderer = None  # created by the first render() call

        self._state_history: list[dict] = []
        self._rate_history: list[dict] = []
        self._printed_events: set[tuple[int, str]] = set()
        self._last_telemetry_line: str | None = None

        self.output_noise = output_noise
        self.random_seed = random_seed
        if random_seed is not None:
            self.rng = self._generate_rng(self.random_seed)
        else:
            self.rng = self._generate_rng()

        # action space: 3D vector
        # [propofol, remifentanil, norepinephrine]
        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(3,), dtype=np.float32)

        # observation space:
        # current drug rates (3)
        # + initial patient state (4)
        # + current patient state (4)
        # + patient characteristics (5)
        # + time to expected intubation, surgery start and surgery end (3)
        # + time to announced end of surgery (1), unknown beforehand
        # + current phase (1)
        # + bleeding phase (1)
        # = 22 dimensional vector
        pat_state_low = np.full(4, -1e4, dtype=np.float32)  # -inf
        pat_state_high = np.full(4, 1e4, dtype=np.float32)  # +inf
        pat_state = spaces.Box(
            low=pat_state_low, high=pat_state_high, shape=(4,), dtype=np.float32
        )

        pat_char_low = np.array(
            [
                130.0,  # height
                30.0,  # weight
                18.0,  # age
                0.0,  # sex
                15.0,  # BMI
            ],
            dtype=np.float32,
        )
        pat_char_high = np.array(
            [
                210.0,  # height
                180.0,  # weight
                100.0,  # age
                1.0,  # sex
                45.0,  # BMI
            ],
            dtype=np.float32,
        )

        self.observation_space = spaces.Dict(
            {
                "agent": spaces.Box(low=0.0, high=1.0, shape=(3,), dtype=np.float32),
                "patient_initial": pat_state,
                "patient_current": pat_state,
                "patient_characteristics": spaces.Box(
                    low=pat_char_low,
                    high=pat_char_high,
                    dtype=np.float32,
                ),
                "warning_values": spaces.Box(
                    low=-1.0, high=1.0, shape=(4,), dtype=np.float32
                ),  # scale 0 to 1, 0.5: moment of event, -1: unknown yet
                "current_phase": spaces.Discrete(
                    3
                ),  # 0: induction, 1: surgery, 2: emergence
                "bleeding": spaces.Discrete(2),  # 0: normovolemia, 1: hypovolemia
            }
        )

    def _check_ready_to_start(self):
        if self.time != 0:
            raise ValueError("Simulation already started!")

    def _build_stimuli(self):
        self._check_ready_to_start()

        # intubation
        intubation_start = self.intubation_start
        intubation, intubation_event = samples.sample_intubation(
            intubation_start, self.rng
        )
        self.events = samples.merge_events(self.events, intubation_event)
        intubation_end = intubation_start + intubation[intubation_start][1]

        # surgery
        start = samples.sample_time(self.surgery_start, std=30, rng=self.rng)
        start = max(intubation_end + self.t_s, start)
        self.real_surgery_start = start
        duration = samples.sample_time(self.surgery_duration, std=180, rng=self.rng)
        self.real_surgery_end = start + duration
        surgery, surgery_events = samples.sample_surgical_stimuli(
            start, duration, rng=self.rng
        )
        self.events = samples.merge_events(self.events, surgery_events)

        # all stimuli
        stimuli = intubation | surgery
        return stimuli

    def _build_blood_losses(self, enabled: bool = True):
        if self.real_surgery_start is None or self.real_surgery_end is None:
            raise ValueError("No surgery generated yet!")

        self._check_ready_to_start()

        real_start = self.real_surgery_start
        real_duration = self.real_surgery_end - self.real_surgery_start

        volume_status, volume_events = samples.sample_blood_losses(
            real_start, real_duration, self.rng, t_s=self.t_s
        )
        if not enabled:
            return None
        self.events = samples.merge_events(self.events, volume_events)

        return volume_status

    def _generate_rng(self, seed=None):
        if seed is not None:
            return np.random.default_rng(seed)
        return np.random.default_rng()

    def _read_patient_state(self):
        if self.sim is None:
            raise ValueError("Simulation not initiated yet!")

        current = self.sim.get_patient_state()

        return current["BIS"], current["WAV"], current["MAP"], current["HR"]

    def _get_current_state_values(self):
        if self.sim is None:
            raise ValueError("Simulation not initiated yet!")

        # get real values
        state = self._read_patient_state()
        if self.output_noise:
            state = self._add_noise(state)

        raw = np.asarray(
            state,
            dtype=np.float32,
        )

        # standard scale, for mean and std values, please see global variables
        return (raw - OUTPUT_MEAN) / OUTPUT_STD

    def _patient_weight(self):
        if self.patient_data is None:
            raise ValueError("There is no patient initialized!")
        return float(self.patient_data[1])

    def _add_noise(self, state):
        """Add Gaussian measurement noise to [BIS, WAV, MAP, HR]."""
        bis, wav, map_value, hr = state
        values = {"bis": bis, "wav": wav, "map": map_value, "hr": hr}

        for name, value in values.items():
            # please see global variable
            std = NOISE_STD[name]
            values[name] = samples.add_noise(value, name, std, self.rng)

        return values["bis"], values["wav"], values["map"], values["hr"]

    def _state_value_to_real_value(self, value):
        return (value * OUTPUT_STD) + OUTPUT_MEAN

    def reset(self, *, seed: int | None = None, options=None):
        # constructor seed (debug mode): every episode starts from the same seed
        seed = seed if seed is not None else self.random_seed

        super().reset(seed=seed)

        # initialize rng
        if seed is not None:
            self.rng = self._generate_rng(seed)

        # reset time
        self.time = 0

        # reset total drugs
        self.cumulative_doses = np.zeros(3)

        # clear events
        self.events = defaultdict(list)
        self._awake_streak = 0

        # reset agent actions
        self._agent_action = np.zeros(3, dtype=np.float32)

        # rendering
        self._state_history.clear()
        self._rate_history.clear()
        if self._human_renderer is not None:
            self._human_renderer.reset()
        self._printed_events.clear()
        self._last_telemetry_line = None

        # build events
        stimuli = self._build_stimuli()
        volume_status = self._build_blood_losses(enabled=self._blood_loss_enabled)
        self._volume_status = volume_status

        self.real_surgeon_warning = self._generate_real_warning_time()
        self.events[self.real_surgeon_warning].append("Surgeon announces end")

        self.simulation_time = int(
            self.real_surgery_end + 20 * 60  # type: ignore
        )  # allow up to 20 minutes of time for emergence
        self.simulation_time -= (
            self.simulation_time % self.t_s
        )  # whole number of control steps

        # build patient
        if self._fixed_patient_data is None:
            self.patient_data = samples.sample_demographics(self.rng)
        self._patient_characteristics = np.asarray(self.patient_data, dtype=np.float32)
        if self.variability_seed:
            variability_seed = self.variability_seed
        else:
            variability_seed = int(self.rng.integers(2**31))

        # build simulator
        self.sim = Simulator.create(SimulatorMode.INFUSION)
        self.sim.init_simulation_from_data(
            data=self.patient_data,
            interaction=Interaction.SURFACE,
            doh_measure=DoHMeasure.BOTH,
            t_s=self.t_s,
            t_sim=self.simulation_time,
            stimuli=stimuli,
            seed_disturbance=int(self.rng.integers(2**31)),
            volume_status=volume_status,
            seed_variability=variability_seed,
        )

        # reset observation space
        self._patient_initial = self._get_current_state_values()
        self._patient_current = self._patient_initial.copy()
        self._warning_values = self._get_warning_values()

        # get observation and info
        observation = self._get_obs()
        info = self._get_info()

        return observation, info

    def _generate_real_warning_time(self):
        self._check_ready_to_start()

        if self.real_surgery_end is None:
            raise ValueError("Surgery not generated yet!")

        surgeon_warning_ahead = max(
            0,
            samples.sample_time(
                self.surgeon_warning_time,
                std=self.surgeon_warning_error,
                rng=self.rng,
            ),
        )

        return self.real_surgery_end - surgeon_warning_ahead

    def _get_warning_value(self, time_event):
        span = self.warning_memory_span
        if span <= 0:
            raise ValueError("Memory span must be positive!")

        # 1 well before the event, 0.5 at the event, 0 well after
        delta = (time_event - self.time) / span
        return np.float32(0.5 + 0.5 * np.tanh(delta))

    def _get_warning_values(self):
        if self.real_surgeon_warning is None:
            raise ValueError("No surgeon warning generated yet!")

        # end of surgery warning not given
        if self.time < self.real_surgeon_warning:
            end_warning = -1
        # agent is warned!
        else:
            # surgeon is requested to warn agent by preset of time
            end_warning = self._get_warning_value(
                self.real_surgeon_warning + self.surgeon_warning_time
            )

        return np.asarray(
            [
                self._get_warning_value(self.intubation_start),
                self._get_warning_value(self.surgery_start),
                self._get_warning_value(self.surgery_start + self.surgery_duration),
                end_warning,
            ],
            dtype=np.float32,
        )

    def _get_obs(self):
        return {
            "agent": self._agent_action.copy(),
            "patient_initial": self._patient_initial.copy(),
            "patient_current": self._patient_current.copy(),
            "patient_characteristics": self._patient_characteristics.copy(),
            "warning_values": self._warning_values.copy(),
            "current_phase": self._phase_index(),
            "bleeding": self._bleeding_index(),
        }

    def _get_info(self):
        """Compute auxiliary information for debugging."""
        info = {}

        # current time
        time = self.time
        steps = units.time_to_steps(time, self.t_s)
        info["simulation_running"] = time
        info["agent_steps"] = steps

        # phase
        info["phase"] = self._get_phase()

        # drug doses
        pat_weight = self._patient_weight()
        rates = self._action_to_rates(self._agent_action)
        ppf, rftn, nore = rates
        info["drug_rates"] = {
            "ppf_mgkgh": units.mgs_to_mgkgh(ppf, pat_weight),
            "ppf_mgs": ppf,
            "rftn_gamma": units.mcgs_to_gamma(rftn, pat_weight),
            "rftn_mcgs": rftn,
            "nore_gamma": units.mcgs_to_gamma(nore, pat_weight),
            "nore_mcgs": nore,
        }
        if steps > 0:
            ppf_total, rftn_total, nore_total = self.cumulative_doses
            info["cumulative_doses"] = {
                "ppf_total": ppf_total,
                "ppf_per_step": ppf_total / steps,
                "ppf_per_step_per_kg": ppf_total / steps / pat_weight,
                "rftn_total": rftn_total,
                "rftn_per_step": rftn_total / steps,
                "rftn_per_step_per_kg": rftn_total / steps / pat_weight,
                "nore_total": nore_total,
                "nore_per_step": nore_total / steps,
                "nore_per_step_per_kg": nore_total / steps / pat_weight,
            }

        # patient state
        info["patient_state"] = self._read_patient_state()

        # warning times
        intubation_val, start_surgery, expected_end, end_surgery = self._warning_values
        info["warning_times"] = {
            "intubation": self._warning_value_to_time(intubation_val),
            "start_surgery": self._warning_value_to_time(start_surgery),
            "expected_end": self._warning_value_to_time(expected_end),
            "end_surgery": self._warning_value_to_time(end_surgery),
        }

        return info

    def _warning_value_to_time(self, value):
        if value == -1:
            return None
        clipped = float(np.clip(value, 1e-6, 1.0 - 1e-6))
        delta = np.arctanh(2.0 * clipped - 1.0)
        return self.time + delta * self.warning_memory_span

    def _action_to_rates(self, action):
        a_ppf, a_rftn, a_nore = np.asarray(action, dtype=np.float32)

        pat_weight = self._patient_weight()

        ppf_rate = a_ppf * self.ppf_rate_max
        rftn_rate = a_rftn * self.rftn_rate_max

        nore_rate_max = units.gamma_to_mcgs(self.nore_gamma_max, pat_weight)
        nore_rate = a_nore * nore_rate_max

        return ppf_rate, rftn_rate, nore_rate

    def _phase_index(self):
        if self.real_surgery_end is None:
            raise ValueError("No surgery generated yet!")

        # surgery phase indicates reward for depth of anesthesia, which should indeed start after intubation already
        if self.time < self.intubation_start:
            return 0
        elif self.time < self.real_surgery_end:
            return 1
        return 2

    def _get_phase(self):
        return PHASES[self._phase_index()]

    def _bleeding_index(self):
        """1 if bleeding, 0 if normovolemia."""
        if self._volume_status is None:
            return 0

        prev_times = [t for t in self._volume_status if t <= self.time]
        if not prev_times:
            return 0

        return int(
            self._volume_status[max(prev_times)] is not VolumeStatus.NORMOVOLEMIA
        )

    def step(self, action):
        # get previous rates
        prev_rates = self._action_to_rates(self._agent_action)

        # get new rates
        action = np.clip(np.asarray(action, dtype=np.float32), 0.0, 1.0)
        new_rates = self._action_to_rates(action)
        ppf, rftn, nore = new_rates

        # count cumulative doses
        self.cumulative_doses += np.array(new_rates) * self.t_s

        # output
        raw_output_prev = self._read_patient_state()

        # perform action
        self.sim.one_step_simulation(u_prop=ppf, u_remi=rftn, u_nore=nore, u_rocu=0)  # type: ignore

        # update time
        self.time += self.t_s

        # update observation space
        self._agent_action = action.copy()
        self._patient_current = self._get_current_state_values()
        self._warning_values = self._get_warning_values()

        # log events
        phase = self._get_phase()
        thresholds = (
            self.ppf_mgkgh_threshold,
            self.rftn_gamma_threshold,
            self.nore_gamma_threshold,
        )
        pat_weight = self._patient_weight()
        self._log_drug_events(
            prev_rates,
            new_rates,
            pat_weight,
            thresholds,
        )
        raw_output = self._read_patient_state()
        self._log_output_events(raw_output, raw_output_prev, phase)

        # render
        bis, wav, map_val, hr = raw_output
        obs_bis, obs_wav, obs_map, obs_hr = self._state_value_to_real_value(
            self._patient_current
        )
        self._state_history.append(
            {
                "Time": self.time,
                "BIS": bis,
                "WAV": wav,
                "MAP": map_val,
                "HR": hr,
                "BIS_obs": round(obs_bis),
                "WAV_obs": round(obs_wav),
                "MAP_obs": round(obs_map),
                "HR_obs": round(obs_hr),
            }
        )
        self._rate_history.append(
            {"Time": self.time, "u_prop": ppf, "u_remi": rftn, "u_nore": nore}
        )

        # compute reward
        ppf_mgkgh_thresh, rftn_gamma_thresh, nore_gamma_thresh = thresholds
        threshold_rates = (
            units.mgkgh_to_mgs(ppf_mgkgh_thresh, pat_weight),
            units.gamma_to_mcgs(rftn_gamma_thresh, pat_weight),
            units.gamma_to_mcgs(nore_gamma_thresh, pat_weight),
        )
        reward = reward_module.step_reward(
            raw_output,
            new_rates,
            threshold_rates,
            phase,
        )

        # check termination conditions
        terminated, terminated_early, term_reason = self._check_terminated(
            raw_output, phase
        )
        if terminated:
            steps_left = units.time_to_steps(self.simulation_time - self.time, self.t_s)  # type: ignore
            reward += reward_module.terminal_reward(steps_left, terminated_early, phase)

        # check truncation condition
        truncated = self.time >= self.simulation_time  # type: ignore

        info = self._get_info()
        if terminated or truncated:
            reason = term_reason or ("truncated_max_time" if truncated else "ended")
            info["termination_reason"] = reason
            info["events"] = dict(sorted(self.events.items()))

            if self.render_mode == "human" and self._human_renderer is not None:
                self._human_renderer.show_end_status(reason, phase)
            elif self.render_mode == "terminal":
                stamp = units.format_event_time(self.time)
                print(f"  {stamp}: ended — {reason} (phase: {phase})")

        return self._get_obs(), reward, terminated, truncated, info

    def _log_drug_events(self, prev_rates, rates, pat_weight, thresholds):
        ppf_mgkgh_threshold, rftn_gamma_threshold, nore_gamma_threshold = thresholds
        # save drug infusion stop
        stop_threshold_rates = (
            units.mgkgh_to_mgs(0.2, pat_weight),
            units.gamma_to_mcgs(0.01, pat_weight),
            units.gamma_to_mcgs(0.01, pat_weight),
        )
        for name, prev, now, thresh in zip(
            ("Propofol", "Remifentanil", "Norepinephrine"),
            prev_rates,
            rates,
            stop_threshold_rates,
        ):
            if prev > thresh and now <= thresh:
                self.events[self.time].append(f"{name} stopped")

        ppf_rate, rftn_rate, nore_rate = rates

        # save propofol bolus in events
        ppf_mgkgh = units.mgs_to_mgkgh(ppf_rate, pat_weight)
        if ppf_mgkgh > ppf_mgkgh_threshold:
            ppf_mgs_threshold = units.mgkgh_to_mgs(ppf_mgkgh_threshold, pat_weight)
            ppf_bolus_mgs = ppf_rate - ppf_mgs_threshold
            ppf_bolus_mg = ppf_bolus_mgs * self.t_s
            self.events[self.time].append(
                f"Bolus propofol above {ppf_mgkgh_threshold} mg/kg/h: {ppf_bolus_mg:.2f} mg"
            )

        # save remifentanil bolus in events
        rftn_gamma = units.mcgs_to_gamma(rftn_rate, pat_weight)
        if rftn_gamma > rftn_gamma_threshold:
            rftn_mcgs_threshold = units.gamma_to_mcgs(rftn_gamma_threshold, pat_weight)
            rftn_bolus_mcgs = rftn_rate - rftn_mcgs_threshold
            rftn_bolus_mcg = rftn_bolus_mcgs * self.t_s
            self.events[self.time].append(
                f"Bolus remifentanil above {rftn_gamma_threshold} mcg/kg/min: {rftn_bolus_mcg:.2f} mcg"
            )

        # save high norepinephrine in events
        nore_gamma = units.mcgs_to_gamma(nore_rate, pat_weight)
        if nore_gamma > nore_gamma_threshold:
            nore_diff = nore_gamma - nore_gamma_threshold
            self.events[self.time].append(
                f"Norepinephrine above {nore_gamma_threshold} mcg/kg/min: {nore_diff:.2f} gamma"
            )

    def _log_output_events(self, pat_current, pat_prev, phase):
        bis_prev, wav_prev, _map_prev, _hr_prev = pat_prev
        bis_now, wav_now, map_now, hr_now = pat_current

        # severe hypotension
        if map_now < 45:
            self.events[self.time].append("MAP below 45!")

        # severe bradycardia
        if hr_now < 30:
            self.events[self.time].append("HR below 30!")

        # severe hypotension
        if map_now > 150:
            self.events[self.time].append("MAP above 150!")

        # severe bradycardia
        if hr_now > 150:
            self.events[self.time].append("HR above 150!")

        # anesthesia too deep
        if bis_now < 20 or wav_now < 20:
            self.events[self.time].append("Anesthesia too deep!")

        almost_awake = 75
        # awareness during surgery
        if phase == "surgery" and (bis_now >= almost_awake or wav_now >= almost_awake):
            self.events[self.time].append("Caveat awareness!")

        # waking up after surgery
        if phase == "emergence" and (
            (bis_now >= almost_awake and bis_prev < almost_awake)
            or (wav_now >= almost_awake and wav_prev < almost_awake)
        ):
            self.events[self.time].append("Awaking during emergence...")

    def _get_average_drugs(self):
        if self.time > 0:
            return self.cumulative_doses / self.time
        return np.zeros(3)

    def _check_terminated(self, raw_output, phase) -> tuple[bool, bool, str | None]:
        """If the state is considered to result in potential permanent medical damage, the simulation is ended.
        Output: termination, early_termination, reason
        """

        bis, wav, map_val, hr = raw_output

        # return immediately on safety failures
        if map_val < 40.0:
            return True, True, "severe_hypotension"
        if map_val > 150.0:
            return True, True, "severe_hypertension"
        if hr < 30.0:
            return True, True, "severe_bradycardia"
        if hr > 150.0:
            return True, True, "severe_tachycardia"

        # successful emergence termination
        if phase == "emergence" and (bis >= 80 and wav >= 80):
            self._awake_streak += 1
            # only succesfully awake if sustained high bis and wav
            if self._awake_streak >= self.emergence_awake_steps:
                return True, False, "awake"
        else:
            # reset if asleep again
            self._awake_streak = 0

        return False, False, None

    def _latest_event(self) -> tuple[int, list[str]] | None:
        if not self.events:
            return None
        past_times = [t for t in self.events if t <= self.time]
        if not past_times:
            return None
        latest_t = max(past_times)
        msgs = self.events[latest_t]

        # messages are a list
        return (latest_t, msgs) if msgs else None

    def _format_telemetry_line(self) -> str:
        phase = self._get_phase()
        bis, wav, map_val, hr = self._read_patient_state()
        if self.render_observed:
            bis, wav, map_val, hr = self._state_value_to_real_value(
                self._patient_current
            )
        ppf, rftn, nore = self._action_to_rates(self._agent_action)
        stamp = units.format_event_time(self.time)
        return (
            f"[{stamp} | {phase}] "
            f"BIS={bis:.0f} WAV={wav:.0f} MAP={map_val:.0f} HR={hr:.0f} | "
            f"rates=(ppf={ppf:.2f}, rftn={rftn:.2f}, nore={nore:.2f})"
        )

    def render(self):
        if self.render_mode is None:
            return

        if self.render_mode == "human":
            if self._human_renderer is None:
                self._human_renderer = LiveHumanRenderer(
                    speed=self.render_speed,
                    show_observed=self.render_observed,
                )
            self._human_renderer.update(self)
            return

        if self.render_mode == "terminal":
            telemetry = self._format_telemetry_line()
            if telemetry and telemetry != self._last_telemetry_line:
                print(telemetry)
                self._last_telemetry_line = telemetry

            for t in sorted(self.events):
                if t > self.time:
                    continue
                stamp = units.format_event_time(t)
                for msg in self.events[t]:
                    key = (t, msg)
                    if key in self._printed_events:
                        continue
                    clean_msg = msg.lower().rstrip("!")
                    print(f"  {stamp}: {clean_msg}")
                    self._printed_events.add(key)

    def close(self):
        # the last dashboard frame stays in the notebook cell output
        super().close()
