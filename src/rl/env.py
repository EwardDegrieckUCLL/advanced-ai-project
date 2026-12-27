from collections import defaultdict

import gymnasium as gym
import numpy as np
from AReS import DoHMeasure, Interaction, Simulator, SimulatorMode
from gymnasium import spaces

from src.rl import rl_reward as reward_module
from src.utils import samples, units

# age, weight, height
PAT_MEAN = np.array([45.0, 70.0, 175.0], dtype=np.float32)
PAT_STD = np.array([20.0, 15.0, 15.0], dtype=np.float32)

# BIS, WAV, MAP, HR
OUTPUT_MEAN = np.array([50.0, 50.0, 75.0, 70.0], dtype=np.float32)
OUTPUT_STD = np.array([20.0, 20.0, 15.0, 15.0], dtype=np.float32)


class AReSEnv(gym.Env):
    metadata = {"render_modes": ["human", "terminal"]}  # noqa: RUF012

    def __init__(
        self,
        t_s=10,  # seconds
        patient_data: list[int] | None = None,  # list; height, weight, age, sex, BMI
        intubation_start=180,  # seconds after sim start
        surgery_start=360,  # seconds after sim start
        surgery_duration=45 * 60,  # seconds
        ppf_rate_max=20,  # mg/s, max rate incl. bolus
        ppf_mgkgh_treshold=15,  # mg/kg/h, max standard rate
        rftn_rate_max=10,  # mcg/s, max rate incl. bolus
        rftn_gamma_treshold=0.3,  # mcg/kg/min, max standard rate
        nore_gamma_treshold=0.2,  # mcg/kg/min
        nore_gamma_max=0.3,  # mcg/kg/min
        surgeon_warning_time=180,  # seconds
        surgeon_warning_error=120,  # seconds
        warning_memory_span=15 * 60,  # seconds
        render_mode: str | None = None,
        output_noise: bool = True,
        random_seed: int | None = None,  # for reproducible simulations
    ):
        super().__init__()
        self.t_s = t_s

        # log events
        self.time = 0
        self.events = defaultdict(list)  # dict; value = time, key = list of events

        # patient
        self._fixed_patient_data = patient_data
        self.patient_data = patient_data

        # operation
        self.intubation_start = intubation_start
        self.surgery_start = surgery_start  # expected
        self.real_surgery_start = None
        self.surgery_duration = surgery_duration
        self.real_surgery_end = None

        # simulator
        self.sim = None
        self.simulation_time = None

        # drug rates
        self.ppf_rate_max = ppf_rate_max
        self.ppf_mgkgh_treshold = ppf_mgkgh_treshold
        self.rftn_rate_max = rftn_rate_max
        self.rftn_gamma_treshold = rftn_gamma_treshold
        self.nore_gamma_max = nore_gamma_max
        self.nore_gamma_treshold = nore_gamma_treshold

        # total (cumulative) doses
        self.cumulative_doses = np.zeros(3)

        # initialize agent and environment variables
        self._agent_action = np.array(np.zeros(3), dtype=np.float32)
        self._patient_initial = np.array(np.zeros(4), dtype=np.float32)
        self._patient_current = np.array(np.zeros(4), dtype=np.float32)
        self._patient_characteristics = np.array(np.zeros(4), dtype=np.float32)
        self._warning_values = np.array([0, 0, -1], dtype=np.float32)

        # surgeon warning (at least what he promised to do)
        self.surgeon_warning_time = surgeon_warning_time
        self.surgeon_warning_error = surgeon_warning_error
        self.real_surgeon_warning = None

        # warning memory time; max lead ahead as keep in memory
        self.warning_memory_span = warning_memory_span

        # options
        self.render_mode = render_mode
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
        # + patient parameters (4)
        # + time to expected intubation and surgery start (2)
        # + time to expected surgery end (1), unkown beforehand
        # = 14D vector
        current_action = spaces.Box(low=0.0, high=1.0, shape=(3,), dtype=np.float32)
        pat_state_low = np.array(
            [
                -np.inf,  # BIS
                -np.inf,  # WAV
                -np.inf,  # MAP
                -np.inf,  # HR
            ],
            dtype=np.float32,
        )
        pat_state_high = np.array(
            [
                np.inf,  # BIS
                np.inf,  # WAV
                np.inf,  # MAP
                np.inf,  # HR
            ],
            dtype=np.float32,
        )
        pat_state_initial = spaces.Box(
            low=pat_state_low, high=pat_state_high, shape=(4,), dtype=np.float32
        )
        pat_state_current = spaces.Box(
            low=pat_state_low, high=pat_state_high, shape=(4,), dtype=np.float32
        )
        pat_char_low = np.array(
            [
                18.0,  # age
                30.0,  # weight
                130.0,  # height
                0,  # sex
            ],
            dtype=np.float32,
        )
        pat_char_high = np.array(
            [
                100.0,  # age
                180.0,  # weight
                210.0,  # height
                1,  # sex
            ],
            dtype=np.float32,
        )
        pat_characteristics = spaces.Box(
            low=pat_char_low,
            high=pat_char_high,
            shape=(4,),
            dtype=np.float32,
        )
        warning_values = spaces.Box(
            low=-1, high=1, shape=(3,), dtype=np.float32
        )  # scale 0 to 1, 0.5: moment of event, -1: unknown yet
        self.observation_space = spaces.Dict(
            {
                "agent": current_action,
                "patient_initial": pat_state_initial,
                "patient_current": pat_state_current,
                "patient_characteristics": pat_characteristics,
                "warning_values": warning_values,
            }
        )

    def _check_ready_to_start(self):
        if self.time != 0:
            raise ValueError("Simulation already started!")

    def _build_stimuli(self):
        self._check_ready_to_start()

        # intubation
        intubation, intubation_event = samples.sample_intubation(
            self.intubation_start, self.rng
        )
        self.events = samples.merge_events(self.events, intubation_event)

        # surgery
        start = samples.sample_time(self.surgery_start, std=30, rng=self.rng)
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

    def _build_blood_losses(self):
        self._check_ready_to_start()

        real_start = self.real_surgery_start
        real_duration = self.real_surgery_end - self.real_surgery_start

        if real_start is None or real_duration is None:
            raise ValueError("Surgery not generated yet!")

        volume_status, volume_events = samples.sample_blood_losses(
            real_start, real_duration, self.rng
        )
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
        raw = np.asarray(
            self._read_patient_state(),
            dtype=np.float32,
        )

        # standard scale, for mean and std values, please see global variables
        return (raw - OUTPUT_MEAN) / OUTPUT_STD

    def _state_value_to_real_value(self, value):
        return (value * OUTPUT_STD) + OUTPUT_MEAN

    def reset(self, *, seed: int | None = None, options=None):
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

        # reset agent actions
        self._agent_action = np.array(np.zeros(3), dtype=np.float32)

        # build events
        stimuli = self._build_stimuli()
        volume_status = self._build_blood_losses()

        self.real_surgeon_warning = self._generate_real_warning_time()
        self.events[self.real_surgeon_warning].append("Surgeon announces end")

        self.simulation_time = (
            self.real_surgery_end + 20 * 60
        )  # allow up to 20 minutes of time for emergence

        # build patient
        if self._fixed_patient_data is None:
            self.patient_data = samples.sample_demographics(self.rng)
        self._patient_characteristics = np.asarray(self.patient_data, dtype=np.float32)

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
            seed_variability=int(self.rng.integers(2**31)),
        )

        # reset observation space
        self._patient_initial = self._get_current_state_values()
        self._patient_current = self._get_current_state_values()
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
                mean=self.surgeon_warning_time,
                std=self.surgeon_warning_error,
                rng=self.rng,
            ),
        )

        return self.real_surgery_end - surgeon_warning_ahead

    def _get_warning_value(self, time_event):
        span = self.warning_memory_span
        if span <= 0:
            raise ValueError("Memory span must be positive!")

        # 0.5 at event, 0 if ahead, 1 after
        delta = (time_event - self.time) / span

        # higher slop gives more effect on proximity to event
        slope = 3
        return np.float32(0.5 + 0.5 * np.tanh(delta * slope))

    def _get_warning_values(self):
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
                end_warning,
            ],
            dtype=np.float32,
        )

    def _get_obs(self):
        return {
            "agent": self._agent_action,
            "patient_initial": self._patient_initial,
            "patient_current": self._patient_current,
            "patient_characteristics": self._patient_characteristics,
            "warning_values": self._get_warning_values(),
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
        pat_weight = self.patient_data[1]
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
        intubation_val, start_surgery, end_surgery = self._warning_values
        info["warning_times"] = {
            "intubation": self._warning_value_to_time(intubation_val),
            "start_surgery": self._warning_value_to_time(start_surgery),
            "end_surgery": self._warning_value_to_time(end_surgery),
        }

        return info

    def _warning_value_to_time(self, value):
        if value == -1:
            return None
        return value * self.warning_memory_span

    def _action_to_rates(self, action):
        a_ppf, a_rftn, a_nore = np.asarray(action, dtype=np.float32)
        if self.patient_data is None:
            raise ValueError("There is no patient initialized!")

        pat_weight = self.patient_data[1]

        ppf_rate = a_ppf * self.ppf_rate_max
        rftn_rate = a_rftn * self.rftn_rate_max

        nore_rate_max = units.gamma_to_mcgs(self.nore_gamma_max, pat_weight)
        nore_rate = a_nore * nore_rate_max

        return ppf_rate, rftn_rate, nore_rate

    def _get_phase(self):
        if self.time < self.intubation_start:
            return "induction"
        elif self.time < self.real_surgery_end:
            return "surgery"
        else:
            return "emergence"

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
        self.sim.one_step_simulation(u_prop=ppf, u_remi=rftn, u_nore=nore, u_rocu=0)

        # update observation space
        self._agent_action = action.copy()
        self._patient_current = self._get_current_state_values()
        self._warning_values = self._get_warning_values()

        # update time
        self.time += self.t_s

        # log events
        tresholds = (
            self.ppf_mgkgh_treshold,
            self.rftn_gamma_treshold,
            self.nore_gamma_treshold,
        )
        pat_weight = self.patient_data[1]
        self._log_drug_events(
            prev_rates,
            new_rates,
            pat_weight,
            tresholds,
        )
        raw_output = self._read_patient_state()
        self._log_output_events(raw_output, raw_output_prev)

        # compute reward
        ppf_mgkgh_tresh, rftn_gamma_tresh, nore_gamma_tresh = tresholds
        treshold_rates = (
            units.mgkgh_to_mgs(ppf_mgkgh_tresh, pat_weight),
            units.gamma_to_mcgs(rftn_gamma_tresh, pat_weight),
            units.gamma_to_mcgs(nore_gamma_tresh, pat_weight),
        )
        phase = self._get_phase()
        reward = reward_module.step_reward(
            raw_output,
            new_rates,
            treshold_rates,
            phase,
        )

        # check termination conditions
        terminated, terminated_early, term_reason = self._check_terminated(
            raw_output, phase
        )
        if terminated:
            steps_left = units.time_to_steps(self.simulation_time - self.time, self.t_s)
            reward += reward_module.terminal_reward(steps_left, terminated_early, phase)

        # check truncation condition
        truncated = self.time >= self.simulation_time

        info = self._get_info()
        if term_reason:
            info["termination_reason"] = term_reason

        # all current events
        if terminated or truncated:
            info["events"] = dict(sorted(self.events.items()))

        return self._get_obs(), reward, terminated, truncated, info

    def _log_drug_events(self, prev_rates, rates, pat_weight, tresholds):
        ppf_mgkgh_treshold, rftn_gamma_treshold, nore_gamma_treshold = tresholds
        # save drug infusion stop
        for name, prev, now in zip(
            ("Propofol", "Remifentanil", "Norepinephrine"), prev_rates, rates
        ):
            if prev > 0.1 and now <= 0.1:
                self.events[self.time].append(f"{name} stopped")

        ppf_rate, rftn_rate, nore_rate = rates

        # save propofol bolus in events
        ppf_mgkgh = units.mgs_to_mgkgh(ppf_rate, pat_weight)
        if ppf_mgkgh > ppf_mgkgh_treshold:
            ppf_mgs_treshold = units.mgkgh_to_mgs(ppf_mgkgh_treshold, pat_weight)
            ppf_bolus_mgs = ppf_rate - ppf_mgs_treshold
            ppf_bolus_mg = ppf_bolus_mgs * self.t_s
            self.events[self.time].append(
                f"Bolus propofol above {ppf_mgkgh_treshold} mg/kg/h: {ppf_bolus_mg} mg"
            )

        # save remifentanil bolus in events
        rftn_gamma = units.mcgs_to_gamma(rftn_rate, pat_weight)
        if rftn_gamma > rftn_gamma_treshold:
            rftn_mcgs_treshold = units.gamma_to_mcgs(rftn_gamma_treshold, pat_weight)
            rftn_bolus_mcgs = rftn_rate - rftn_mcgs_treshold
            rftn_bolus_mcg = rftn_bolus_mcgs * self.t_s
            self.events[self.time].append(
                f"Bolus remifentanil above {rftn_gamma_treshold} mcg/kg/min: {rftn_bolus_mcg} mcg"
            )

        # save high norepinephrine in events
        # save remifentanil bolus in events
        nore_gamma = units.mcgs_to_gamma(nore_rate, pat_weight)
        if nore_rate > nore_gamma_treshold:
            nore_mcgs_treshold = units.gamma_to_mcgs(nore_gamma_treshold, pat_weight)
            nore_diff = nore_gamma - nore_mcgs_treshold
            self.events[self.time].append(
                f"Norepinephrine above {nore_gamma_treshold} mcg/kg/min: {nore_diff} gamma"
            )

    def _log_output_events(self, pat_current, pat_prev):
        bis_prev, wav_prev, _map_prev, _hr_prev = pat_prev
        bis_now, wav_now, map_now, hr_now = pat_current
        phase = self._get_phase()

        # severe hypotension
        if map_now < 45:
            self.events[self.time].append("MAP below 45!")

        # severe hypotension
        if hr_now < 30:
            self.events[self.time].append("HR below 30!")

        # anesthesia too deep
        if bis_now < 20 or wav_now < 20:
            self.events[self.time].append("Anesthesia too deep!")

        # awareness during surgery
        if phase == "surgery" and (bis_now >= 80 or wav_now >= 80):
            self.events[self.time].append("Caveat awareness!")

        # waking up after surgery
        if phase == "emergence" and (
            (bis_now >= 80 and bis_prev < 80) or (wav_now >= 80 and wav_prev < 80)
        ):
            self.events[self.time].append("Awaking during emergence")

    def _get_average_drugs(self):
        return self.cumulative_doses / self.time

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
        if hr > 180.0:
            return True, True, "severe_tachycardia"

        # successful emergence termination
        if phase == "emergence" and (bis >= 80 and wav >= 80):
            return True, False, "succesfully_awake"

        return False, False, None
