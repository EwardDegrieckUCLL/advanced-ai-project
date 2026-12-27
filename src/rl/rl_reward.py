"""Reward function for an anesthesia decision."""

# Target limits per signal: (target_low, target_high, floor, ceiling)
LIMITS = {
    "induction": {
        "bis": (40.0, 70.0, 0.0, 100.0),
        "wav": (40.0, 70.0, 0.0, 100.0),
    },
    "surgery": {
        "bis": (40.0, 60.0, 0.0, 100.0),
        "wav": (40.0, 60.0, 0.0, 100.0),
    },
    "vitals": {"map": (65.0, 95.0, 40.0, 150.0), "hr": (40.0, 110.0, 30.0, 150.0)},
}

# Default relative weights for drug usage penalties
DEFAULT_DRUG_COSTS = {
    "propofol": 0.2,
    "remifentanil": 0.2,
    "norepinephrine": 0.3,
}


def band_reward(value, band_limits, penalty=5.0, min_reward=-5.0):
    """Return +1 inside [low, high], decaying outside and clamped to min_reward."""
    low, high, floor, ceiling = band_limits

    # full reward inside the preferred clinical band
    if low <= value <= high:
        return 1.0

    # normalize distance against the available span to floor/ceiling and cap
    if value < low:
        denom = max(low - floor, 1e-6)
        distance = min((low - value) / denom, 2.0)
    else:
        denom = max(ceiling - high, 1e-6)
        distance = min((value - high) / denom, 2.0)

    return max(1.0 - penalty * distance, min_reward)


def step_reward(
    patient_state,
    rates,
    threshold_rates,
    phase: str,
    limits=LIMITS,
    drug_costs=DEFAULT_DRUG_COSTS,
):
    """Compute per-step reward across vital signs, anesthesia depth, and drug rates."""
    phases = ("induction", "surgery", "emergence")
    if phase not in phases:
        raise ValueError(f"Invalid phase, must be in: {phases}")

    bis, wav, map_value, hr = patient_state
    state = {"bis": bis, "wav": wav, "map": map_value, "hr": hr}

    reward = 0.0

    # hemodynamic stability is rewarded in every phase
    vital_limits = limits["vitals"]
    for name in vital_limits:
        reward += band_reward(state[name], vital_limits[name])

    # phase-specific anesthesia depth and emergence shaping
    if phase == "induction":
        induction_limits = limits[phase]
        # lighter, wider target band so the agent is guided down without over-penalizing early steps
        for name in induction_limits:
            reward += 0.5 * band_reward(state[name], induction_limits[name])

    elif phase == "surgery":
        # strict surgical depth band to avoid awareness and oversedation
        surgery_limits = limits[phase]
        for name in surgery_limits:
            reward += band_reward(state[name], surgery_limits[name])
    else:
        # bounded emergence term so awakening doesn't drown out vitals or drug costs
        emergence_score = 0.05 * ((bis - 80.0) + (wav - 80.0))
        reward += max(min(emergence_score, 2.0), -4.0)

    # penalize infusion rates relative to thresholds (capped for occasional boluses)
    for rate, thresh, key in zip(
        rates, threshold_rates, ("propofol", "remifentanil", "norepinephrine")
    ):
        if thresh <= 0:
            raise ValueError(f"Threshold rate for {key} must be positive, got {thresh}")
        reward -= min(rate / thresh, 3.0) * drug_costs[key]

    return reward


def terminal_reward(steps_left, failed: bool, phase: str):
    """
    Reward for early successful termination, penalize if too early.

    The size grows with the steps left, so failing early is worse and succeeding early is better.
    """
    magnitude = 15.0 + 0.5 * steps_left
    if failed:
        return -magnitude
    if phase != "emergence":
        raise ValueError("Success termination is only allowed during emergence.")
    return magnitude
