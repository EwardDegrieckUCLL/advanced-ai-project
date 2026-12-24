"""Reward for each 10-second decision."""

# Rewards when between and including the low and high limits (= band)
BIS_LO = 40.0
BIS_HI = 60.0
WAV_LO = 40.0
WAV_HI = 60.0
MAP_LO = 65.0
MAP_HI = 95.0
HR_LO = 35.0
HR_HIGH = 120.0

# Outside band, each ... is a penalty of one
BIS_SCALE = 5.0
WAV_SCALE = 5.0
MAP_SCALE = 5.0
HR_SCALE = 3.0

# Also consider total drug dosing (less is better) and penalize abrupt changes
DRUG_WEIGHT = 0.05
SMOOTH_WEIGHT = 0.02

# MAP below this, in mmHg, ends the episode. The reward function does not apply it.
MAP_FAIL = 40.0
# Extra penalty subtracted once by the environment when MAP_FAIL is crossed.
MAP_FAIL_PENALTY = 10.0


# value is the measurement, low and high are the band edges, scale is the units per penalty point.
def band_term(value, low, high, scale):
    """+1 inside the band. Outside, -1 per `scale` units, capped at -2."""
    if low <= value <= high:
        return 1.0
    if value < low:
        return -min((low - value) / scale, 2.0)
    return -min((value - high) / scale, 2.0)


def step_reward(bis, wav, map, hr, action, previous_action):
    # Both actions are length 3, in [0, 1]: propofol, remifentanil, norepinephrine.
    """Score the last BIS and MAP of the decision, plus the previous action applied.

    `action` and `previous_action` are length-3 sequences in [0, 1],
    in order: propofol, remifentanil, norepinephrine.
    """
    # Total drug cost: 0 = all pumps off, 3 = every pump at max setting.
    drug_cost = float(action[0]) + float(action[1]) + float(action[2])
    # Smoothness is the sum of absolute changes since last decision.
    smooth_cost = (
        # propofol
        abs(float(action[0]) - float(previous_action[0]))
        # remifentanil
        + abs(float(action[1]) - float(previous_action[1]))
        # norepinephrine
        + abs(float(action[2]) - float(previous_action[2]))
    )
    # Add band scores, then subtract the two costs. No failure penalty here.
    return (
        band_term(bis, BIS_LO, BIS_HI, BIS_SCALE)
        + band_term(wav, WAV_LO, WAV_HI, WAV_SCALE)
        + band_term(map, MAP_LO, MAP_HI, MAP_SCALE)
        + band_term(hr, HR_LO, HR_HIGH)
        - DRUG_WEIGHT * drug_cost
        - SMOOTH_WEIGHT * smooth_cost
    )
