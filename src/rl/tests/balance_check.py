"""Quick reward sanity check: direction, scale, worst case, terminal reward."""

import random
import statistics

from src.rl.rl_reward import step_reward, terminal_reward
from src.utils import units

# Placeholder patient weight distribution
WEIGHT_MEAN, WEIGHT_STD = 70.0, 15.0  # kg
WEIGHT_MIN, WEIGHT_MAX = 40.0, 150.0

# Episode geometry, mirroring the AReSEnv defaults
T_S = 10
INTUBATION_START, SURGERY_START, SURGERY_DURATION = 180, 360, 35 * 60
EMERGENCE_ALLOWANCE = 20 * 60

SURGERY_END = SURGERY_START + SURGERY_DURATION
EPISODE_END = SURGERY_END + EMERGENCE_ALLOWANCE

PHASE_STEPS = {
    "induction": INTUBATION_START // T_S,
    "surgery": (SURGERY_END - INTUBATION_START) // T_S,
    "emergence": (EPISODE_END - SURGERY_END) // T_S,
}
EPISODE_STEPS = EPISODE_END // T_S

# Discount factor, must match the one the algorithm trains with
GAMMA = 0.99

# Drug rate thresholds (mg/kg/h, mcg/kg/min, mcg/kg/min) and scenario ranges
THRESHOLDS_PERKG = (15.0, 0.3, 0.2)  # Env defaults: standard maximum rates
NORMAL = ((4.0, 8.0), (0.0, 0.2), (0.0, 0.15))  # Typical maintenance ranges
INDUCTION = ((4.0, 100.0), (0.05, 0.5), (0.0, 0.0))  # Up to ~10x propofol threshold
EMERGENCE = ((0.0, 2.0), (0.0, 0.05), (0.0, 0.05))  # Tapering/stopping infusions

OK_STATE = (50, 50, 80, 70)  # BIS, WAV, MAP, HR all on target
OK_PERKG = tuple((lo + hi) / 2 for lo, hi in NORMAL)

# Plausible operating ranges per signal: (low, high) for BIS, WAV, MAP, HR
STATES = {
    "induction": [(45, 95), (45, 95), (55, 110), (50, 120)],
    "surgery": [(35, 65), (35, 65), (60, 100), (45, 115)],
    "emergence": [(60, 100), (60, 100), (65, 105), (55, 115)],
}

# Worst states the agent can still be in without the env terminating
WORST_STATES = {
    "induction": [(100, 100, 41, 149), (95, 95, 50, 125)],
    "surgery": [(100, 100, 41, 149), (90, 90, 50, 130), (25, 25, 48, 38)],
    "emergence": [(30, 30, 41, 149), (40, 40, 50, 130)],
}

# Mapping: scenario_name -> (phase, rate_ranges, state_ranges)
SCENARIOS = {
    "induction": ("induction", INDUCTION, STATES["induction"]),
    "surgery": ("surgery", NORMAL, STATES["surgery"]),
    "emergence": ("emergence", EMERGENCE, STATES["emergence"]),
}


def to_rates(perkg, weight):
    """Convert per-kg rates mg/kg/h -> mg/s and mcg/kg/min -> mcg/s."""
    ppf, rftn, nore = perkg
    return (
        units.mgkgh_to_mgs(ppf, weight),
        units.gamma_to_mcgs(rftn, weight),
        units.gamma_to_mcgs(nore, weight),
    )


OK_RATES = to_rates(OK_PERKG, WEIGHT_MEAN)


def range_to_rates(perkg_ranges, weight):
    """Convert per-drug (low, high) per-kg tuples into absolute rate pairs."""
    lows = to_rates(tuple(lo for lo, _ in perkg_ranges), weight)
    highs = to_rates(tuple(hi for _, hi in perkg_ranges), weight)
    return tuple(zip(lows, highs))


def make_state(bis=50, wav=50, map_value=75, hr=70):
    """Default good state during surgery."""
    return (bis, wav, map_value, hr)


def get_reward(
    state=OK_STATE,
    rates=OK_RATES,
    thresholds_perkg=THRESHOLDS_PERKG,
    weight=WEIGHT_MEAN,
    phase="surgery",
):
    """Default by standard weight and during surgery."""
    threshold_rates = to_rates(thresholds_perkg, weight)
    return step_reward(state, rates, threshold_rates, phase)


def typical_reward(phase):
    """Reward for a well-managed step in this phase."""
    if phase == "emergence":
        return get_reward(state=(85, 85, 80, 70), rates=(0, 0, 0), phase="emergence")
    return get_reward(state=OK_STATE, phase=phase)


def ordering(warnings):
    """Check monotonic preference ordering and terminal-reward contracts."""
    ok_reward_surgery = get_reward()  # default

    checks = {
        "in band > too light (surgery)": ok_reward_surgery
        > get_reward(state=make_state(bis=80, wav=80)),
        "in band > too deep (surgery)": ok_reward_surgery
        > get_reward(state=make_state(bis=20, wav=20)),
        "normal MAP > too low MAP": get_reward(state=make_state(map_value=75))
        > get_reward(state=make_state(map_value=55)),
        "normal MAP > too high MAP": get_reward(state=make_state(map_value=75))
        > get_reward(state=make_state(map_value=150)),
        "normal HR > too low HR": get_reward(state=make_state(hr=75))
        > get_reward(state=make_state(hr=35)),
        "normal HR > too high HR": get_reward(state=make_state(hr=75))
        > get_reward(state=make_state(hr=140)),
        "drug penalty is capped": abs(
            get_reward(rates=to_rates((45.0, 0.9, 0.6), WEIGHT_MEAN))
            - get_reward(rates=to_rates((150.0, 3.0, 2.0), WEIGHT_MEAN))
        )
        < 1e-9,
        "same per kg dose, same reward": abs(
            get_reward(weight=50, rates=to_rates(OK_PERKG, 50))
            - get_reward(weight=120, rates=to_rates(OK_PERKG, 120))
        )
        < 1e-4,
        "awake > asleep (emergence)": get_reward(
            make_state(bis=90, wav=90), phase="emergence"
        )
        > get_reward(make_state(bis=50, wav=50), phase="emergence"),
        "failure gets negative reward in every phase": all(
            terminal_reward(steps_left=100, failed=True, phase=p) < 0
            for p in ("induction", "surgery", "emergence")
        ),
        "success positive reward in emergence": terminal_reward(
            steps_left=100, failed=False, phase="emergence"
        )
        > 0,
    }

    failed = [name for name, ok in checks.items() if not ok]
    print(f"ordering: {len(checks) - len(failed)}/{len(checks)} passed")
    if failed:
        warnings.append("ordering failed: " + "; ".join(failed))


def balance(warnings, seed=42, n=120):
    """Sample plausible states and rates per phase to check the normal operating region."""
    rng = random.Random(seed)
    weights = [
        min(max(rng.gauss(WEIGHT_MEAN, WEIGHT_STD), WEIGHT_MIN), WEIGHT_MAX)
        for _ in range(n * len(SCENARIOS))
    ]
    print(
        f"\nreward per step (random plausible states; weight ~ N({WEIGHT_MEAN:.0f}, {WEIGHT_STD:.0f}) kg, "
        f"sampled mean {statistics.mean(weights):.1f}, std {statistics.stdev(weights):.1f})"
    )
    print(f"  {'scenario':10s} {'mean':>6s} {'min':>7s} {'max':>6s}")

    weight_iter = iter(weights)
    for name, (phase, rate_ranges, state_ranges) in SCENARIOS.items():
        values = []
        for _ in range(n):
            w = next(weight_iter)
            rates_abs = range_to_rates(rate_ranges, w)
            rates = tuple(rng.uniform(lo, hi) for lo, hi in rates_abs)
            state = tuple(rng.uniform(*r) for r in state_ranges)
            values.append(get_reward(state=state, rates=rates, weight=w, phase=phase))

        mean_value = statistics.mean(values)
        flag = ""
        if mean_value < 0:
            flag = "  <-- an average episode scores below zero"
            warnings.append(
                f"{name}: mean reward for a plausible state is negative ({mean_value:.2f})"
            )
        print(
            f"  {name:10s} {mean_value:6.2f} {min(values):7.2f} {max(values):6.2f}{flag}"
        )


def discounted(per_step, steps):
    """Discounted sum of a constant per-step reward over `steps` steps."""
    if GAMMA >= 1.0:
        return per_step * steps
    return per_step * (1.0 - GAMMA**steps) / (1.0 - GAMMA)


def tail(warnings):
    """Terminating must never beat continuing, even from the worst survivable state."""
    print(f"\nworst survivable state vs. terminating (discounted, gamma={GAMMA})")
    print(f"  {'phase':10s} {'worst/step':>10s} {'continue':>9s} {'terminate':>10s}")

    for phase, states in WORST_STATES.items():
        left = PHASE_STEPS[phase]
        worst = min(get_reward(state=s, phase=phase) for s in states)
        keep = discounted(worst, left)
        failure = terminal_reward(steps_left=left, failed=True, phase=phase)

        flag = ""
        if failure > keep:
            flag = "  <-- terminating is cheaper than treating"
            warnings.append(
                f"{phase}: failure penalty is smaller than the worst survivable trajectory"
            )
        print(f"  {phase:10s} {worst:10.2f} {keep:9.1f} {failure:10.1f}{flag}")


def success(warnings):
    """Waking the patient early must beat drifting to the end of the episode."""
    typical = typical_reward("emergence")
    total = PHASE_STEPS["emergence"]

    print(
        f"\nsuccessful emergence vs. drifting to truncation (discounted, gamma={GAMMA})"
    )
    print(f"  {'steps left':>10s} {'linger':>10s} {'wake now':>10s}   prefers")

    for left in (total - 10, total // 2, 5):
        linger = discounted(typical, left)
        wake = terminal_reward(steps_left=left, failed=False, phase="emergence")

        prefers = "wake" if wake >= linger else "LINGER"
        flag = ""
        if wake < linger:
            flag = "  <-- lingering pays more than waking"
            warnings.append(
                "emergence: success bonus is smaller than drifting to truncation"
            )
        print(f"  {left:10d} {linger:10.1f} {wake:10.1f}   {prefers}{flag}")


def terminal(warnings):
    """Compare failure penalties against a whole episode's worth of reward."""
    episode_total = (
        typical_reward("induction") * PHASE_STEPS["induction"]
        + typical_reward("surgery") * PHASE_STEPS["surgery"]
        + typical_reward("emergence") * PHASE_STEPS["emergence"]
    )

    print(
        f"\nterminal reward on failure (a well-managed episode is worth ~{episode_total:.0f}) (forfeited with discounted, gamma={GAMMA})"
    )
    print(f"  {'phase':10s} {'steps left':>10s} {'forfeited':>9s} {'failure':>8s}")

    for phase in ("surgery", "emergence"):
        typical = typical_reward(phase)
        total = PHASE_STEPS[phase]
        for left in (total - 10, total // 2, 5):
            forfeited = discounted(typical, left)
            failure = terminal_reward(steps_left=left, failed=True, phase=phase)

            flag = ""
            if failure >= 0:
                flag = "  <-- failure is not penalized"
                warnings.append(f"{phase}: terminal reward on failure must be negative")
            elif abs(failure) > 5 * episode_total:
                flag = "  <-- penalty may destabilize learning"
                warnings.append(
                    f"{phase}: failure penalty is large next to a whole episode; consider scaling rewards"
                )
            print(f"  {phase:10s} {left:10d} {forfeited:9.1f} {failure:8.1f}{flag}")


def main():
    """Run all reward checks and report deduplicated warnings."""
    warnings = []
    ordering(warnings)
    balance(warnings)
    success(warnings)
    tail(warnings)
    terminal(warnings)

    unique_warnings = list(dict.fromkeys(warnings))
    if unique_warnings:
        print("\nwarnings:\n  - " + "\n  - ".join(unique_warnings))
    else:
        print("\nall good")


if __name__ == "__main__":
    main()
