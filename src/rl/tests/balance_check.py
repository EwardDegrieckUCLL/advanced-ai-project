"""Quick reward sanity check: direction, scale, terminal reward."""

import itertools
import random
import statistics

from src.rl.rl_reward import step_reward, terminal_reward
from src.utils import units

# Placeholder patient weight distribution
WEIGHT_MEAN, WEIGHT_STD = 70.0, 15.0  # kg
WEIGHT_MIN, WEIGHT_MAX = 40.0, 150.0

# Drug rate thresholds (mg/kg/h, mcg/kg/min, mcg/kg/min) and scenario ranges
THRESHOLDS_PERKG = (15.0, 0.3, 0.2)  # Env defaults: standard maximum rates
NORMAL = ((4.0, 8.0), (0.0, 0.2), (0.0, 0.15))  # Typical maintenance ranges
INDUCTION = (
    (4.0, 100.0),
    (0.05, 0.5),
    (0.0, 0.0),
)  # Up to ~10x propofol threshold during induction
EMERGENCE = ((0.0, 2.0), (0.0, 0.05), (0.0, 0.05))  # Tapering/stopping infusions

OK_STATE = (50, 50, 80, 70)  # BIS, WAV, MAP, HR all on target
OK_PERKG = tuple((lo + hi) / 2 for lo, hi in NORMAL)

STATES = {
    # BIS, # WAV, # MAP, # HR
    "induction": [(45, 95), (45, 95), (55, 110), (50, 120)],
    "surgery": [(35, 65), (35, 65), (60, 100), (45, 115)],
    "emergence": [(60, 100), (60, 100), (65, 105), (55, 115)],
}

# Mapping: scenario_name -> (phase, rate_ranges, state_ranges)
SCENARIOS = {
    "induction": ("induction", INDUCTION, STATES["induction"]),
    "surgery": ("surgery", NORMAL, STATES["surgery"]),
    "emergence": ("emergence", EMERGENCE, STATES["emergence"]),
}


def to_rates(perkg, weight):
    """Convert per-kg rates mg/kg/h -> mg/s and mcg/kg/min -> mg/s."""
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


def non_increasing(values):
    """Return True if consecutive values never increase."""
    return all(a >= b for a, b in itertools.pairwise(values))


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
        "less drug is better": get_reward(rates=(0, 0, 0)) > get_reward(),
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
    """Sample plausible states and rates across phases to check reward scale and tails."""
    rng = random.Random(seed)
    # Draw one patient weight per (scenario, sample) pair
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
    mins = {}
    for name, (phase, rate_ranges, state_ranges) in SCENARIOS.items():
        values = []
        for _ in range(n):
            w = next(weight_iter)
            rates_abs = range_to_rates(rate_ranges, w)
            rates = tuple(rng.uniform(lo, hi) for lo, hi in rates_abs)
            state = tuple(rng.uniform(*r) for r in state_ranges)
            values.append(get_reward(state=state, rates=rates, weight=w, phase=phase))
        mins[name] = min(values)
        print(
            f"  {name:10s} {statistics.mean(values):6.2f} {min(values):7.2f} {max(values):6.2f}"
        )

    if not mins:
        return

    if min(mins.values()) < -20:
        warnings.append(
            f"extreme worst step ({min(mins.values()):.1f}): check caps and weights"
        )


def terminal(warnings):
    """Compare failure terminal penalties against remaining undiscounted phase rewards."""
    cases = {
        "surgery": (get_reward(state=OK_STATE), 430),
        "emergence": (
            get_reward(state=(85, 85, 80, 70), rates=(0, 0, 0), phase="emergence"),
            120,
        ),
    }
    print("\nterminal reward on failure (vs. reward forfeited by ending early)")
    print(f"  {'phase':10s} {'steps left':>10s} {'forfeited':>9s} {'failure':>8s}")

    for phase, (typical, total) in cases.items():
        for left in (total - 10, total // 2, 5):
            forfeited, failure = (
                typical * left,
                terminal_reward(steps_left=left, failed=True, phase=phase),
            )
            flag = ""
            if failure >= 0:
                flag = "  <-- failure is not penalized"
                warnings.append(f"{phase}: terminal reward on failure must be negative")
            elif forfeited > 0 and abs(failure) > 10 * forfeited:
                flag = "  <-- penalty dominates"
                warnings.append(
                    f"{phase}: terminal penalty is more than 10x the forfeited reward"
                )
            print(f"  {phase:10s} {left:10d} {forfeited:9.1f} {failure:8.1f}{flag}")


def main():
    """Run all reward checks and report deduplicated warnings."""
    warnings = []
    ordering(warnings)
    balance(warnings)
    terminal(warnings)

    unique_warnings = list(dict.fromkeys(warnings))
    if unique_warnings:
        print("\nwarnings:\n  - " + "\n  - ".join(unique_warnings))
    else:
        print("\nall good")


if __name__ == "__main__":
    main()
