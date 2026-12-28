"""Rollout evaluation of a policy on AReSEnv across multiple episodes."""

from collections import Counter, defaultdict

import numpy as np

from src.rl.env import OUTPUT_MEAN, OUTPUT_STD, AReSEnv
from src.utils import units


def make_baseline_policy(env):
    """Phase-aware heuristic, written in clinical units and converted to env actions.

    Doses: propofol in mg/kg/h, remifentanil and norepinephrine in ug/kg/min (gamma).
    Reads the noisy observation, like an agent would.
    """

    def to_action(weight, ppf_mgkgh, rftn_gamma, nore_gamma):
        # env action = rate / max rate, see AReSEnv._action_to_rates
        ppf = units.mgkgh_to_mgs(ppf_mgkgh, weight) / env.ppf_rate_max
        rftn = units.gamma_to_mcgs(rftn_gamma, weight) / env.rftn_rate_max
        nore = nore_gamma / env.nore_gamma_max  # weight cancels out
        return np.clip([ppf, rftn, nore], 0.0, 1.0).astype(np.float32)

    def policy(obs, info):
        phase = info["phase"]
        weight = float(obs["patient_characteristics"][1])
        bis, wav, map_val, _hr = obs["patient_current"] * OUTPUT_STD + OUTPUT_MEAN

        if phase == "induction":
            ppf = 12.0 if bis > 60 else 6.0
            rftn = 0.30 if wav > 60 else 0.15
            nore = 0.10 if map_val < 65 else 0.0
        elif phase == "surgery":
            # maintenance, nudged by depth and MAP
            ppf = 9.0 if bis > 55 else (4.0 if bis < 42 else 6.5)
            rftn = 0.25 if wav > 55 else (0.08 if wav < 42 else 0.15)
            nore = 0.10 if map_val < 65 else (0.05 if map_val < 75 else 0.0)
        else:
            # emergence: stop hypnotics/analgesics, support MAP only if low
            ppf = 0.0
            rftn = 0.0
            nore = 0.05 if map_val < 65 else 0.0

        return to_action(weight, ppf, rftn, nore)

    return policy


def _stats(values, width=7):
    v = np.asarray(values, dtype=float)
    return (
        f"mean={v.mean():{width}.2f} std={v.std():{width}.2f} "
        f"min={v.min():{width}.2f} max={v.max():{width}.2f}"
    )


def evaluate_rollouts(
    policy=None,
    num_episodes=30,
    base_seed=42,
    max_steps=600,
    output_noise=True,
):
    """Run full episodes with `policy(obs, info) -> action` and summarize the results.

    policy=None uses the heuristic baseline.
    """
    env = AReSEnv(output_noise=output_noise)
    if policy is None:
        policy = make_baseline_policy(env)

    returns, lengths, emergence_times = [], [], []
    phase_rewards = defaultdict(list)
    reasons = Counter()

    for ep in range(num_episodes):
        obs, info = env.reset(seed=base_seed + ep)
        ep_return, steps, emergence_start = 0.0, 0, None
        terminated = truncated = False

        while steps < max_steps and not (terminated or truncated):
            if emergence_start is None and info["phase"] == "emergence":
                emergence_start = env.time

            obs, reward, terminated, truncated, info = env.step(policy(obs, info))
            ep_return += reward
            steps += 1
            phase_rewards[info["phase"]].append(reward)

        reason = info.get("termination_reason", "max_steps_reached")
        reasons[reason] += 1
        returns.append(ep_return)
        lengths.append(steps)

        # time from the start of emergence until the env counts the patient as awake
        if reason == "awake" and emergence_start is not None:
            emergence_times.append(env.time - emergence_start)

        print(
            f"episode {ep + 1:3d}/{num_episodes} | steps={steps:3d} | "
            f"return={ep_return:8.1f} | {reason}",
            flush=True,
        )

    env.close()

    print(f"episodes: {num_episodes} (output_noise={output_noise})")
    print(f"return  : {_stats(returns)}")
    print(f"length  : {_stats(lengths, width=6)} steps")

    print("\nper-phase step reward:")
    for phase in ("induction", "surgery", "emergence"):
        if phase_rewards[phase]:
            print(
                f"  {phase:10s} {_stats(phase_rewards[phase])} n={len(phase_rewards[phase])}"
            )

    print("\ntermination reasons:")
    for reason, count in reasons.most_common():
        print(f"  {reason:22s}: {count:3d} ({100.0 * count / num_episodes:5.1f}%)")

    if emergence_times:
        minutes = np.asarray(emergence_times) / 60
        print(f"\nemergence time (start -> awake): {_stats(minutes, width=5)} min")
    else:
        print("\nemergence time: no episode ended with 'awake'")


if __name__ == "__main__":
    evaluate_rollouts()
