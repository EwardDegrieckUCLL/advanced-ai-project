"""Run a single episode of AReSEnv with either a callable policy or a trained model."""

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class EpisodeResult:
    total_reward: float
    steps: int
    rewards: list[float]
    terminated: bool
    truncated: bool
    reason: str | None
    final_info: dict[str, Any]
    events: dict[int, list[str]]


@dataclass
class RolloutResult:
    episodes: int
    all_rewards: list[float]
    terminated: int
    truncated: int
    reasons_terminated: dict[str, int]
    reasons_truncated: dict[str, int]
    max_steps_reached: int


def run_episode(
    env,
    manual_policy,
    model,
    seed: int | None = None,
    deterministic: bool = True,
    max_steps: int | None = None,
) -> EpisodeResult:
    """Run one episode and return its outcome.

    agent: either a trained model with .predict(obs), or a fixed policy
    max_steps: optional safety cap; the env truncates on its own at simulation_time
    """
    if (manual_policy is None and model is None) or (
        manual_policy is not None and model is not None
    ):
        raise ValueError("Choose either a manual policy or a model to guide the agent!")

    obs, info = env.reset(seed=seed)
    env.render()  # no-op when render_mode is None

    rewards: list[float] = []
    terminated = False
    truncated = False

    while not (terminated or truncated):
        if model:
            action, _ = model.predict(obs, deterministic=deterministic)
        elif manual_policy:
            action = manual_policy(obs)

        obs, reward, terminated, truncated, info = env.step(action)
        rewards.append(float(reward))
        env.render()

        if max_steps is not None and len(rewards) >= max_steps:
            break

    reason = info.get("termination_reason")
    if reason is None and max_steps is not None and len(rewards) >= max_steps:
        reason = "max_steps_reached"

    return EpisodeResult(
        total_reward=float(np.sum(rewards)),
        steps=len(rewards),
        rewards=rewards,
        terminated=terminated,
        truncated=truncated,
        reason=reason,
        events=dict(sorted(getattr(env, "events", {}).items())),
        final_info=info,
    )


def rollout(
    episodes,
    env,
    manual_policy,
    model,
    seed: int | None = None,
    deterministic: bool = True,
    max_steps: int | None = None,
) -> RolloutResult:
    """Rollout for given amount of times an env with a policy or model."""

    all_rewards = []
    num_terminated = 0
    num_truncated = 0
    reasons_terminated = defaultdict(int)
    reasons_truncated = defaultdict(int)
    max_steps_reached = 0

    # do not allow rendering on rollout
    previous = env.unwrapped.render_mode
    env.unwrapped.render_mode = None

    print(f"{'ep':>3s} {'steps':>6s} {'reward':>10s} {'per step':>9s}  outcome")

    try:
        for i in range(episodes):
            episode_seed = None if seed is None else seed + i

            result = run_episode(
                env=env,
                manual_policy=manual_policy,
                model=model,
                seed=episode_seed,
                deterministic=deterministic,
                max_steps=max_steps,
            )

            term = result.terminated
            if term:
                num_terminated += 1
                reasons_terminated[result.reason] += 1

            trunc = result.truncated
            if trunc:
                num_truncated += 1
                reasons_truncated[result.reason] += 1

            if not trunc and not term:
                max_steps_reached += 1

            all_rewards.append(result.total_reward)

            per_step = result.total_reward / result.steps if result.steps else 0.0
            outcome = result.reason or ("terminated" if term else "truncated")
            print(
                f"{i:3d} {result.steps:6d} {result.total_reward:10.1f} "
                f"{per_step:9.2f}  {outcome}"
            )
    finally:
        env.unwrapped.render_mode = previous

    return RolloutResult(
        episodes=episodes,
        all_rewards=all_rewards,
        terminated=num_terminated,
        truncated=num_truncated,
        reasons_terminated=reasons_terminated,
        reasons_truncated=reasons_truncated,
        max_steps_reached=max_steps_reached,
    )
