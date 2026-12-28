import numpy as np
from gymnasium.utils.env_checker import check_env

from src.rl.env import AReSEnv


def test_gymnasium():
    print("=== Gymnasium check ===")
    env = AReSEnv(render_mode=None, output_noise=True)
    check_env(env, skip_render_check=True)
    env.close()
    print("PASS\n")


def test_determinism_and_noise():
    print("=== Determinism and noise ===")

    # Determinism
    env1 = AReSEnv(output_noise=False)
    env2 = AReSEnv(output_noise=False)

    obs1, _ = env1.reset(seed=123)
    obs2, _ = env2.reset(seed=123)

    for key in obs1:
        assert np.allclose(obs1[key], obs2[key]), f"Mismatch: {key}"

    # Noise
    env3 = AReSEnv(output_noise=True)
    env3.reset(seed=123)

    action = np.array([0.2, 0.2, 0.0], dtype=np.float32)

    next1, *_ = env1.step(action)
    next2, *_ = env3.step(action)

    assert not np.array_equal(next1["patient_current"], next2["patient_current"]), (
        "Noise did not affect patient_current"
    )

    for obs in (obs1, next2):
        assert np.all((obs["warning_values"] >= -1) & (obs["warning_values"] <= 1))

    for env in (env1, env2, env3):
        env.close()

    print("PASS\n")


def run_rollout(
    name,
    policy,
    surgery_duration=15 * 60,
    render_mode=None,
    render_observed=True,
    seed=42,
    max_steps=400,
):
    print(f"=== {name} ===")

    env = AReSEnv(
        render_mode=render_mode,
        surgery_duration=surgery_duration,
        output_noise=True,
        render_observed=render_observed,
    )
    obs, info = env.reset(seed=seed)
    total_reward = 0

    for step in range(max_steps):
        action = np.asarray(policy(obs, info), dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)

        assert np.isfinite(reward)
        assert all(np.all(np.isfinite(v)) for v in obs.values())

        total_reward += reward

        if render_mode:
            env.render()

        if terminated or truncated:
            break

    print(
        f"Steps: {step + 1} | "
        f"Time: {env.time}s | "
        f"Phase: {info.get('phase')} | "
        f"Reward: {total_reward:.2f} | "
        f"Reason: {info.get('termination_reason', 'step cap reached')}"
    )

    env.close()
    print()


def moderate_policy(obs, info):
    # stop infusion at emergence
    return [0.012, 0.05, 0.1] if info["phase"] != "emergence" else [0, 0, 0]


def zero_policy(obs, info):
    return [0, 0, 0]


if __name__ == "__main__":
    test_gymnasium()
    test_determinism_and_noise()

    # Zero-dose test (short on purpose: 10 steps = 100 s)
    run_rollout("Zero doses", policy=zero_policy, render_mode="terminal", max_steps=20)

    # Moderate infusion test, full episode
    run_rollout(
        "Moderate infusion",
        policy=moderate_policy,
    )

    # Random policy test, full episode
    rng = np.random.default_rng(0)
    run_rollout("Random actions", lambda obs, info: rng.uniform(0, 1, size=3), seed=7)

    run_rollout(
        "Random actions (short example)",
        lambda obs, info: rng.uniform(0, 1, size=3),
        seed=7,
        max_steps=5,
        render_mode="terminal",
    )

    # Live dashboard
    # run_rollout(
    #     "Live dashboard",
    #     moderate_policy,
    #     render_mode="human",
    #     max_steps=430,
    # )
