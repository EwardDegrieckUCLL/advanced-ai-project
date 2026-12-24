import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from AReS import Simulator

from src.utils.units import mcgs_to_gamma, mgs_to_mgkgh

DRUG_COLORS = {
    "ppf": "#DCB92C",
    "rftn": "#2c7ac8",
    "nore": "#a31c8a",
}

OUTPUT_COLORS = {
    "bis": "#D67B25",
    "wav": "#774516",
    "map": "#DB0000",
    "hr": "#23AE33",
}


def _results_to_dataframe(results: dict):
    df = pd.DataFrame(results)
    df["Time"] = pd.Series(range(len(df)), index=df.index)
    return df


def _check_events(df, events):
    """Raise a ValueError if an event time falls outside the simulation."""
    t_end = df["Time"].iloc[-1]
    for name, t in events.items():
        if t < 0 or t > t_end:
            raise ValueError(
                f"Time for event '{name}' ({t} s) is outside 0-{t_end:.0f} s."
            )


def _plot_panels(df, panels, figsize, events):
    """Plot one subplot per panel against time, with shared event markers.

    panels: list of (values, ylabel, color, ylim); ylim=(low, high)
        ylim to default max values at 80% height, ylim=(low, None) only puts a min, ylim=None puts min=0.
    """
    events = events or {}
    _check_events(df, events)
    t_min = df["Time"] / 60

    fig, axes = plt.subplots(len(panels), 1, figsize=figsize, sharex=True)
    for ax, (values, label, color, ylim) in zip(axes, panels):
        ax.plot(t_min, values, color=color, lw=2)
        ax.set_ylabel(label)
        low, high = ylim if ylim is not None else (0, None)
        if high is None:
            high = low + (values.max() - low) / 0.8
            if high <= low:
                high = low + 1
        ax.set_ylim(low, high)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="0.9")
        for t in events.values():
            ax.axvline(t / 60, color="0.6", ls="--", lw=1)

    for name, t in events.items():
        axes[0].annotate(
            name,
            xy=(t / 60, 1),
            xycoords=("data", "axes fraction"),
            xytext=(3, 0),
            textcoords="offset points",
            va="top",
            color="0.4",
            fontsize=9,
        )

    axes[-1].set_xlabel("Time (min)")
    fig.tight_layout()
    return fig, axes


def plot_rates(simulator: Simulator, events=None, figsize=(9, 6)):
    """Plot propofol, remifentanil and norepinephrine rates over time.

    simulator: simulator.dataframe (needs Time, u_propo, u_remi, u_nore) and simulator.patient
    events: events: dict of {name: time in s} to mark with a vertical line
    """
    results = simulator.get_patient_input_history()
    df = _results_to_dataframe(results)
    weight = simulator.get_patient_demographics()["weight"]
    panels = [
        (
            mgs_to_mgkgh(df["u_prop"], weight),
            "Propofol\n(mg/kg/h)",
            DRUG_COLORS["ppf"],
            None,
        ),
        (
            mcgs_to_gamma(df["u_remi"], weight),
            "Remifentanil\n(µg/kg/min)",
            DRUG_COLORS["rftn"],
            None,
        ),
        (
            mcgs_to_gamma(df["u_nore"], weight),
            "Norepinephrine\n(µg/kg/min)",
            DRUG_COLORS["nore"],
            None,
        ),
    ]
    return _plot_panels(df, panels, figsize, events)


def plot_outputs(
    simulator: Simulator,
    events=None,
    figsize=(12, 6),
    random_noise: np.random.Generator | None = None,
):
    """Plot BIS, WAV, MAP and HR over time, with the BIS and WAV 40-60 target band, and the minimal MAP line.

    simulator: simulator results (BIS, WAV, MAP, HR)
    events: dict of {name: time in s} to mark with a vertical line
    """
    results = simulator.get_patient_state_history()
    df = _results_to_dataframe(results)
    if random_noise:
        df = df.copy()
        stds = {"BIS": 4, "WAV": 4, "MAP": 2.5, "HR": 1}
        window = 5

        for name, std in stds.items():
            raw_noise = pd.Series(
                random_noise.normal(loc=0, scale=std, size=len(df)), index=df.index
            )
            smooth_noise = raw_noise.rolling(
                window=window, min_periods=1, center=True
            ).mean()
            smooth_noise *= np.sqrt(window)

            df[name] = (df[name] + smooth_noise).clip(lower=0)

    panels = [
        (df["BIS"], "BIS", OUTPUT_COLORS["bis"], (0, 100)),
        (df["WAV"], "WAV", OUTPUT_COLORS["wav"], (0, 100)),
        (df["MAP"], "MAP\n(mmHg)", OUTPUT_COLORS["map"], (40, None)),
        (df["HR"], "HR\n(beats/min)", OUTPUT_COLORS["hr"], (25, None)),
    ]
    fig, axes = _plot_panels(df, panels, figsize, events)
    # BIS and WAV range
    for ax in axes[:2]:
        ax.axhspan(40, 60, color="0.93", zorder=0)
    # MAP minimum
    axes[2].axhline(65, color="0.4", ls="--", lw=1)
    return fig, axes
