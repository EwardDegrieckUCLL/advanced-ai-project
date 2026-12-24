import matplotlib.pyplot as plt

from src.utils.units import mcgs_to_gamma, mgs_to_mgkgh

DRUG_COLORS = {
    "ppf": "#DCB92C",
    "rftn": "#2c7ac8",
    "nore": "#a31c8a",
}

OUTPUT_COLORS = {
    "bis": "#D67B25",
    "map": "#DB0000",
    "hr": "#23AE33",
    "tol": "#3B3B3B",
}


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


def plot_rates(simulator, figsize=(9, 6), events=None):
    """Plot propofol, remifentanil and norepinephrine rates over time.

    simulator: simulator.dataframe (needs Time, u_propo, u_remi, u_nore) and simulator.patient
    events: events: dict of {name: time in s} to mark with a vertical line
    """
    df = simulator.dataframe
    weight = simulator.patient.weight
    panels = [
        (
            mgs_to_mgkgh(df["u_propo"], weight),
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


def plot_outputs(simulator, figsize=(9, 6), events=None):
    """Plot BIS, MAP, HR and TL over time, with the BIS 40-60 target band, and the minimal MAP line.

    simulator: simulator.dataframe (needs Time, BIS, MAP, HR) and simulator.patient
    events: dict of {name: time in s} to mark with a vertical line
    """
    df = simulator.dataframe
    panels = [
        (df["BIS"], "BIS", OUTPUT_COLORS["bis"], (0, 100)),
        (df["MAP"], "MAP\n(mmHg)", OUTPUT_COLORS["map"], (40, None)),
        (df["HR"], "HR\n(beats/min)", OUTPUT_COLORS["hr"], (25, None)),
        (df["TOL"], "TOL", OUTPUT_COLORS["tol"], (0, 1)),
    ]
    fig, axes = _plot_panels(df, panels, figsize, events)
    # BIS range
    axes[0].axhspan(40, 60, color="0.93", zorder=0)
    # MAP minimum
    axes[1].axhline(65, color="0.4", ls="--", lw=1)
    return fig, axes
