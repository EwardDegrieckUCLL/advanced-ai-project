import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import clear_output, display

from src.utils import visualisation
from src.utils.units import format_event_time, mcgs_to_gamma, mgs_to_mgkgh

# frequent events (alarms, drug changes): listed in the text panel, but no vertical
# marker on the plots, otherwise the number of lines explodes
_NO_MARKER_WORDS = ("bolus", "stopped", "above", "below", "too deep", "caveat")
_PHASE_WORDS = ("intubation", "incision 1", "surgery done")

# get visual of the target areas
_TARGET_BANDS = {"bis": (40, 60), "wav": (40, 60), "map": (65, 90), "hr": (50, 95)}

# (key, y-label, color, y-limits); None as upper limit = scaled to the data
_OUTPUT_PANELS = [
    ("bis", "BIS", visualisation.OUTPUT_COLORS["bis"], (0, 100)),
    ("wav", "WAV", visualisation.OUTPUT_COLORS["wav"], (0, 100)),
    ("map", "MAP\n(mmHg)", visualisation.OUTPUT_COLORS["map"], (40, 160)),
    ("hr", "HR\n(bpm)", visualisation.OUTPUT_COLORS["hr"], (25, 190)),
]
_DRUG_PANELS = [
    ("ppf", "Propofol\n(mg/kg/h)", visualisation.DRUG_COLORS["ppf"], (0, None)),
    ("rftn", "Remifentanil\n(µg/kg/min)", visualisation.DRUG_COLORS["rftn"], (0, None)),
    (
        "nore",
        "Norepinephrine\n(µg/kg/min)",
        visualisation.DRUG_COLORS["nore"],
        (0, None),
    ),
]
# output key -> simulator column; MAP and HR axes grow with the data (low, floor, cap)
_OUTPUT_COLS = {"bis": "BIS", "wav": "WAV", "map": "MAP", "hr": "HR"}
_OUTPUT_GROW = {"map": (40.0, 120.0, 220.0), "hr": (25.0, 140.0, 220.0)}
# drug key -> (simulator column, unit converter, env attribute with normal max, default)
_DRUG_COLS = {
    "ppf": ("u_prop", mgs_to_mgkgh, "ppf_mgkgh_treshold", 15.0),
    "rftn": ("u_remi", mcgs_to_gamma, "rftn_gamma_treshold", 0.3),
    "nore": ("u_nore", mcgs_to_gamma, "nore_gamma_max", 0.3),
}


class LiveHumanRenderer:
    """Live dashboard of an episode in a Jupyter notebook, played at `speed` x real time.

    Each frame replaces the previous one in the cell output (works with %matplotlib inline).
    show_observed=True: plot the noisy values the agent sees; False: the true values.
    """

    def __init__(
        self,
        speed: float = 15.0,
        max_messages: int = 10,
        min_draw_interval: float = 0.05,
        show_observed: bool = True,
    ):
        self.speed = max(float(speed), 1e-6)
        self.max_messages = max_messages
        self.min_draw_interval = max(
            float(min_draw_interval), 0.0
        )  # seconds between redraws
        self.show_observed = show_observed
        self._warned = False
        self.fig = None
        self.reset()

    # ---------- episode lifecycle ----------

    def reset(self):
        """Forget the previous episode and close its figure."""
        if self.fig is not None:
            plt.close(self.fig)
        self.fig = None
        self.axes = {}  # key -> axis
        self._lines = {}
        self._labels = {}  # value text at the end of each line
        self._event_text = None
        self._drawn_event_times = set()
        self._last_event_sig = None
        self._last_sim_time = None
        self._last_draw_wall = 0.0
        self._ended = False
        self._env = None

    def update(self, env):
        """Redraw with the current env state (at most once per min_draw_interval)."""
        if env.sim is None or self._ended:
            return
        self._env = env

        if self.fig is None:
            self._init_figure()

        # wait so that sim time runs at `speed` x wall time
        if self._last_sim_time is not None and env.time > self._last_sim_time:
            self._pace((env.time - self._last_sim_time) / self.speed)
        self._last_sim_time = env.time

        now = time.monotonic()
        if now - self._last_draw_wall >= self.min_draw_interval:
            self._draw(env)
            self._flush()
            self._last_draw_wall = now

    def show_end_status(self, reason: str, phase: str | None = None):
        """Draw the final frame with an ENDED tag."""
        if self._ended or self.fig is None:
            return
        # env.step() calls this before its last render(), so draw the final state here
        if self._env is not None and self._env.sim is not None:
            self._draw(self._env)
        self._ended = True

        tag = (
            f"  [ENDED: {reason}]"
            if phase is None
            else f"  [ENDED ({phase}): {reason}]"
        )
        self._event_text.set_text(f"{self._event_text.get_text()}\n{tag}")
        self._event_text.set_bbox(
            {
                "boxstyle": "round,pad=0.45",
                "facecolor": "#fdecea",
                "edgecolor": "#d93025",
            }
        )
        self._flush()

    # ---------- figure ----------

    def _init_figure(self):
        self.fig = plt.figure(figsize=(12, 12.5))
        plt.close(self.fig)  # avoid inline also showing a copy at the end of the cell

        # 7 signal panels + a tall text panel for the event messages
        gs = self.fig.add_gridspec(
            8, 1, height_ratios=[1, 1, 1, 1, 0.85, 0.85, 0.85, 3.6], hspace=0.35
        )
        first_ax = None
        for row, (key, ylabel, color, (low, high)) in enumerate(
            _OUTPUT_PANELS + _DRUG_PANELS
        ):
            ax = self.fig.add_subplot(gs[row, 0], sharex=first_ax)
            first_ax = first_ax or ax
            self._lines[key] = ax.plot([], [], color=color, lw=2)[0]
            self._labels[key] = ax.text(
                0,
                0,
                "",
                color=color,
                fontsize=8.5,
                fontweight="bold",
                va="center",
                ha="left",
                clip_on=False,
            )
            ax.set_ylabel(ylabel)
            ax.set_ylim(low, 1.0 if high is None else high)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="0.9")
            ax.tick_params(labelbottom=False)
            if key in _TARGET_BANDS:
                ax.axhspan(*_TARGET_BANDS[key], color="0.93", zorder=0)  # target range
            self.axes[key] = ax
        ax.tick_params(labelbottom=True)  # time labels on the bottom panel only
        ax.set_xlabel("Time (min)")

        event_ax = self.fig.add_subplot(gs[7, 0])
        event_ax.axis("off")
        self._event_text = event_ax.text(
            0.0,
            0.98,
            "  (no events yet)",
            va="top",
            ha="left",
            family="monospace",
            fontsize=9,
            linespacing=1.35,
            bbox={
                "boxstyle": "round,pad=0.45",
                "facecolor": "#f6f6f6",
                "edgecolor": "#cccccc",
            },
        )
        self.fig.subplots_adjust(left=0.12, right=0.90, top=0.97, bottom=0.04)

    def _pace(self, delay: float):
        if delay > 0:
            time.sleep(delay)

    def _flush(self):
        """Show the current figure in the cell output, replacing the previous frame."""
        try:
            clear_output(wait=True)  # wait=True: clear only when the new frame arrives
            display(self.fig)
        except Exception as exc:
            if not self._warned:  # report once, not every frame
                print(f"[LiveHumanRenderer] draw failed: {exc!r}")
                self._warned = True

    # ---------- drawing ----------

    @staticmethod
    def _history_df(sim, getter_name, fallback_rows, t_end, t_s) -> pd.DataFrame:
        """Simulator history with a 'Time' column in seconds that ends at env.time.

        The history can be sampled finer than the control step, so if its 'Time'
        column is missing or disagrees with the env clock, rows are spread evenly.
        """
        getter = getattr(sim, getter_name, None)
        data: Any = None  # Any: the simulator getter has no type hints
        try:
            data = getter() if callable(getter) else None
        except Exception:
            data = None
        df = pd.DataFrame(data) if data is not None else pd.DataFrame()
        if df.empty:
            return pd.DataFrame(fallback_rows or [])

        last = (
            pd.to_numeric(df["Time"], errors="coerce").iloc[-1]
            if "Time" in df
            else np.nan
        )
        if not (np.isfinite(last) and abs(last - t_end) <= 2 * t_s):
            df["Time"] = np.linspace(0.0, float(t_end), len(df))
        return df

    @staticmethod
    def _grow_ylim(ax, low, target_high, floor, cap, margin=0.15):
        """Rescale the y-axis only on a clear change, clipped to [floor, cap] (boluses get cut off)."""
        if not np.isfinite(target_high):
            return
        target_high = min(max(target_high, floor), cap)
        cur_low, cur_high = ax.get_ylim()
        if cur_low != low or not (
            0.65 * cur_high <= target_high <= (1 + margin) * cur_high
        ):
            ax.set_ylim(low, target_high)

    def _plot_line(self, key, t_min, values, fmt):
        """Set a line's data and put its latest value at the end of the line."""
        n = min(len(t_min), len(values))
        if not n:
            return
        self._lines[key].set_data(t_min[:n], values[:n])
        t, v = t_min[n - 1], values[n - 1]
        if np.isfinite(t) and np.isfinite(v):
            low, high = self.axes[key].get_ylim()
            self._labels[key].set_position((t, min(max(v, low), high)))
            self._labels[key].set_text(f" {v:{fmt}}")

    def _draw(self, env):
        """Fill the figure with the current env state (no pacing, no flush)."""
        out_df = self._history_df(
            env.sim, "get_patient_state_history", env._state_history, env.time, env.t_s
        )
        in_df = self._history_df(
            env.sim, "get_patient_input_history", env._rate_history, env.time, env.t_s
        )
        weight = env.patient_data[1] if env.patient_data is not None else 75.0

        # observed (noisy) values, if the env logged the *_obs columns
        if self.show_observed and env._state_history:
            obs = pd.DataFrame(env._state_history)
            obs_cols = {f"{c}_obs": c for c in _OUTPUT_COLS.values()}
            if {"Time", *obs_cols} <= set(obs.columns):
                out_df = obs[["Time", *obs_cols]].rename(columns=obs_cols)

        if "Time" in out_df:
            t_min = out_df["Time"].to_numpy(dtype=float) / 60.0
            for key, col in _OUTPUT_COLS.items():
                if col not in out_df:
                    continue
                vals = out_df[col].to_numpy(dtype=float)
                if key in _OUTPUT_GROW and np.isfinite(vals).any():
                    low, floor, cap = _OUTPUT_GROW[key]
                    self._grow_ylim(
                        self.axes[key], low, np.nanmax(vals) * 1.1, floor, cap
                    )
                self._plot_line(key, t_min, vals, ".0f")
            if len(t_min) > 1 and np.isfinite(t_min[-1]):
                self.axes["bis"].set_xlim(
                    0, max(0.5, t_min[-1])
                )  # shared by all panels

        if "Time" in in_df:
            t_min = in_df["Time"].to_numpy(dtype=float) / 60.0
            for key, (col, convert, attr, default) in _DRUG_COLS.items():
                if col not in in_df:
                    continue
                vals = np.asarray(convert(in_df[col], weight), dtype=float)
                if np.isfinite(vals).any():
                    normal_max = getattr(env, attr, default)
                    self._grow_ylim(
                        self.axes[key],
                        0.0,
                        np.nanmax(vals) / 0.8,
                        floor=1.2 * normal_max,
                        cap=2.0 * normal_max,
                    )
                self._plot_line(key, t_min, vals, ".2f" if key == "ppf" else ".3f")

        # events so far: vertical markers (rare events only) and the text panel
        recent = []
        for t in sorted(env.events):
            if t > env.time:
                continue
            msgs = env.events[t]
            recent += [(t, m) for m in msgs]  # original message text
            if t not in self._drawn_event_times:
                self._drawn_event_times.add(t)
                low = [m.lower() for m in msgs]
                is_phase = any(w in m for m in low for w in _PHASE_WORDS)
                if is_phase:
                    style = {"color": "black", "ls": "-", "lw": 1.5}
                elif not any(w in m for m in low for w in _NO_MARKER_WORDS):
                    style = {"color": "0.6", "ls": "--", "lw": 1}
                else:
                    style = None
                if style:
                    for ax in self.axes.values():
                        ax.axvline(t / 60.0, **style)

        shown = tuple(recent[-self.max_messages :])
        if shown != self._last_event_sig:
            body = "\n".join(f"  {format_event_time(t)}: {m}" for t, m in shown)
            self._event_text.set_text(body or "  (no events yet)")
            self._last_event_sig = shown
