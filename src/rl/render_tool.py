import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils import visualisation
from src.utils.units import format_event_time, mcgs_to_gamma, mgs_to_mgkgh

# event messages that repeat often (alarms, drug changes): shown in the text panel,
# but no vertical marker on the plots, otherwise the number of artists explodes
_NO_MARKER_WORDS = ("bolus", "stopped", "above", "below", "too deep", "caveat")


class LiveHumanRenderer:
    """Live x15 matplotlib dashboard reusing src/utils/visualisation.py colors and panel layout."""

    def __init__(
        self,
        speed: float = 15.0,
        max_messages: int = 10,
        min_draw_interval: float = 0.05,
        show_observed: bool = True,
    ):
        # show_observed=True: plot the noisy values the agent sees; False: plot the true values
        self.show_observed = show_observed
        self.speed = max(float(speed), 1e-6)
        self.max_messages = max_messages
        self.min_draw_interval = max(float(min_draw_interval), 0.0)
        self.fig = None
        self.axes = None
        self.event_ax = None
        self._event_text = None
        self._lines = {}
        self._vlines = []
        self._drawn_event_times: set = set()
        self._value_labels = {}
        self._last_sim_time = None
        self._last_draw_wall = 0.0
        self._last_event_sig = None
        self._ended = False
        self._closed = False  # user closed the window: stay closed until reset()
        self._warned = False
        # last seen env + histories, so show_end_status() can draw the final frame itself
        self._env = None
        self._state_history = None
        self._rate_history = None

    def reset(self):
        self._last_sim_time = None
        self._last_draw_wall = 0.0
        self._last_event_sig = None
        self._drawn_event_times.clear()
        self._ended = False
        self._closed = False
        self._env = None
        self._state_history = None
        self._rate_history = None
        self._release_figure()

    def _release_figure(self):
        # close the old window so a new episode does not leave a stale one behind
        if self.fig is not None:
            try:
                plt.close(self.fig)
            except Exception:
                pass
        self.fig = None
        self.axes = None
        self.event_ax = None
        self._event_text = None
        self._lines.clear()
        self._vlines.clear()
        self._value_labels.clear()

    def _figure_alive(self) -> bool:
        if self.fig is None:
            return False
        try:
            return bool(plt.fignum_exists(self.fig.number))
        except Exception:
            return False

    def _init_figure(self):
        plt.ion()
        # tall figure + generous bottom row so 10 stacked event messages fit cleanly
        self.fig = plt.figure(figsize=(12, 12.5))
        gs = self.fig.add_gridspec(
            8,
            1,
            height_ratios=[1.0, 1.0, 1.0, 1.0, 0.85, 0.85, 0.85, 3.6],
            hspace=0.35,
        )

        # reuse palette from visualisation.py as the single source of truth
        out_colors = visualisation.OUTPUT_COLORS
        drug_colors = visualisation.DRUG_COLORS

        specs = [
            # last tuple is y-axis scale, see visualisation.py
            ("bis", "BIS", out_colors["bis"], (0, 100)),
            ("wav", "WAV", out_colors["wav"], (0, 100)),
            ("map", "MAP\n(mmHg)", out_colors["map"], (40, 160)),
            ("hr", "HR\n(bpm)", out_colors["hr"], (25, 190)),
            ("ppf", "Propofol\n(mg/kg/h)", drug_colors["ppf"], (0, None)),
            ("rftn", "Remifentanil\n(µg/kg/min)", drug_colors["rftn"], (0, None)),
            ("nore", "Norepinephrine\n(µg/kg/min)", drug_colors["nore"], (0, None)),
        ]

        # cfr. visualisation.py
        self.axes = []
        share_ax = None
        for key, ylabel, color, ylim in specs:
            ax = self.fig.add_subplot(gs[len(self.axes), 0], sharex=share_ax)
            if share_ax is None:
                share_ax = ax
            (line,) = ax.plot([], [], color=color, lw=2)
            self._lines[key] = line
            ax.set_ylabel(ylabel)
            low, high = ylim
            ax.set_ylim(low, 1.0 if high is None else high)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="0.9")
            label = ax.text(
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
            self._value_labels[key] = label
            if key in ("bis", "wav"):
                ax.axhspan(40, 60, color="0.93", zorder=0)
            elif key == "map":
                ax.axhline(65, color="0.4", ls="--", lw=1)
            self.axes.append(ax)

        # x tick labels only on the bottom panel
        for ax in self.axes[:-1]:
            ax.tick_params(labelbottom=False)
        self.axes[-1].set_xlabel("Time (min)")

        # bottom refreshing panel sized for up to 10 stacked messages
        self.event_ax = self.fig.add_subplot(gs[7, 0])
        self.event_ax.axis("off")
        self._event_text = self.event_ax.text(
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

    @staticmethod
    def _history_df(
        sim, getter_name: str, fallback_rows: list[dict], t_end: float, t_s: float
    ) -> pd.DataFrame:
        """History from the simulator, with a time axis in seconds that ends at env.time.

        The simulator history can be sampled finer than the control step (e.g. every second),
        so its row index says nothing about time. If it has no usable 'Time' column,
        the rows are spread evenly from 0 to the env clock instead.
        """
        df = pd.DataFrame()
        getter = getattr(sim, getter_name, None)
        if callable(getter):
            try:
                data = getter()
            except Exception:
                data = None
            if data is not None:
                cand = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
                if not cand.empty:
                    df = cand.copy()

        if df.empty:
            return pd.DataFrame(fallback_rows) if fallback_rows else pd.DataFrame()

        time_ok = False
        if "Time" in df.columns:
            last = pd.to_numeric(df["Time"], errors="coerce").iloc[-1]
            # trust the column only if it agrees with the env clock
            time_ok = bool(np.isfinite(last) and abs(last - t_end) <= 2 * t_s)
        if not time_ok:
            df["Time"] = np.linspace(0.0, float(t_end), len(df))
        return df

    @staticmethod
    def _maybe_update_ylim(
        ax, low: float, target_high: float, floor: float, cap: float, margin=0.15
    ):
        if not np.isfinite(target_high):
            return
        # boluses are clipped at the top instead of flattening the normal-rate trace
        target_high = min(max(target_high, floor), cap)
        cur_low, cur_high = ax.get_ylim()
        if (
            cur_low != low
            or target_high > cur_high * (1.0 + margin)
            or target_high < cur_high * 0.65
        ):
            ax.set_ylim(low, target_high)

    def _set_label(self, key: str, ax, x: float, y: float, text: str):
        # keep the value label inside the axis range, also when the line is clipped
        low, high = ax.get_ylim()
        y = min(max(y, low), high)
        self._value_labels[key].set_position((x, y))
        self._value_labels[key].set_text(text)

    def _pace(self, delay: float):
        if delay <= 0:
            return
        if self._figure_alive():
            try:
                # keeps the window responsive while waiting
                self.fig.canvas.start_event_loop(delay)
                return
            except Exception:
                pass
        time.sleep(delay)

    def _safe_flush(self, now_wall: float | None = None, blocking: bool = False):
        if not self._figure_alive():
            return
        try:
            if blocking:
                self.fig.canvas.draw()
                self.fig.canvas.flush_events()
                plt.show(block=True)
            else:
                self.fig.canvas.draw_idle()
                self.fig.canvas.flush_events()
                if now_wall is not None:
                    self._last_draw_wall = now_wall
        except Exception as exc:
            # report once, do not spam every frame
            if not self._warned:
                print(f"[LiveHumanRenderer] draw failed: {exc!r}")
                self._warned = True

    def _draw(self, env):
        """Fill the figure with the current state of env (no pacing, no throttling, no flush)."""
        out_df = self._history_df(
            env.sim,
            "get_patient_state_history",
            self._state_history,
            env.time,
            env.t_s,
        )
        in_df = self._history_df(
            env.sim,
            "get_patient_input_history",
            self._rate_history,
            env.time,
            env.t_s,
        )
        weight = env.patient_data[1] if env.patient_data is not None else 75.0

        # show what the agent sees instead of the true values (needs the *_obs columns
        # that the env logs; without them the true values are shown)
        if self.show_observed and self._state_history:
            obs = pd.DataFrame(self._state_history)
            if {"Time", "BIS_obs", "WAV_obs", "MAP_obs", "HR_obs"} <= set(obs.columns):
                out_df = pd.DataFrame(
                    {
                        "Time": obs["Time"],
                        "BIS": obs["BIS_obs"],
                        "WAV": obs["WAV_obs"],
                        "MAP": obs["MAP_obs"],
                        "HR": obs["HR_obs"],
                    }
                )

        if not out_df.empty and "Time" in out_df:
            t_min = np.asarray(out_df["Time"], dtype=float) / 60.0
            for idx, (key, col) in enumerate(
                [("bis", "BIS"), ("wav", "WAV"), ("map", "MAP"), ("hr", "HR")]
            ):
                if col in out_df:
                    vals = np.asarray(out_df[col], dtype=float)
                    n = min(len(t_min), len(vals))
                    if n:
                        t_sub, v_sub = t_min[:n], vals[:n]
                        self._lines[key].set_data(t_sub, v_sub)
                        if np.isfinite(t_sub[-1]) and np.isfinite(v_sub[-1]):
                            self._set_label(
                                key,
                                self.axes[idx],
                                float(t_sub[-1]),
                                float(v_sub[-1]),
                                f" {v_sub[-1]:.0f}",
                            )
            if "MAP" in out_df:
                map_vals = np.asarray(out_df["MAP"], dtype=float)
                if map_vals.size and np.isfinite(map_vals).any():
                    top = max(120.0, float(np.nanmax(map_vals)) * 1.1)
                    self._maybe_update_ylim(self.axes[2], 40.0, top, 120.0, 220.0)
            if "HR" in out_df:
                hr_vals = np.asarray(out_df["HR"], dtype=float)
                if hr_vals.size and np.isfinite(hr_vals).any():
                    top = max(140.0, float(np.nanmax(hr_vals)) * 1.1)
                    self._maybe_update_ylim(self.axes[3], 25.0, top, 140.0, 220.0)

        if not in_df.empty and "Time" in in_df:
            t_min = np.asarray(in_df["Time"], dtype=float) / 60.0
            # (key, column, converter, standard-rate threshold used to scale the axis)
            conversions = [
                (
                    "ppf",
                    "u_prop",
                    mgs_to_mgkgh,
                    getattr(env, "ppf_mgkgh_treshold", 15.0),
                ),
                (
                    "rftn",
                    "u_remi",
                    mcgs_to_gamma,
                    getattr(env, "rftn_gamma_treshold", 0.3),
                ),
                (
                    "nore",
                    "u_nore",
                    mcgs_to_gamma,
                    getattr(env, "nore_gamma_max", 0.3),
                ),
            ]
            for ax_idx, (key, col, fn, thr) in enumerate(conversions, start=4):
                if col in in_df:
                    vals = np.asarray(fn(in_df[col], weight), dtype=float)
                    n = min(len(t_min), len(vals))
                    if n:
                        t_sub, v_sub = t_min[:n], vals[:n]
                        self._lines[key].set_data(t_sub, v_sub)
                        ax = self.axes[ax_idx]
                        if np.isfinite(v_sub).any():
                            self._maybe_update_ylim(
                                ax,
                                0.0,
                                float(np.nanmax(v_sub)) / 0.8,
                                floor=1.2 * thr,
                                cap=2.0 * thr,
                            )
                        if np.isfinite(t_sub[-1]) and np.isfinite(v_sub[-1]):
                            fmt = ".2f" if key == "ppf" else ".3f"
                            self._set_label(
                                key,
                                ax,
                                float(t_sub[-1]),
                                float(v_sub[-1]),
                                f" {v_sub[-1]:{fmt}}",
                            )

        # draw new event markers incrementally (only for non-repeating events)
        for t in sorted(env.events):
            if t <= env.time and t not in self._drawn_event_times:
                self._drawn_event_times.add(t)
                if all(
                    not any(w in msg.lower() for w in _NO_MARKER_WORDS)
                    for msg in env.events[t]
                ):
                    for ax in self.axes:
                        self._vlines.append(
                            ax.axvline(t / 60.0, color="0.6", ls="--", lw=1)
                        )

        if not out_df.empty and "Time" in out_df and len(out_df["Time"]) > 1:
            last_t = float(np.asarray(out_df["Time"], dtype=float)[-1]) / 60.0
            if np.isfinite(last_t):
                self.axes[-1].set_xlim(0, max(0.5, last_t))

        # refresh bottom panel with latest events (terminal style, no telemetry)
        recent_events: list[tuple] = []
        for t in sorted(env.events):
            if t > env.time:
                continue
            for msg in env.events[t]:
                recent_events.append((t, msg.lower().rstrip("!")))

        shown = recent_events[-self.max_messages :]
        event_sig = tuple(shown)
        if event_sig != self._last_event_sig and self._event_text is not None:
            if not shown:
                body = "  (no events yet)"
            else:
                body = "\n".join(f"  {format_event_time(t)}: {msg}" for t, msg in shown)
            self._event_text.set_text(body)
            self._last_event_sig = event_sig

    def show_end_status(self, reason: str, phase: str | None = None):
        if self._ended or self._closed or not self._figure_alive():
            return

        # draw the final state first: env.step() calls this before the last env.render(),
        # so without this the last frame and the event that ended the episode are missing
        if self._env is not None and self._env.sim is not None:
            self._draw(self._env)

        self._ended = True
        if self._event_text is not None:
            current = self._event_text.get_text()
            tag = (
                f"  [ENDED: {reason}]"
                if phase is None
                else f"  [ENDED ({phase}): {reason}]"
            )
            self._event_text.set_text(f"{current}\n{tag}")
            self._event_text.set_bbox(
                {
                    "boxstyle": "round,pad=0.45",
                    "facecolor": "#fdecea",
                    "edgecolor": "#d93025",
                }
            )
        self._safe_flush(blocking=True)
        # blocking show returns when the user closes the window
        if not self._figure_alive():
            self._closed = True

    def update(
        self,
        env,
        state_history: list[dict],
        rate_history: list[dict],
        force: bool = False,
    ):
        """Redraw the dashboard. force=True skips the draw-rate limit."""
        if env.sim is None or self._ended or self._closed:
            return

        self._env = env
        self._state_history = state_history
        self._rate_history = rate_history

        if self.fig is None:
            self._init_figure()
        if not self._figure_alive():
            # user closed the window: stay closed until the next reset()
            self._closed = True
            self._release_figure()
            return

        # pace wall time to simulate ~x speed
        if self._last_sim_time is not None and env.time > self._last_sim_time:
            self._pace((env.time - self._last_sim_time) / self.speed)
        self._last_sim_time = env.time

        now_wall = time.monotonic()
        if not force and now_wall - self._last_draw_wall < self.min_draw_interval:
            return

        self._draw(env)
        self._safe_flush(now_wall=now_wall, blocking=False)
