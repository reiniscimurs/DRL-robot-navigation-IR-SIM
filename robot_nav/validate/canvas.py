"""Matplotlib interface: draw robot paths, then watch the policy follow them.

Two modes share one window. In draw mode every stroke adds a robot. In run
mode the policy drives all robots live until the user exits the run.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.widgets import Button

from robot_nav.SIM_ENV.trajectory import SplineTrajectory
from robot_nav.validate.runner import Run, Status, World, path_from_stroke, random_paths

PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3",
           "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD"]
INK, MUTED, FAINT, PAPER = "#1F2328", "#6E7781", "#D0D7DE", "#FAFBFC"
FRAME_MS = 33          # ~30 frames per second; one 0.3 s sim step per frame.
HEADING_LENGTH = 1.2   # Metres; robots are drawn at a readable fixed size.
DELETE_RADIUS = 1.5    # Metres from a path for a right-click to remove it.

DRAW_HINT = ("drag  add robot    right-click  remove    z  undo    "
             "c  clear    r  random    enter  run")
RUN_HINT = "esc  exit run"


def color(index):
    return PALETTE[index % len(PALETTE)]


class Validator:
    def __init__(self, actor, world: World, model_name, device="cpu",
                 random_count=None, seed=None):
        self.actor, self.world, self.device = actor, world, device
        self.random_count = random_count or world.trained_robots
        self.rng = np.random.default_rng(seed)
        self.paths: list[np.ndarray] = []   # Waypoints, one path per robot.
        self.run: Run | None = None
        self.stroke: list[tuple[float, float]] | None = None
        self.last_summary = None

        _quiet_default_keys()
        self.fig = plt.figure(figsize=(14, 7.4), facecolor="white")
        self.fig.canvas.manager.set_window_title("Line validator")
        self.ax = self.fig.add_axes((0.035, 0.1, 0.93, 0.78))
        self._style_axes()

        self.fig.text(0.035, 0.94, "Line validator", fontsize=15, weight="bold", color=INK)
        self.fig.text(0.035, 0.905, model_name, fontsize=9.5, color=MUTED)
        self.status_text = self.fig.text(0.965, 0.935, "", fontsize=11, color=INK, ha="right")
        self.detail_text = self.fig.text(0.965, 0.905, "", fontsize=9.5, color=MUTED, ha="right")
        self.hint_text = self.fig.text(0.035, 0.035, "", fontsize=9, color=MUTED,
                                       family="monospace")

        self.run_button = self._button((0.885, 0.022, 0.08, 0.045), "Run  ▶",
                                       INK, "#3A4148", "white", self.start_run)
        self.clear_button = self._button((0.80, 0.022, 0.075, 0.045), "Clear",
                                         "white", "#F3F4F6", INK, self.clear)
        self.exit_button = self._button((0.905, 0.022, 0.06, 0.045), "exit",
                                        "white", "#F3F4F6", MUTED, self.stop_run)

        self.path_artists = []          # Per robot: (line, start, end).
        self.preview, = self.ax.plot([], [], color=INK, lw=1.5, alpha=0.5, zorder=6)
        self.trails = []
        self.links = LineCollection([], zorder=3, capstyle="round")
        self.headings = LineCollection([], colors=INK, linewidths=1.6, zorder=6)
        self.robots = self.ax.scatter([], [], s=110, zorder=7, linewidths=1.6)
        self.crashes = self.ax.scatter([], [], s=70, marker="x", color=INK,
                                       linewidths=2.2, zorder=8)
        for artist in (self.links, self.headings):
            self.ax.add_collection(artist)

        self.timer = self.fig.canvas.new_timer(interval=FRAME_MS)
        self.timer.add_callback(self._tick)
        canvas = self.fig.canvas
        canvas.mpl_connect("button_press_event", self._press)
        canvas.mpl_connect("motion_notify_event", self._motion)
        canvas.mpl_connect("button_release_event", self._release)
        canvas.mpl_connect("key_press_event", self._key)
        canvas.mpl_connect("close_event", lambda _: self.stop_run())
        if random_count:
            self.randomize()
        self._enter_draw_mode()

    # ---------------------------------------------------------------- layout
    def _style_axes(self):
        ax = self.ax
        ax.set_facecolor(PAPER)
        ax.set_xlim(*self.world.x_range)
        ax.set_ylim(*self.world.y_range)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks(np.arange(self.world.x_range[0], self.world.x_range[1] + 1, 5))
        ax.set_yticks(np.arange(self.world.y_range[0], self.world.y_range[1] + 1, 5))
        ax.grid(color=FAINT, linewidth=0.6, alpha=0.7)
        ax.tick_params(colors=MUTED, labelsize=8, length=0)
        for spine in ax.spines.values():
            spine.set_color(FAINT)
        ax.set_axisbelow(True)

    def _button(self, rect, label, face, hover, text_color, callback):
        ax = self.fig.add_axes(rect)
        button = Button(ax, label, color=face, hovercolor=hover)
        button.label.set_color(text_color)
        button.label.set_fontsize(10)
        for spine in ax.spines.values():
            spine.set_color(FAINT)
        button.on_clicked(lambda _: callback())
        return button

    @staticmethod
    def _show(button, visible):
        button.ax.set_visible(visible)
        button.set_active(visible)

    # ------------------------------------------------------------- draw mode
    def _enter_draw_mode(self):
        self._show(self.run_button, True)
        self._show(self.clear_button, True)
        self._show(self.exit_button, False)
        self.hint_text.set_text(DRAW_HINT)
        for line, start, end in self.path_artists:
            line.set_alpha(1.0)
            line.set_linewidth(2.2)
            start.set_visible(True)
            end.set_visible(True)
        for artist in (self.links, self.headings):
            artist.set_segments([])
        self.robots.set_offsets(np.empty((0, 2)))
        self.crashes.set_offsets(np.empty((0, 2)))
        for trail in self.trails:
            trail.remove()
        self.trails = []
        self._update_draw_status()
        self.fig.canvas.draw_idle()

    def _update_draw_status(self, message=None):
        n = len(self.paths)
        if message:
            self.status_text.set_text(message)
        elif n == 0:
            self.status_text.set_text("Draw a path to add a robot")
        else:
            self.status_text.set_text(f"{n} robot{'s' * (n != 1)}")
        details = []
        if n > self.world.trained_robots:
            details.append(f"trained with {self.world.trained_robots}")
        if self.last_summary is not None:
            s = self.last_summary
            details.append(f"last run: {s.finished}/{len(s.robots)} finished, "
                           f"{s.collisions} collided, mean error {s.mean_error:.2f} m, "
                           f"{s.time:.0f} s")
        self.detail_text.set_text("   ·   ".join(details))

    def add_path(self, waypoints):
        index = len(self.paths)
        samples = SplineTrajectory(waypoints).sample_points()
        line, = self.ax.plot(*samples.T, color=color(index), lw=2.2,
                             solid_capstyle="round", zorder=4)
        start = self.ax.scatter(*samples[0], s=46, color=color(index), zorder=5)
        end = self.ax.scatter(*samples[-1], s=46, facecolor="white",
                              edgecolor=color(index), linewidths=1.8, zorder=5)
        self.paths.append(np.asarray(waypoints))
        self.path_artists.append((line, start, end))

    def remove_path(self, index):
        for artist in self.path_artists.pop(index):
            artist.remove()
        self.paths.pop(index)
        for i, (line, start, end) in enumerate(self.path_artists):  # Keep colours ordered.
            line.set_color(color(i))
            start.set_color(color(i))
            end.set_edgecolor(color(i))
        self._update_draw_status()
        self.fig.canvas.draw_idle()

    def clear(self):
        if self.run is not None:
            return
        while self.paths:
            self.remove_path(len(self.paths) - 1)

    def randomize(self):
        """Replace the scene with random curves, keeping the current robot count."""
        if self.run is not None:
            return
        count = len(self.paths) or self.random_count
        self.clear()
        for waypoints in random_paths(self.world, count, self.rng):
            self.add_path(waypoints)
        self._update_draw_status()
        self.fig.canvas.draw_idle()

    def _press(self, event):
        if self.run is not None or event.inaxes is not self.ax or event.xdata is None:
            return
        if event.button == 1:
            self.stroke = [self.world.clip((event.xdata, event.ydata))]
        elif event.button == 3:
            self._remove_near((event.xdata, event.ydata))

    def _motion(self, event):
        if self.stroke is None or event.inaxes is not self.ax or event.xdata is None:
            return
        point = self.world.clip((event.xdata, event.ydata))
        if np.hypot(point[0] - self.stroke[-1][0], point[1] - self.stroke[-1][1]) >= 0.15:
            self.stroke.append(point)
            self.preview.set_data(*np.asarray(self.stroke).T)
            self.preview.set_color(color(len(self.paths)))
            self.fig.canvas.draw_idle()

    def _release(self, event):
        if self.stroke is None or event.button != 1:
            return
        stroke, self.stroke = self.stroke, None
        self.preview.set_data([], [])
        waypoints = path_from_stroke(stroke)
        if waypoints is None:
            self._update_draw_status("Path too short — drag a little further")
        else:
            self.add_path(waypoints)
            self._update_draw_status()
        self.fig.canvas.draw_idle()

    def _remove_near(self, point):
        if not self.paths:
            return
        distances = [np.min(np.linalg.norm(line.get_xydata() - point, axis=1))
                     for line, _, _ in self.path_artists]
        nearest = int(np.argmin(distances))
        if distances[nearest] <= DELETE_RADIUS:
            self.remove_path(nearest)

    # -------------------------------------------------------------- run mode
    def start_run(self):
        if self.run is not None:
            return
        if not self.paths:
            self._update_draw_status("Draw at least one path first")
            self.fig.canvas.draw_idle()
            return
        self.run = Run(self.actor, self.paths, self.world, self.device)
        n = len(self.paths)
        self._show(self.run_button, False)
        self._show(self.clear_button, False)
        self._show(self.exit_button, True)
        self.hint_text.set_text(RUN_HINT)
        for line, start, end in self.path_artists:
            line.set_alpha(0.3)
            line.set_linewidth(1.4)
            start.set_visible(False)
        self.trails = [self.ax.plot([], [], color=color(i), lw=2, alpha=0.9,
                                    solid_capstyle="round", zorder=4)[0]
                       for i in range(n)]
        self._history = [[] for _ in range(n)]
        self._draw_run()
        self.timer.start()

    def stop_run(self):
        """Leave run mode, keeping the drawn paths for editing."""
        if self.run is None:
            return
        self.timer.stop()
        run, self.run = self.run, None
        self.last_summary = run.summary()
        run.close()
        print(self.last_summary.table(), flush=True)
        if plt.fignum_exists(self.fig.number):
            self._enter_draw_mode()

    def _tick(self):
        if self.run is None:
            return
        try:
            self.run.step()
        except Exception as error:  # Surface failures instead of a frozen window.
            self.stop_run()
            self._update_draw_status(f"Run stopped: {error}")
            self.fig.canvas.draw_idle()
            raise
        self._draw_run()
        if self.run.done:
            self.timer.stop()  # Nothing moves; keep the final state on screen.

    def _draw_run(self):
        run = self.run
        poses = run.poses
        n = len(poses)
        colors = [color(i) for i in range(n)]
        for history, trail, pose in zip(self._history, self.trails, poses):
            history.append(pose[:2])
            trail.set_data(*np.asarray(history).T)

        stopped = ~run.active
        self.robots.set_offsets(poses[:, :2])
        self.robots.set_facecolors([("white" if stopped[i] else colors[i]) for i in range(n)])
        self.robots.set_edgecolors([(colors[i] if stopped[i] else "white") for i in range(n)])
        tips = poses[:, :2] + HEADING_LENGTH * np.column_stack(
            [np.cos(poses[:, 2]), np.sin(poses[:, 2])])
        self.headings.set_segments(np.stack([poses[:, :2], tips], axis=1))

        crashed = [i for i, s in enumerate(run.status) if s is Status.COLLIDED]
        self.crashes.set_offsets(poses[crashed, :2] if crashed else np.empty((0, 2)))
        self._draw_links(poses[:, :2], run.weights, colors)

        finished = sum(s is Status.FINISHED for s in run.status)
        collided = len(crashed)
        state = "Running" if not run.done else "Done"
        self.status_text.set_text(f"{state}  ·  {run.time:.1f} s")
        self.detail_text.set_text(f"{finished}/{n} finished   ·   {collided} collided")
        self.fig.canvas.draw_idle()

    def _draw_links(self, positions, weights, colors):
        """Sender-to-receiver lines; width and opacity show gate x attention."""
        segments, line_colors, widths = [], [], []
        for i, j in zip(*np.nonzero(weights > 0)):
            if i == j:
                continue
            strength = float(np.clip(weights[i, j], 0, 1))
            start, end = positions[j], positions[i]
            direction = end - start
            normal = np.array([-direction[1], direction[0]]) / (np.linalg.norm(direction) + 1e-9)
            offset = 0.12 * normal  # Separate the two directions of a pair.
            segments.append([start + offset, end + offset])
            rgba = list(to_rgba(colors[i]))
            rgba[3] = 0.25 + 0.75 * strength
            line_colors.append(rgba)
            widths.append(0.6 + 3.4 * strength)
        self.links.set_segments(segments)
        self.links.set_colors(line_colors)
        self.links.set_linewidths(widths)

    # ------------------------------------------------------------- keyboard
    def _key(self, event):
        key = (event.key or "").lower()
        if self.run is not None:
            if key == "escape":
                self.stop_run()
            return
        if key in ("enter", "return"):
            self.start_run()
        elif key in ("z", "ctrl+z") and self.paths:
            self.remove_path(len(self.paths) - 1)
        elif key == "c":
            self.clear()
        elif key == "r":
            self.randomize()


def _quiet_default_keys():
    """Free the validator's keys from matplotlib's navigation shortcuts."""
    ours = {"c", "r", "z", "ctrl+z", "enter", "escape", "backspace"}
    for name in [k for k in plt.rcParams if k.startswith("keymap.")]:
        plt.rcParams[name] = [k for k in plt.rcParams[name] if k not in ours]
