"""Headless core of the line validator: load a policy and step a drawn scene.

Nothing here draws. The canvas animates a :class:`Run`; tests and future batch
evaluation can step one directly.
"""
from __future__ import annotations

import tempfile
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np
import torch
import yaml

from robot_nav.marl_line_train import physical_actions
from robot_nav.models.MARL.marlTD3.marlTD3 import Actor
from robot_nav.SIM_ENV.marl_line_sim import MARL_LINE_SIM
from robot_nav.SIM_ENV.trajectory import SplineTrajectory

PACKAGE = Path(__file__).resolve().parents[1]
DEFAULT_WORLD = PACKAGE / "worlds/marl_line_world.yaml"
DEFAULT_CHECKPOINTS = PACKAGE / "models/MARL/marlTD3/checkpoint"
GOAL_TOLERANCE = 0.3  # Same completion radius as MARL_LINE_SIM.


class Status(str, Enum):
    RUNNING = "running"
    FINISHED = "finished"
    COLLIDED = "collided"
    LEFT_WORLD = "left world"


@dataclass(frozen=True)
class World:
    """The parts of a world file the validator needs before any simulation."""

    path: Path
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    state_dim: int
    trained_robots: int

    @classmethod
    def load(cls, path=DEFAULT_WORLD):
        path = Path(path)
        config = yaml.safe_load(path.read_text())
        world = config["world"]
        offset = world.get("offset", [0, 0])
        lookahead = config["custom"]["lookahead_distances"]
        return cls(
            path=path,
            x_range=(offset[0], offset[0] + world["width"]),
            y_range=(offset[1], offset[1] + world["height"]),
            state_dim=12 + 2 * len(lookahead),
            trained_robots=sum(group.get("number", 1) for group in config["robot"]),
        )

    def clip(self, point, margin=0.5):
        return (float(np.clip(point[0], self.x_range[0] + margin, self.x_range[1] - margin)),
                float(np.clip(point[1], self.y_range[0] + margin, self.y_range[1] - margin)))


def path_from_stroke(points, spacing=2.0, min_length=2.0):
    """Resample a freehand stroke to evenly spaced waypoints.

    Returns ``None`` for strokes shorter than ``min_length``. Even spacing
    removes mouse jitter while keeping the drawn shape for the spline.
    """
    points = np.asarray(points, dtype=float)
    if len(points) < 2:
        return None
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    length = arc[-1]
    if length < min_length:
        return None
    targets = np.arange(0.0, length, spacing)
    if length - targets[-1] < 0.5 * spacing and len(targets) > 1:
        targets = targets[:-1]
    targets = np.r_[targets, length]
    keep = np.r_[True, np.diff(arc) > 0]  # Interpolation needs increasing arc.
    return np.column_stack([np.interp(targets, arc[keep], points[keep, 0]),
                            np.interp(targets, arc[keep], points[keep, 1])])


def random_paths(world: World, count, rng=None, margin=1.5, separation=3.0):
    """Generate ``count`` smooth random curves that fit inside the world.

    Each curve is a random walk of six waypoints, 25-50 m long, turning at most
    0.6 rad per segment, close to the curvature of the training paths. Starts
    and ends keep ``separation`` metres apart so no robot begins in a
    collision or parks on another's goal.
    """
    rng = np.random.default_rng(rng)
    low = np.array([world.x_range[0], world.y_range[0]]) + margin
    high = np.array([world.x_range[1], world.y_range[1]]) - margin
    paths, ends = [], []
    for _ in range(2000 * max(count, 1)):
        if len(paths) == count:
            return paths
        heading = rng.uniform(-np.pi, np.pi)
        step = rng.uniform(25, 50) / 5
        points = [rng.uniform(low, high)]
        for _ in range(5):
            heading += rng.uniform(-0.6, 0.6)
            points.append(points[-1] + step * np.array([np.cos(heading), np.sin(heading)]))
        points = np.array(points)
        samples = SplineTrajectory(points).sample_points()
        if np.any(samples < low) or np.any(samples > high):
            continue
        if any(np.linalg.norm(points[k] - other[k]) < separation
               for other in ends for k in (0, -1)):
            continue
        paths.append(points)
        ends.append(points[[0, -1]])
    raise RuntimeError(f"Could not fit {count} random paths in the world")


def list_checkpoints(directory=DEFAULT_CHECKPOINTS):
    """Actor checkpoints (``*_actor.pth``) in a folder, newest first."""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    return sorted(directory.glob("*_actor.pth"), key=lambda p: p.stat().st_mtime, reverse=True)


def checkpoint_name(path):
    """``IGA-line_actor.pth`` -> ``IGA-line``."""
    return Path(path).name.removesuffix("_actor.pth").removesuffix(".pth")


def resolve_checkpoint(model=None, directory=DEFAULT_CHECKPOINTS):
    """Find an actor file from a checkpoint name, a .pth path, or (by
    default) the newest actor checkpoint in ``directory``."""
    if model is None:
        found = list_checkpoints(directory)
        if not found:
            raise FileNotFoundError(f"No actor checkpoints in {directory}; train a model first")
        return found[0]
    path = Path(model)
    if path.suffix != ".pth":
        path = Path(directory) / f"{model}_actor.pth"
    if not path.is_file():
        raise FileNotFoundError(f"No actor checkpoint at {path}")
    return path


def load_actor(path, state_dim, device="cpu"):
    """Load only the actor; validation needs neither critics nor a log writer."""
    actor = Actor(action_dim=2, embedding_dim=256, attention="iga",
                  local_state_dim=state_dim - 6)
    try:
        actor.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    except RuntimeError as error:
        raise ValueError(f"{Path(path).name} does not match this world's "
                         f"{state_dim}-value observations") from error
    return actor.to(device).eval()


@dataclass(frozen=True)
class RobotReport:
    status: Status
    progress: float          # Fraction of the path length reached, 0..1.
    mean_error: float        # Mean distance to the path while running, metres.
    max_error: float
    finish_time: float | None


@dataclass(frozen=True)
class Summary:
    robots: list[RobotReport]
    time: float
    mean_links: float        # Mean open incoming connections per robot.

    @property
    def finished(self):
        return sum(r.status is Status.FINISHED for r in self.robots)

    @property
    def collisions(self):
        return sum(r.status is Status.COLLIDED for r in self.robots)

    @property
    def mean_error(self):
        return float(np.mean([r.mean_error for r in self.robots]))

    def table(self):
        rows = ["Robot  Status      Progress  Mean error  Max error  Finish time"]
        for i, r in enumerate(self.robots, 1):
            finish = f"{r.finish_time:.1f} s" if r.finish_time is not None else "-"
            rows.append(f"{i:<6} {r.status.value:<11} {r.progress:>7.0%}  "
                        f"{r.mean_error:>8.2f} m  {r.max_error:>7.2f} m  {finish:>11}")
        rows.append(f"{self.finished}/{len(self.robots)} finished, "
                    f"{self.collisions} collided, {self.time:.1f} s simulated, "
                    f"{self.mean_links:.2f} open links per robot")
        return "\n".join(rows)


class Run:
    """One deterministic policy rollout over drawn paths, advanced by ``step``.

    Robots start on their path's first point facing along it. A robot that
    finishes, collides or leaves the world stops in place and stays visible
    to the others. Time stops once every robot has stopped; the caller
    decides when to end the run.
    """

    def __init__(self, actor, paths, world: World, device="cpu"):
        if not paths:
            raise ValueError("A run needs at least one path")
        self.actor = actor
        self.device = device
        self._folder = tempfile.TemporaryDirectory(prefix="line_validator_")
        try:
            paths = [np.asarray(p, dtype=float) for p in paths]
            world_file = _world_with_robots(world.path, paths, Path(self._folder.name))
            self.sim = MARL_LINE_SIM(world_file, disable_plotting=True)
            self.state = self.sim.reset(trajectories=paths, randomize=False)
        except BaseException:
            self._folder.cleanup()
            raise
        n = len(paths)
        self.status = [Status.RUNNING] * n
        self.weights = np.zeros((n, n))
        self.steps = 0
        self._errors = [[] for _ in range(n)]
        self._progress = np.zeros(n)
        self._finish = [None] * n
        self._links = 0.0

    @property
    def paths(self) -> list[SplineTrajectory]:
        return self.sim.trajectories

    @property
    def poses(self):
        return np.array([r.state[:3].reshape(3) for r in self.sim.env.robot_list])

    @property
    def time(self):
        return self.steps * self.sim.env._world.step_time

    @property
    def progress(self):
        """Fraction of each path reached so far."""
        return self._progress.copy()

    @property
    def errors(self):
        """Current distance of each robot from its path, metres."""
        return self.state[:, 4].astype(float)

    @property
    def active(self):
        return np.array([s is Status.RUNNING for s in self.status])

    @property
    def done(self):
        """True once every robot has finished, collided or left the world."""
        return not self.active.any()

    def step(self):
        """Advance one 0.3 s step; does nothing once every robot has stopped."""
        if self.done:
            return
        active = self.active
        with torch.no_grad():
            action, *_, weights = self.actor(
                torch.as_tensor(self.state, dtype=torch.float32, device=self.device))
        actions = physical_actions(action.cpu().numpy().reshape(-1, 2))
        actions[~active] = 0.0
        self.state, _, _ = self.sim.step(actions)
        self.steps += 1
        weights = weights.cpu().numpy().reshape(len(self.status), -1)
        weights[~active] = 0.0  # Stopped robots no longer act on messages.
        self.weights = weights
        if active.any():
            self._links += (weights[active] > 0).sum(axis=1).mean()
        self._update(active)

    def _update(self, active):
        world = self.sim.env._world
        for i in np.flatnonzero(active):
            robot, path = self.sim.env.robot_list[i], self.paths[i]
            position = robot.state[:2].reshape(2)
            self._errors[i].append(float(self.state[i, 4]))
            self._progress[i] = max(self._progress[i], path.project(position)[1] / path.length)
            if robot.collision:
                self.status[i] = Status.COLLIDED
            elif np.linalg.norm(position - path.point_at(path.length)) < GOAL_TOLERANCE:
                self.status[i] = Status.FINISHED
                self._progress[i] = 1.0
                self._finish[i] = self.time
            elif not (world.x_range[0] <= position[0] <= world.x_range[1]
                      and world.y_range[0] <= position[1] <= world.y_range[1]):
                self.status[i] = Status.LEFT_WORLD

    def summary(self):
        robots = [RobotReport(status, float(progress),
                              float(np.mean(errors)) if errors else 0.0,
                              float(np.max(errors)) if errors else 0.0, finish)
                  for status, progress, errors, finish in zip(
                      self.status, self._progress, self._errors, self._finish)]
        return Summary(robots, self.time, self._links / max(self.steps, 1))

    def close(self):
        try:
            self.sim.env.end(ending_time=0)
        finally:
            self._folder.cleanup()


def _world_with_robots(world_file, paths, folder):
    """Copy a world file with one robot per path.

    MARL_LINE_SIM reads one equal-length reference path per robot from the
    world file, so each path's start and end stand in for it there; the full
    drawn paths are then passed to ``reset``.
    """
    config = yaml.safe_load(Path(world_file).read_text())
    robot = dict(config["robot"][0])
    robot["number"] = len(paths)
    for key in ("color", "plot"):  # Headless; per-robot lists must not mismatch.
        robot.pop(key, None)
    config["robot"] = [robot]
    config["custom"]["trajectories"] = [[p[0].tolist(), p[-1].tolist()] for p in paths]
    path = folder / "line_validator.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path
