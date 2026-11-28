"""Local web server for the line validator.

The browser draws; this process owns the policy and the simulation, so the
web page shows exactly what :mod:`robot_nav.validate.runner` computes. One
run exists at a time and advances only when the page asks for steps, so a
run lasts until the viewer exits it.
"""
from __future__ import annotations

import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from robot_nav.SIM_ENV.trajectory import SplineTrajectory
from robot_nav.validate.runner import (DEFAULT_CHECKPOINTS, Run, World, checkpoint_name,
                                       list_checkpoints, load_actor, path_from_stroke,
                                       random_paths)

PAGE = Path(__file__).with_name("static") / "index.html"
MAX_STEPS_PER_REQUEST = 10
MAX_ROBOTS = 40


class ValidatorService:
    """All state behind the HTTP API; methods take and return plain JSON data."""

    def __init__(self, actor, world: World, model_name, device="cpu", seed=None, path=None,
                 checkpoint_dir=DEFAULT_CHECKPOINTS):
        self.actor, self.world, self.device = actor, world, device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.current = {"label": model_name, "path": str(Path(path).resolve()) if path else None}
        self.rng = np.random.default_rng(seed)
        self.run: Run | None = None
        self.lock = threading.Lock()  # The policy and simulator are not thread safe.

    def config(self):
        return {"model": self.current["label"], "current": self.current,
                "x_range": self.world.x_range, "y_range": self.world.y_range,
                "trained_robots": self.world.trained_robots, "max_robots": MAX_ROBOTS}

    def models(self, _body=None):
        """Actor checkpoints in the checkpoint folder, newest first."""
        return {"current": self.current, "folder": str(self.checkpoint_dir),
                "checkpoints": [{"name": checkpoint_name(p), "path": str(p.resolve()),
                                 "modified": p.stat().st_mtime} for p in
                                list_checkpoints(self.checkpoint_dir)]}

    def load_model(self, body):
        """Switch the policy to another actor .pth file; ends any run."""
        path = Path(str(body.get("path") or "")).expanduser()
        if path.suffix != ".pth" or not path.is_file():
            raise ValueError(f"No .pth file at {path}")
        actor = load_actor(path, self.world.state_dim, self.device)
        with self.lock:
            self._close()
            self.actor = actor
            self.current = {"label": checkpoint_name(path), "path": str(path.resolve())}
        print(f"Loaded {self.current['label']}  ({path})", flush=True)
        return self.config()

    def path(self, body):
        stroke = [self.world.clip(p) for p in _points(body.get("stroke"))]
        waypoints = path_from_stroke(stroke)
        if waypoints is None:
            raise ValueError("Path too short — drag a little further")
        return _path_json(waypoints)

    def random(self, body):
        count = _count(body.get("count", self.world.trained_robots))
        return {"paths": [_path_json(p) for p in random_paths(self.world, count, self.rng)]}

    def start(self, body):
        paths = [np.asarray(_points(p), dtype=float) for p in body.get("paths") or []]
        _count(len(paths))
        for p in paths:
            SplineTrajectory(p)  # Validate before building a simulation.
        with self.lock:
            self._close()
            self.run = Run(self.actor, paths, self.world, self.device)
            return self._frame()

    def step(self, body):
        steps = int(np.clip(int(body.get("steps", 1)), 1, MAX_STEPS_PER_REQUEST))
        with self.lock:
            if self.run is None:
                raise LookupError("No run in progress")
            for _ in range(steps):
                self.run.step()
            return self._frame()

    def stop(self, _body=None):
        with self.lock:
            if self.run is None:
                return {"summary": None}
            summary = self.run.summary()
            self._close()
        print(summary.table(), flush=True)
        return {"summary": {
            "time": summary.time, "finished": summary.finished,
            "collisions": summary.collisions, "mean_error": summary.mean_error,
            "mean_links": summary.mean_links,
            "robots": [{"status": r.status.value, "progress": r.progress,
                        "mean_error": r.mean_error, "max_error": r.max_error,
                        "finish_time": r.finish_time} for r in summary.robots]}}

    def _frame(self):
        run = self.run
        return {"time": round(run.time, 2), "done": run.done,
                "poses": np.round(run.poses, 3).tolist(),
                "status": [s.value for s in run.status],
                "progress": np.round(run.progress, 4).tolist(),
                "errors": np.round(run.errors, 3).tolist(),
                "weights": np.round(run.weights, 3).tolist()}

    def _close(self):
        if self.run is not None:
            run, self.run = self.run, None
            run.close()


def _points(value):
    points = np.asarray(value, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Expected a list of [x, y] points")
    return points


def _count(value):
    count = int(value)
    if not 1 <= count <= MAX_ROBOTS:
        raise ValueError(f"Use between 1 and {MAX_ROBOTS} robots")
    return count


def _path_json(waypoints):
    samples = SplineTrajectory(waypoints).sample_points()[::4]
    return {"waypoints": np.round(waypoints, 3).tolist(),
            "samples": np.round(samples, 3).tolist()}


def make_server(service: ValidatorService, host="127.0.0.1", port=8765):
    routes = {"/api/path": service.path, "/api/random": service.random,
              "/api/run": service.start, "/api/step": service.step,
              "/api/stop": service.stop, "/api/model": service.load_model}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(HTTPStatus.OK, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/config":
                self._json(HTTPStatus.OK, service.config())
            elif self.path == "/api/models":
                self._json(HTTPStatus.OK, service.models())
            else:
                self._json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self):
            handler = routes.get(self.path)
            if handler is None:
                return self._json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            try:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                self._json(HTTPStatus.OK, handler(body))
            except (ValueError, TypeError, json.JSONDecodeError) as error:
                self._json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(error)})
            except LookupError as error:
                self._json(HTTPStatus.CONFLICT, {"error": str(error)})

        def _json(self, status, data):
            self._send(status, json.dumps(data).encode(), "application/json")

        def _send(self, status, payload, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):  # Keep the terminal for run reports.
            pass

    return ThreadingHTTPServer((host, port), Handler)
