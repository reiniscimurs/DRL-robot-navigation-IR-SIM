import numpy as np
import pytest
import torch

from robot_nav.models.MARL.marlTD3.marlTD3 import Actor
from robot_nav.SIM_ENV.marl_line_sim import MARL_LINE_SIM
from robot_nav.validate.runner import Run, Status, World, path_from_stroke


@pytest.fixture(scope="module")
def world():
    return World.load()


@pytest.fixture(scope="module")
def actor(world):
    torch.manual_seed(0)
    return Actor(2, 256, "iga", local_state_dim=world.state_dim - 6).eval()


def straight(y, x0=5.0, x1=25.0):
    return path_from_stroke([[x0, y], [x1, y]])


def test_world_matches_training_observations(world):
    assert world.state_dim == MARL_LINE_SIM(disable_plotting=True).state_dim
    assert world.x_range == (0, 70) and world.y_range == (0, 30)
    assert world.trained_robots == 3
    assert world.clip((-5, 40)) == (0.5, 29.5)


def test_stroke_is_resampled_evenly_and_keeps_its_endpoints():
    stroke = np.column_stack([np.linspace(0, 9, 200), np.zeros(200)])
    path = path_from_stroke(stroke, spacing=2.0)
    assert path[0] == pytest.approx([0, 0]) and path[-1] == pytest.approx([9, 0])
    assert np.diff(path[:, 0])[:-1] == pytest.approx(2.0)
    assert np.all(np.diff(path[:, 0]) > 0)


def test_short_or_degenerate_strokes_are_rejected():
    assert path_from_stroke([[0, 0], [1, 0]]) is None
    assert path_from_stroke([[3, 3]]) is None
    assert path_from_stroke([[0, 0], [0, 0], [0, 0]]) is None
    assert len(path_from_stroke([[0, 0], [0, 0], [5, 0]])) >= 2


@pytest.mark.parametrize("count", [1, 2, 5])
def test_run_supports_any_robot_count(world, actor, count):
    run = Run(actor, [straight(3 + 4 * i) for i in range(count)], world)
    try:
        start = run.poses.copy()
        assert start[:, :2] == pytest.approx(np.array([[5, 3 + 4 * i] for i in range(count)]))
        for _ in range(3):
            run.step()
        assert run.weights.shape == (count, count)
        assert np.all(np.diag(run.weights) == 0)
        assert run.time == pytest.approx(3 * 0.3)
        assert len(run.summary().robots) == count
    finally:
        run.close()


def test_stopped_robots_hold_position_and_send_no_attention(world, actor):
    run = Run(actor, [straight(5), straight(10)], world)
    try:
        run.step()
        run.status[0] = Status.FINISHED
        parked = run.poses[0].copy()
        for _ in range(5):
            run.step()
        assert run.poses[0] == pytest.approx(parked)
        assert np.all(run.weights[0] == 0)
        assert run.summary().robots[0].status is Status.FINISHED
    finally:
        run.close()


def test_overlapping_robots_are_reported_as_collided(world, actor):
    run = Run(actor, [straight(10), straight(10.1)], world)
    try:
        run.step()
        summary = run.summary()
        assert summary.collisions == 2
        assert not run.active.any()
        assert "collided" in summary.table()
    finally:
        run.close()


def test_robot_finishing_its_path_is_recorded(world, actor):
    run = Run(actor, [straight(10, 5.0, 7.5)], world)
    try:
        # Drive it straight along the path regardless of the untrained policy.
        run.actor = lambda state: (torch.tensor([[1.0, 0.0]]),) + (None,) * 4 + (
            torch.zeros(1, 1),)
        for _ in range(40):
            run.step()
        report = run.summary().robots[0]
        assert report.status is Status.FINISHED
        assert report.progress == 1.0
        # 2.2 m to the completion radius at 0.5 m/s is about 4.4 s.
        assert report.finish_time == pytest.approx(4.5, abs=0.6)
        assert report.mean_error < 0.05
    finally:
        run.close()


def test_random_paths_fit_the_world_and_keep_robots_apart(world):
    from robot_nav.SIM_ENV.trajectory import SplineTrajectory
    from robot_nav.validate.runner import random_paths
    paths = random_paths(world, 8, rng=3)
    assert len(paths) == 8
    for path in paths:
        samples = SplineTrajectory(path).sample_points()
        assert samples[:, 0].min() >= 0 and samples[:, 0].max() <= 70
        assert samples[:, 1].min() >= 0 and samples[:, 1].max() <= 30
    starts = np.array([p[0] for p in paths])
    gaps = np.linalg.norm(starts[:, None] - starts[None], axis=-1) + np.eye(8) * 1e9
    assert gaps.min() >= 3.0
    assert all(np.allclose(a, b) for a, b in zip(paths, random_paths(world, 8, rng=3)))


def test_web_service_runs_a_scene_end_to_end(world, actor):
    from robot_nav.validate.web import ValidatorService
    service = ValidatorService(actor, world, "test-model", seed=0)
    assert service.config()["trained_robots"] == 3
    with pytest.raises(ValueError, match="too short"):
        service.path({"stroke": [[5, 5], [6, 5]]})
    drawn = service.path({"stroke": [[-5, 5], [20, 5]]})  # Clipped into the world.
    assert drawn["waypoints"][0] == [0.5, 5.0]
    scene = service.random({"count": 3})["paths"] + [drawn]
    with pytest.raises(LookupError):
        service.step({})
    frame = service.start({"paths": [p["waypoints"] for p in scene]})
    assert len(frame["poses"]) == 4 and frame["time"] == 0
    frame = service.step({"steps": 3})
    assert frame["time"] == pytest.approx(0.9)
    assert np.asarray(frame["weights"]).shape == (4, 4)
    summary = service.stop()["summary"]
    assert len(summary["robots"]) == 4 and service.run is None
    assert service.stop() == {"summary": None}
    with pytest.raises(ValueError):
        service.random({"count": 0})


def test_web_server_serves_page_and_api(world, actor):
    import json
    import threading
    import urllib.request
    from robot_nav.validate.web import ValidatorService, make_server
    server = make_server(ValidatorService(actor, world, "test-model"), port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert b"Line Validator" in urllib.request.urlopen(base + "/").read()
        assert json.loads(urllib.request.urlopen(base + "/api/config").read())["model"] == "test-model"
        request = urllib.request.Request(base + "/api/random", data=b'{"count": 2}',
                                         headers={"Content-Type": "application/json"})
        assert len(json.loads(urllib.request.urlopen(request).read())["paths"]) == 2
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(urllib.request.Request(base + "/api/step", data=b"{}"))
        assert error.value.code == 409
    finally:
        server.shutdown()
        server.server_close()


def test_checkpoints_are_found_newest_first(tmp_path, actor):
    import os
    from robot_nav.validate.runner import checkpoint_name, list_checkpoints, resolve_checkpoint
    old, new = tmp_path / "old_actor.pth", tmp_path / "new_actor.pth"
    for path, when in ((old, 1_000), (new, 2_000)):
        torch.save(actor.state_dict(), path)
        os.utime(path, (when, when))
    torch.save(actor.state_dict(), tmp_path / "new_actor_target.pth")  # Not an actor file.
    assert list_checkpoints(tmp_path) == [new, old]
    assert resolve_checkpoint(None, tmp_path) == new
    assert resolve_checkpoint("old", tmp_path) == old
    assert checkpoint_name(new) == "new"
    with pytest.raises(FileNotFoundError):
        resolve_checkpoint("missing", tmp_path)


def test_web_service_switches_models(tmp_path, world, actor):
    from robot_nav.validate.web import ValidatorService
    first = tmp_path / "first_actor.pth"
    torch.save(actor.state_dict(), first)
    service = ValidatorService(actor, world, "start", seed=0, checkpoint_dir=tmp_path)
    assert [c["name"] for c in service.models()["checkpoints"]] == ["first"]
    service.start({"paths": [straight(5)]})
    config = service.load_model({"path": str(first)})
    assert config["model"] == "first" and service.run is None  # Switching ends the run.
    with pytest.raises(ValueError, match="No .pth"):
        service.load_model({"path": str(tmp_path / "missing.pth")})
    wrong = tmp_path / "wrong_actor.pth"
    torch.save(Actor(2, 256, "iga", local_state_dim=5).state_dict(), wrong)
    with pytest.raises(ValueError, match="does not match"):
        service.load_model({"path": str(wrong)})
    assert service.current["label"] == "first"  # A failed load keeps the old model.


def test_clock_stops_once_every_robot_has_stopped(world, actor):
    run = Run(actor, [straight(10), straight(10.1)], world)  # Overlap: both collide.
    try:
        run.step()
        assert run.done
        time, poses = run.time, run.poses.copy()
        for _ in range(5):
            run.step()
        assert run.time == time and run.poses == pytest.approx(poses)
    finally:
        run.close()
