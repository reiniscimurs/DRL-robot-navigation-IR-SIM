import random

import numpy as np
import pytest
import torch

from robot_nav.models.MARL.marlTD3.marlTD3 import TD3, TrainingConfig
from robot_nav.replay_buffer import JointReplayBuffer
from robot_nav.SIM_ENV.marl_line_sim import MARL_LINE_SIM


def make_model(tmp_path, **kwargs):
    return TD3(18, 2, 1, "cpu", kwargs.pop("num_robots", 5), attention=kwargs.pop("attention", "iga"),
               embedding_dim=16, log_dir=tmp_path / "logs", save_directory=tmp_path, **kwargs)


def populated_replay(count=5):
    replay = JointReplayBuffer(10)
    for _ in range(4):
        state = np.random.randn(count, 18).astype(np.float32)
        replay.add(state, np.random.uniform(-1, 1, (count, 2)), np.random.randn(count),
                   np.zeros(count), state + 0.01)
    return replay


def test_avoidance_reward_allows_moving_detour_without_rewarding_waiting():
    reward = MARL_LINE_SIM.get_reward
    assert reward(0, 0, 0, 0) == 0
    assert reward(0, 0, 0.5, 0) == pytest.approx(1)
    assert reward(0.25, 0.15, 0.5, 0.5) > reward(0, 0, 0, 0)
    assert reward(0.25, -0.15, 0.5, -0.5) == reward(0.25, 0.15, 0.5, 0.5)
    assert reward(1, 0.8, 0.5, 0.5) < reward(0.25, 0.15, 0.5, 0.5)


def test_nearest_robot_penalty_matches_current_reward():
    reward = MARL_LINE_SIM.get_reward
    baseline = reward(0, 0, 0.5, 0)
    penalties = [baseline - reward(0, 0, 0.5, 0, distance) for distance in (6, 5, 3, 1, 0)]
    assert penalties == pytest.approx([0, 0, 1.92, 7.68, 12])


def test_scene_reward_uses_nearest_peer_and_excludes_self():
    sim = MARL_LINE_SIM(disable_plotting=True)
    try:
        sim.reset(randomize=False)
        sim.env.robot_list[1].set_state(sim.env.robot_list[0].state.copy()
                                       + np.array([[1.0], [0.0], [0.0]]))
        state, rewards, _ = sim._observe(np.zeros((sim.num_robots, 2)))
        base = sim.get_reward(state[0, 4], state[0, 9], 0, 0)
        assert rewards[0] == pytest.approx(base - 7.68, abs=1e-5)
    finally:
        sim.env.end()


def test_five_agent_scene_reset_step_and_collision():
    sim = MARL_LINE_SIM(disable_plotting=True)
    try:
        state = sim.reset(randomize=False)
        assert sim.num_robots == 5
        assert state.shape == (5, 18)
        for i, path in enumerate(sim.trajectories):
            np.testing.assert_allclose(state[i, :2], path.point_at(0))
            assert state[i, 9] == pytest.approx(0, abs=1e-6)
        before = [robot.state.copy() for robot in sim.env.robot_list]
        next_state, rewards, dones = sim.step(np.array([[0.5, 0]] * sim.num_robots))
        for previous, robot in zip(before, sim.env.robot_list):
            assert np.linalg.norm(robot.state[:2] - previous[:2]) == pytest.approx(0.15)
        assert np.isfinite(next_state).all() and np.isfinite(rewards).all()
        assert not dones.any()
        sim.env.robot_list[1].set_state(sim.env.robot_list[0].state.copy())
        _, rewards, dones = sim.step(np.zeros((sim.num_robots, 2)))
        assert dones[:2].all()
        assert (rewards[:2] < -100).all()
        assert sim.last_info["collisions"][:2].all()
    finally:
        sim.env.end()


@pytest.mark.parametrize("scenario", ["configured", "separated", "merging", "overtaking", "mixed"])
def test_scene_families_start_valid_and_have_five_paths(scenario):
    sim = MARL_LINE_SIM(disable_plotting=True)
    try:
        state = sim.reset(randomize=False, scenario=scenario)
        assert state.shape == (5, 18)
        assert np.isfinite(state).all()
        assert not sim.last_info["departures"].any()
        positions = state[:, :2]
        distances = np.linalg.norm(positions[:, None] - positions[None, :], axis=-1)
        np.fill_diagonal(distances, np.inf)
        assert distances.min() > 0.4
    finally:
        sim.env.end()


def test_joint_replay_keeps_scene_alignment_and_copies():
    replay = JointReplayBuffer(3)
    states = np.arange(90).reshape(5, 18)
    replay.add(states, np.zeros((5, 2)), np.arange(5), np.zeros(5), states + 1)
    states[:] = -1
    s, a, r, done, next_s = replay.sample_batch(8)
    assert s.shape == (1, 5, 18)
    np.testing.assert_array_equal(next_s - s, 1)
    np.testing.assert_array_equal(r[0], np.arange(5))
    with pytest.raises(ValueError):
        replay.add(states, np.zeros((5, 2)), 1, False, states)


@pytest.mark.parametrize("graph_mode", ["learned", "full", "none"])
def test_td3_updates_with_partial_batch_and_global_delayed_cadence(tmp_path, graph_mode):
    model = make_model(tmp_path, graph_mode=graph_mode)
    replay = populated_replay()
    try:
        before = model.actor.policy_head[0].weight.detach().clone()
        first = model.train(replay, iterations=1, batch_size=8)
        assert "actor_loss" not in first
        assert torch.equal(before, model.actor.policy_head[0].weight)
        second = model.train(replay, iterations=1, batch_size=8)
        assert model.actor_updates == 1
        assert not torch.equal(before, model.actor.policy_head[0].weight)
        assert np.isfinite(list(second.values())).all()
        assert all(parameter.grad is None for parameter in model.critic.parameters())
        assert all(parameter.grad is None for parameter in model.actor_target.parameters())
        assert all(parameter.grad is None for parameter in model.critic_target.parameters())
        assert model.get_action(replay.buffer[0][0], False)[0].shape == (5, 2)
    finally:
        model.writer.close()


@pytest.mark.parametrize("terminal,expected", [(True, 7.), (False, 106.)])
def test_td_target_stops_at_terminal_but_bootstraps_truncation(tmp_path, terminal, expected):
    model = make_model(tmp_path)
    replay = JointReplayBuffer(2)
    state = np.random.randn(5, 18)
    replay.add(state, np.zeros((5, 2)), np.full(5, 7.), np.full(5, terminal), state)
    hook = model.critic_target.register_forward_hook(
        lambda module, args, output: tuple(torch.full_like(q, 100) for q in output))
    try:
        metrics = model.train(replay, 1, 2)
        assert metrics["target_q"] == pytest.approx(expected)
    finally:
        hook.remove()
        model.writer.close()


def test_checkpoint_resume_reproduces_next_update_replay_and_randomness(tmp_path):
    torch.manual_seed(3)
    np.random.seed(3)
    model = make_model(tmp_path, training_config=TrainingConfig(
        communication_weight=0.2, communication_warmup=5, entropy_decay_steps=7,
        drop_bce_weight=0.03, drop_bce_margin=0.4))
    replay = populated_replay()
    restored = None
    try:
        model.train(replay, 3, 3)
        model.save("resume", tmp_path, replay, {"epoch": 2})
        expected_metrics = model.train(replay, 1, 3)
        expected_parameters = {name: parameter.detach().clone()
                               for name, parameter in model.actor.named_parameters()}
        expected_random = (torch.rand(3), np.random.rand(3), random.random())
        restored = make_model(tmp_path)
        restored_replay = JointReplayBuffer(1)
        extra = restored.load("resume", tmp_path, restored_replay)
        assert extra == {"epoch": 2}
        assert restored.gradient_steps == 3
        assert restored.training_config == model.training_config
        assert restored_replay.size() == replay.size()
        actual_metrics = restored.train(restored_replay, 1, 3)
        assert actual_metrics == pytest.approx(expected_metrics, rel=1e-6)
        for name, parameter in restored.actor.named_parameters():
            torch.testing.assert_close(parameter, expected_parameters[name])
        torch.testing.assert_close(torch.rand(3), expected_random[0])
        np.testing.assert_array_equal(np.random.rand(3), expected_random[1])
        assert random.random() == expected_random[2]
    finally:
        model.writer.close()
        if restored:
            restored.writer.close()


def test_drop_teacher_runs_only_on_actor_updates_with_connection_cost(tmp_path, monkeypatch):
    torch.manual_seed(73)
    model = make_model(tmp_path, training_config=TrainingConfig(
        communication_weight=.2, communication_warmup=0, drop_bce_weight=.03))
    replay = populated_replay()
    calls = []
    original_teacher = model.actor.attention.full_attention_weights

    def teacher(state):
        weights = original_teacher(state)
        assert not weights.requires_grad
        calls.append(state.shape[0])
        weights[:] = .25
        weights.diagonal(dim1=1, dim2=2).zero_()
        weights[:, 0, 1:] = weights.new_tensor([.70, .20, .08, .02])
        return weights

    monkeypatch.setattr(model.actor.attention, "full_attention_weights", teacher)
    try:
        model.get_action(replay.buffer[0][0], False)
        model.get_action(replay.buffer[0][0], True)
        model.train(replay, 1, 3)
        assert not calls  # neither rollout, evaluation, nor the critic target calls the teacher
        metrics = model.train(replay, 1, 3)
        assert calls == [3]
        assert metrics["drop_bce_weight"] == .03
        assert metrics["drop_target_fraction"] == pytest.approx(.1)
        assert metrics["drop_bce_loss"] > 0
        assert metrics["communication_weight"] == .2
        expected = (metrics["policy_loss"] + metrics["selector_loss"]
                    + .2 * metrics["expected_density"] + .03 * metrics["drop_bce_loss"]
                    - metrics["entropy_weight"] * metrics["selector_entropy"])
        assert metrics["actor_loss"] == pytest.approx(expected, abs=1e-5)
    finally:
        model.writer.close()


@pytest.mark.parametrize("options", [
    {"graph_mode": "full"}, {"graph_mode": "none"}, {"attention": "g2anet"},
    {"num_robots": 1}, {"training_config": TrainingConfig(drop_bce_weight=0)},
])
def test_drop_teacher_is_skipped_when_inapplicable(tmp_path, monkeypatch, options):
    model = make_model(tmp_path, **options)

    def unexpected_teacher(state):
        pytest.fail("An inactive auxiliary loss must not run the dense teacher")

    monkeypatch.setattr(model.actor.attention, "full_attention_weights", unexpected_teacher)
    try:
        metrics = model.train(populated_replay(model.num_robots), 2, 3)
        assert metrics["drop_bce_weight"] == 0
        assert metrics["drop_bce_loss"] == 0
        assert metrics["drop_target_fraction"] == 0
    finally:
        model.writer.close()


@pytest.mark.parametrize("options", [
    {"drop_bce_weight": -1}, {"drop_bce_weight": float("nan")},
    {"drop_bce_margin": -0.1}, {"drop_bce_margin": 1.1},
])
def test_drop_bce_config_rejects_invalid_settings(options):
    with pytest.raises(ValueError):
        TrainingConfig(**options)


def test_evaluation_preserves_rng_and_reports_tracking_and_graph_metrics(tmp_path):
    from robot_nav.marl_line_train import evaluate

    sim = MARL_LINE_SIM(disable_plotting=True)
    model = make_model(tmp_path)
    try:
        torch.manual_seed(8)
        np.random.seed(8)
        torch_before, numpy_before = torch.get_rng_state().clone(), np.random.get_state()
        first = evaluate(model, 1, sim, eval_episodes=2, max_steps=3, seed=900)
        torch.testing.assert_close(torch.get_rng_state(), torch_before)
        np.testing.assert_array_equal(np.random.get_state()[1], numpy_before[1])
        second = evaluate(model, 1, sim, eval_episodes=2, max_steps=3, seed=900)
        assert first == second
        assert first["truncation_rate"] == 1
        assert 0 <= first["edge_density"] <= 1
        assert 0 <= first["mean_connection_probability"] <= 1
        assert 0 <= first["multiple_neighbor_fraction"] <= 1
        assert np.isfinite(first["tracking_rmse"])
        assert model.actor.training
    finally:
        model.writer.close()
        sim.env.end()


def test_edge_ablation_only_removes_selected_edges():
    from types import SimpleNamespace
    from robot_nav.marl_line_train import ablated_adjacency

    graph = SimpleNamespace(gates=torch.tensor([[[0., 1., 1.], [0., 0., 0.], [1., 1., 0.]]]),
                            weights=torch.tensor([[[0., .2, .8], [0., 0., 0.], [.9, .1, 0.]]]))
    weakest = ablated_adjacency(graph, "weakest")
    strongest = ablated_adjacency(graph, "strongest")
    assert weakest[0, 0, 2] and not weakest[0, 0, 1]
    assert strongest[0, 0, 1] and not strongest[0, 0, 2]
    assert not weakest[0, 1].any()
    assert not ablated_adjacency(graph, "all").any()


def test_evaluation_distinguishes_collisions_from_completion(tmp_path):
    from robot_nav.marl_line_train import evaluate

    class Scene:
        num_robots = 5
        episode = 0

        def reset(self, **kwargs):
            self.episode += 1
            return np.zeros((5, 18))

        def step(self, actions, weights):
            self.last_info = {
                "tracking_error": np.zeros(5), "progress": np.ones(5),
                "collisions": np.full(5, self.episode == 1),
                "completions": np.full(5, self.episode == 2),
                "departures": np.zeros(5, dtype=bool),
            }
            return np.zeros((5, 18)), np.ones(5), np.ones(5, dtype=bool)

    model = make_model(tmp_path)
    try:
        metrics = evaluate(model, 1, Scene(), eval_episodes=2, max_steps=2)
        assert metrics["collision_rate"] == 0.5
        assert metrics["agent_completion_rate"] == 0.5
        assert metrics["truncation_rate"] == 0
        assert metrics["avg_reward"] == 1
    finally:
        model.writer.close()


def test_cli_runs_and_resumes_at_epoch_boundary(tmp_path):
    from robot_nav.marl_line_train import main

    args = ["--headless", "--device", "cpu", "--epochs", "1",
            "--episodes-per-epoch", "2", "--max-steps", "3",
            "--training-iterations", "2", "--batch-size", "2",
            "--eval-episodes", "1", "--embedding-dim", "8",
            "--save-directory", str(tmp_path), "--log-dir", str(tmp_path / "logs")]
    path = main(args + ["--drop-bce-weight", "0.03", "--drop-bce-margin", "0.4"])
    before = torch.load(path, weights_only=True)
    assert "-drop-bce-" in path.name
    assert before["architecture"]["num_robots"] == 5
    assert before["gradient_steps"] == 2
    path = main(args + ["--epochs", "2", "--resume", str(path)])
    resumed = torch.load(path, weights_only=True)
    assert resumed["gradient_steps"] == 4
    assert resumed["extra_state"]["epoch"] == 2
    assert resumed["extra_state"]["episode"] == 4
    assert len(resumed["replay"]["columns"][0]) == 12
    assert resumed["training_config"]["drop_bce_weight"] == .03
    assert resumed["training_config"]["drop_bce_margin"] == .4
    without_bce = main(args + ["--epochs", "3", "--resume", str(path), "--drop-bce-weight", "0"])
    overridden = torch.load(without_bce, weights_only=True)
    assert overridden["training_config"]["drop_bce_weight"] == 0
    assert overridden["training_config"]["drop_bce_margin"] == .4
    assert overridden["training_config"]["communication_weight"] == .01
    assert without_bce != path
