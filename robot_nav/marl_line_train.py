"""Train a five-agent trajectory policy and communication graph in one run."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from robot_nav.models.MARL.marlTD3.marlTD3 import (
    TD3, TrainingConfig, rng_state, restore_rng_state,
)
from robot_nav.replay_buffer import JointReplayBuffer
from robot_nav.SIM_ENV.marl_line_sim import MARL_LINE_SIM


SCENARIOS = ("configured", "separated", "merging", "overtaking")


def physical_actions(actions):
    velocities = np.array(actions, copy=True)
    velocities[:, 0] = (velocities[:, 0] + 1) / 4
    return velocities


def ablated_adjacency(graph, removal):
    """Evaluation intervention: drop one selected edge per receiver, or all edges."""
    adjacency = graph.gates.detach().bool().clone()
    if removal == "all":
        return torch.zeros_like(adjacency)
    weights = graph.weights.detach()
    present = adjacency.any(-1)
    if removal == "weakest":
        selected = weights.masked_fill(~adjacency, float("inf")).argmin(-1)
    elif removal == "strongest":
        selected = weights.masked_fill(~adjacency, -float("inf")).argmax(-1)
    else:
        raise ValueError("removal must be weakest, strongest or all")
    batch, receiver = present.nonzero(as_tuple=True)
    adjacency[batch, receiver, selected[batch, receiver]] = False
    return adjacency


def evaluate(model, epoch, sim, eval_episodes=10, max_steps=600,
             scenarios=SCENARIOS, seed=1000000, edge_ablation=None):
    """Held-out reproducible scenes; evaluation does not advance training RNG streams."""
    saved_rng = rng_state()
    was_training = model.actor.training
    model.actor.eval()
    rewards_total = 0.0
    collisions = departures = truncations = 0
    tracking, progress, completion = [], [], []
    densities, probabilities, degrees, isolated, multiple, switching, entropies = [], [], [], [], [], [], []
    try:
        for episode in range(eval_episodes):
            np.random.seed(seed + episode)
            state = sim.reset(randomize=True, scenario=scenarios[episode % len(scenarios)])
            previous_graph = None
            collided = departed = ended = False
            for _ in range(max_steps):
                actions, _, weights = model.get_action(state, False)
                if edge_ablation is not None:
                    adjacency = ablated_adjacency(model.last_graph, edge_ablation)
                    actions, _, weights = model.get_action(state, False, adjacency=adjacency)
                graph = model.last_graph
                adjacency = graph.gates[0].detach().cpu().numpy() > 0
                degree = adjacency.sum(-1)
                peers = max(sim.num_robots * (sim.num_robots - 1), 1)
                densities.append(float(adjacency.sum() / peers))
                probabilities.append(float(graph.expected_density.mean()))
                degrees.append(float(degree.mean()))
                isolated.append(float((degree == 0).mean()))
                multiple.append(float((degree >= 2).mean()))
                entropies.append(float(graph.soft_entropy.mean()))
                if previous_graph is not None:
                    switching.append(float(np.count_nonzero(adjacency != previous_graph) / peers))
                previous_graph = adjacency
                state, rewards, terminals = sim.step(physical_actions(actions), weights)
                rewards_total += float(rewards.mean())
                info = sim.last_info
                tracking.extend(info["tracking_error"].tolist())
                collided |= bool(info["collisions"].any())
                departed |= bool(info["departures"].any())
                if terminals.any():
                    ended = True
                    break
            progress.extend(sim.last_info["progress"].tolist())
            completion.extend(sim.last_info["completions"].astype(float).tolist())
            collisions += int(collided)
            departures += int(departed)
            truncations += int(not ended)
    finally:
        model.actor.train(was_training)
        restore_rng_state(saved_rng)
    metrics = {
        "avg_reward": rewards_total / eval_episodes,
        "collision_rate": collisions / eval_episodes,
        "departure_rate": departures / eval_episodes,
        "truncation_rate": truncations / eval_episodes,
        "tracking_rmse": float(np.sqrt(np.mean(np.square(tracking)))),
        "mean_progress": float(np.mean(progress)),
        "agent_completion_rate": float(np.mean(completion)),
        "edge_density": float(np.mean(densities)),
        "mean_connection_probability": float(np.mean(probabilities)),
        "neighbors_per_agent": float(np.mean(degrees)),
        "isolated_fraction": float(np.mean(isolated)),
        "multiple_neighbor_fraction": float(np.mean(multiple)),
        "edge_switch_rate": float(np.mean(switching)) if switching else 0.0,
        "soft_entropy": float(np.mean(entropies)),
    }
    prefix = f"eval_{edge_ablation}" if edge_ablation else "eval"
    for key, value in metrics.items():
        model.writer.add_scalar(f"{prefix}/{key}", value, epoch)
    print(f"Epoch {epoch} ({prefix}): reward {metrics['avg_reward']:.3f}, "
          f"collision rate {metrics['collision_rate']:.1%}, "
          f"tracking RMSE {metrics['tracking_rmse']:.3f}, "
          f"edges {metrics['edge_density']:.1%}, "
           f"mean p {metrics['mean_connection_probability']:.1%}, "
          f"multiple neighbors {metrics['multiple_neighbor_fraction']:.1%}")
    return metrics


def arguments(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--episodes-per-epoch", type=int, default=70)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--training-iterations", type=int, default=80)
    parser.add_argument("--train-every", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--replay-capacity", type=int, default=100000)
    parser.add_argument("--eval-episodes", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-seed", type=int, default=1000000)
    parser.add_argument("--attention", choices=("iga", "g2anet"), default="iga")
    parser.add_argument("--graph-mode", choices=("learned", "full", "none"), default="learned")
    parser.add_argument("--scenario", choices=(*SCENARIOS, "mixed"), default="mixed")
    parser.add_argument("--eval-scenarios", choices=SCENARIOS, nargs="+", default=list(SCENARIOS))
    parser.add_argument("--world", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--embedding-dim", type=int, default=256)
    parser.add_argument("--communication-weight", type=float, default=0.01)
    parser.add_argument("--communication-warmup", type=int, default=10000)
    parser.add_argument("--drop-bce-weight", type=float, default=None,
                        help="IGA drop-only BCE weight (new runs: 0.01; explicit values override resume)")
    parser.add_argument("--drop-bce-margin", type=float, default=None,
                        help="tolerated relative deficit below mean attention (new runs: 0.25; range 0..1)")
    parser.add_argument("--entropy-weight", type=float, default=0.01)
    parser.add_argument("--final-entropy-weight", type=float, default=0.0001)
    parser.add_argument("--entropy-decay-steps", type=int, default=10000)
    parser.add_argument("--policy-freq", type=int, default=2)
    parser.add_argument("--save-directory", type=Path,
                        default=Path("robot_nav/models/MARL/marlTD3/checkpoint"))
    parser.add_argument("--model-name")
    parser.add_argument("--save-every", type=int, default=5, help="epochs, zero disables periodic saves")
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--metrics-file", type=Path, help="append per-epoch JSON metrics")
    parser.add_argument("--resume", type=Path, help="versioned *_training.pth snapshot")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--eval-edge-ablation", choices=("weakest", "strongest", "all"))
    config = parser.parse_args(args)
    positive = ("epochs", "episodes_per_epoch", "max_steps", "training_iterations",
                "train_every", "batch_size", "replay_capacity", "eval_episodes", "embedding_dim")
    if any(getattr(config, name) < 1 for name in positive) or config.save_every < 0:
        parser.error("Training counts must be positive; save-every must be nonnegative")
    if config.seed < 0 or config.eval_seed < 0:
        parser.error("Seeds must be nonnegative")
    if config.eval_only and config.resume is None:
        parser.error("--eval-only requires --resume")
    if config.replay_capacity < config.batch_size:
        parser.error("replay-capacity must be at least batch-size")
    return config


def default_model_name(config, num_robots, training_config):
    auxiliary = ("-drop-bce" if config.attention == "iga" and config.graph_mode == "learned"
                 and training_config.drop_bce_weight > 0 else "")
    return f"{config.attention}-line-{num_robots}-{config.graph_mode}{auxiliary}-seed{config.seed}"


def main(args=None):
    config = arguments(args)
    actor_overrides = {key: getattr(config, key) for key in (
        "drop_bce_weight", "drop_bce_margin")
                       if getattr(config, key) is not None}
    training_config = TrainingConfig(
        communication_weight=config.communication_weight,
        communication_warmup=config.communication_warmup,
        entropy_weight=config.entropy_weight, final_entropy_weight=config.final_entropy_weight,
        entropy_decay_steps=config.entropy_decay_steps, policy_freq=config.policy_freq,
        **actor_overrides)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if config.device == "auto" else config.device
    sim = MARL_LINE_SIM(world_file=config.world, disable_plotting=config.headless)
    model = None
    try:
        name = config.model_name or default_model_name(config, sim.num_robots, training_config)
        model = TD3(sim.state_dim, 2, 1, device, sim.num_robots, attention=config.attention,
                    graph_mode=config.graph_mode, model_name=name, save_directory=config.save_directory,
                    training_config=training_config, embedding_dim=config.embedding_dim,
                    log_dir=config.log_dir)
        replay = JointReplayBuffer(config.replay_capacity, random_seed=config.seed)
        epoch = episode = 0
        # These settings affect the training data/update stream at an epoch boundary.
        run_config = {key: getattr(config, key) for key in (
            "seed", "scenario", "max_steps", "episodes_per_epoch", "train_every",
            "batch_size", "training_iterations")}
        run_config["world_paths"] = sim.base_trajectories.tolist()
        run_config["world_sha256"] = hashlib.sha256(sim.world_file.read_bytes()).hexdigest()
        if config.resume is not None:
            suffix = "_training.pth"
            if not config.resume.name.endswith(suffix):
                raise ValueError("--resume must name a *_training.pth snapshot")
            extra = model.load(config.resume.name[:-len(suffix)], config.resume.parent,
                               replay_buffer=None if config.eval_only else replay)
            epoch, episode = extra.get("epoch", 0), extra.get("episode", 0)
            if not config.eval_only and extra.get("run_config") != run_config:
                raise ValueError("Resume requires matching scene and rollout settings")
            model.training_config = replace(model.training_config, **actor_overrides)
            name = config.model_name or default_model_name(config, sim.num_robots, model.training_config)
            model.model_name = name
        def evaluate_epoch():
            metrics = evaluate(model, epoch, sim, config.eval_episodes, config.max_steps,
                               config.eval_scenarios, config.eval_seed, config.eval_edge_ablation)
            if config.metrics_file:
                config.metrics_file.parent.mkdir(parents=True, exist_ok=True)
                record = dict(epoch=epoch, seed=config.seed, attention=config.attention,
                              graph_mode=config.graph_mode, agents=sim.num_robots,
                              gradient_steps=model.gradient_steps, metrics=metrics,
                              communication_weight=model.training_config.communication_weight,
                              drop_bce_weight=model.training_config.drop_bce_weight,
                              drop_bce_margin=model.training_config.drop_bce_margin,
                              edge_ablation=config.eval_edge_ablation,
                              eval_seed=config.eval_seed, scenarios=config.eval_scenarios)
                with config.metrics_file.open("a") as stream:
                    stream.write(json.dumps(record) + "\n")
            return metrics

        if config.eval_only:
            return evaluate_epoch()
        for epoch in range(epoch + 1, config.epochs + 1):
            for _ in range(config.episodes_per_epoch):
                state = sim.reset(scenario=config.scenario)
                for _ in range(config.max_steps):
                    actions, _, weights = model.get_action(state, True)
                    next_state, rewards, terminals = sim.step(physical_actions(actions), weights)
                    scene_done = terminals.any()
                    replay.add(state, actions, rewards, np.full(sim.num_robots, scene_done), next_state)
                    state = next_state
                    if scene_done:
                        break
                episode += 1
                if episode % config.train_every == 0 and replay.size() >= config.batch_size:
                    model.train(replay, config.training_iterations, config.batch_size)
            evaluate_epoch()
            if config.save_every and epoch % config.save_every == 0:
                model.save(name, config.save_directory, replay,
                           dict(epoch=epoch, episode=episode, run_config=run_config))
        path = model.save(name, config.save_directory, replay,
                          dict(epoch=epoch, episode=episode, run_config=run_config))
        print(f"Saved training snapshot: {path}")
        return path
    finally:
        if model is not None:
            model.writer.close()
        sim.env.end()


if __name__ == "__main__":
    main()
