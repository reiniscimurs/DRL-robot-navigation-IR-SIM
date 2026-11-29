"""TD3 motion control with a return-trained stochastic communication graph."""
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import math
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from robot_nav.models.MARL.Attention.g2anet import G2ANet
from robot_nav.models.MARL.Attention.iga import (
    Attention, GraphDiagnostics, GoalAttentionLayer, batched_observation,
    graph_indices, hard_edge_features, normalized_state, selected_edge_features,
)


@dataclass
class TrainingConfig:
    discount: float = 0.99
    tau: float = 0.005
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    policy_freq: int = 2
    communication_weight: float = 0.01
    communication_warmup: int = 10000
    drop_bce_weight: float = 0.01
    drop_bce_margin: float = 0.25
    entropy_weight: float = 0.01
    final_entropy_weight: float = 0.0001
    entropy_decay_steps: int = 10000
    max_grad_norm: float = 7.0

    def __post_init__(self):
        for name, value in asdict(self).items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not 0 <= self.discount <= 1 or not 0 < self.tau <= 1:
            raise ValueError("discount must be in [0,1] and tau in (0,1]")
        if not 0 <= self.drop_bce_margin <= 1:
            raise ValueError("drop_bce_margin must be in [0,1]")
        for name in ("policy_freq", "communication_warmup", "entropy_decay_steps"):
            if not isinstance(getattr(self, name), int):
                raise ValueError(f"{name} must be an integer")
        if self.policy_freq < 1 or self.max_grad_norm <= 0:
            raise ValueError("policy_freq and max_grad_norm must be positive")

    def weights(self, steps):
        ramp = min(steps / self.communication_warmup, 1) if self.communication_warmup else 1
        decay = min(steps / self.entropy_decay_steps, 1) if self.entropy_decay_steps else 0
        return (self.communication_weight * ramp,
                self.entropy_weight + decay * (self.final_entropy_weight - self.entropy_weight))


@dataclass
class ActorOutput:
    actions: torch.Tensor  # [B,N,A]
    graph: GraphDiagnostics


class Actor(nn.Module):
    def __init__(self, action_dim, embedding_dim, attention, local_state_dim=5,
                 graph_mode="learned"):
        super().__init__()
        if attention not in {"iga", "igs", "g2anet"}:
            raise ValueError("unknown attention mechanism in Actor")
        if graph_mode not in {"learned", "full", "none"}:
            raise ValueError("graph_mode must be learned, full or none")
        encoder = G2ANet if attention == "g2anet" else Attention
        self.attention = encoder(embedding_dim, local_state_dim)
        self.graph_mode = graph_mode
        self.policy_head = nn.Sequential(
            nn.Linear(embedding_dim * 2, 400), nn.LeakyReLU(),
            nn.Linear(400, 300), nn.LeakyReLU(), nn.Linear(300, action_dim), nn.Tanh())

    def forward(self, obs, sampling_mode="stochastic", adjacency=None):
        mode = sampling_mode if self.graph_mode == "learned" else self.graph_mode
        # Explicit adjacency is also available for controlled edge-removal studies.
        encoded = self.attention(obs, sampling_mode=mode, adjacency=adjacency)
        return ActorOutput(self.policy_head(encoded.features), encoded.graph)


class QNetwork(nn.Module):
    """Training-only full-peer graph critic, conditioned on ALL joint actions."""
    def __init__(self, state_dim, action_dim, embedding_dim):
        super().__init__()
        self.node_encoder = nn.Sequential(nn.Linear(state_dim + action_dim, 128),
                                          nn.LeakyReLU(), nn.Linear(128, embedding_dim),
                                          nn.LeakyReLU())
        self.messages = GoalAttentionLayer(embedding_dim, 10 + embedding_dim, embedding_dim)
        self.head = nn.Sequential(nn.Linear(2 * embedding_dim, 400), nn.LeakyReLU(),
                                  nn.Linear(400, 300), nn.LeakyReLU(), nn.Linear(300, 1))

    def forward(self, state, action):
        state = batched_observation(state)
        batch, count, _ = state.shape
        action = action.reshape(batch, count, -1)
        nodes = self.node_encoder(torch.cat((normalized_state(state), action), -1))
        peers = (~torch.eye(count, dtype=torch.bool, device=state.device)).expand(batch, -1, -1)
        indices, edges = graph_indices(peers)
        attributes = selected_edge_features(state, hard_edge_features(state), indices)
        # A sender's encoding includes its state and its current proposed action.
        attributes = torch.cat((attributes, nodes[indices[0], indices[2]]), -1)
        context, _ = self.messages(nodes.reshape(batch * count, -1), edges, attributes)
        return self.head(torch.cat((nodes, context.reshape(batch, count, -1)), -1))


class Critic(nn.Module):
    """Independent twin graph critics; neither learns a communication selector."""
    def __init__(self, action_dim, embedding_dim, attention="iga", local_state_dim=5):
        super().__init__()
        self.q1 = QNetwork(local_state_dim + 6, action_dim, embedding_dim)
        self.q2 = QNetwork(local_state_dim + 6, action_dim, embedding_dim)

    def forward(self, state, action):
        return self.q1(state, action), self.q2(state, action)


class SceneBaseline(nn.Module):
    """State-only, permutation-invariant variance reduction for graph selection."""
    def __init__(self, state_dim):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(state_dim, 128), nn.LeakyReLU(),
                                    nn.Linear(128, 128), nn.LeakyReLU())
        self.decode = nn.Sequential(nn.Linear(128, 128), nn.LeakyReLU(), nn.Linear(128, 1))

    def forward(self, state):
        return self.decode(self.encode(normalized_state(state)).mean(1)).squeeze(-1)


def selector_loss(graph, scene_q, baseline):
    """Both connect and disconnect samples receive credit; baseline is independent of G."""
    advantage = (scene_q - baseline).detach()
    return -(advantage * graph.log_prob).mean()


def drop_only_bce_loss(logits, teacher_weights, margin):
    """Penalize below-mean peers; all other logits receive no auxiliary gradient.

    A margin of 0.25 tolerates weights down to 75% of the peer mean. Average
    over all candidate peer edges, so fewer confident targets mean less pressure.
    """
    batch, count, _ = logits.shape
    peers = (~torch.eye(count, dtype=torch.bool, device=logits.device)).expand_as(logits)
    cutoff = (1 - margin) / max(count - 1, 1)
    drop_mask = peers & (teacher_weights.detach() < cutoff)
    flagged = logits[drop_mask]
    loss = F.binary_cross_entropy_with_logits(flagged, torch.zeros_like(flagged), reduction="sum")
    return loss / max(batch * count * (count - 1), 1), drop_mask


def rng_state():
    numpy_state = np.random.get_state()
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "numpy": (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
        "python": random.getstate(),
    }


def restore_rng_state(state):
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
    numpy_state = state["numpy"]
    np.random.set_state((numpy_state[0], np.array(numpy_state[1], dtype=np.uint32),
                         *numpy_state[2:]))
    random.setstate(state["python"])


class TD3:
    """One continuous run: TD critics, continuous actor gradient and discrete graph gradient."""
    CHECKPOINT_VERSION = 5

    def __init__(
        self, state_dim, action_dim, max_action, device, num_robots,
        lr_actor=1e-4, lr_critic=3e-4, save_every=0, load_model=False,
        save_directory=Path("robot_nav/models/MARL/marlTD3/checkpoint"),
        model_name="marlTD3", load_model_name=None,
        load_directory=Path("robot_nav/models/MARL/marlTD3/checkpoint"),
        attention="igs", graph_mode="learned", training_config=None,
        embedding_dim=256, log_dir=None,
    ):
        self.device = torch.device(device)
        self.num_robots = num_robots
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_action = max_action
        self.architecture = dict(state_dim=state_dim, action_dim=action_dim,
                                 num_robots=num_robots, attention=attention,
                                 graph_mode=graph_mode, embedding_dim=embedding_dim,
                                 max_action=max_action)
        self.actor = Actor(action_dim, embedding_dim, attention, state_dim - 6, graph_mode).to(self.device)
        self.critic = Critic(action_dim, embedding_dim, attention, state_dim - 6).to(self.device)
        self.baseline = SceneBaseline(state_dim).to(self.device)
        self.actor_target = deepcopy(self.actor).requires_grad_(False)
        self.critic_target = deepcopy(self.critic).requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr_critic)
        self.baseline_optimizer = torch.optim.Adam(self.baseline.parameters(), lr=lr_critic)
        self.training_config = training_config or TrainingConfig()
        self.gradient_steps = 0
        self.actor_updates = 0
        self.iter_count = 0
        self.save_every = save_every
        self.model_name = model_name
        self.save_directory = Path(save_directory)
        self.writer = SummaryWriter(log_dir=log_dir, comment=model_name)
        self.last_graph = None
        if load_model:
            self.load(load_model_name or model_name, load_directory)

    @torch.no_grad()
    def get_action(self, obs, add_noise=False, adjacency=None):
        """Rollout samples graphs; evaluation is deterministic regardless of module mode."""
        state = torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=self.device)
        output = self.actor(state, sampling_mode="stochastic" if add_noise else "deterministic",
                            adjacency=adjacency)
        self.last_graph = output.graph
        actions = output.actions.cpu().numpy() * self.max_action
        if add_noise:
            scale = np.full(self.action_dim, 0.5)
            if self.action_dim > 1:
                scale[1] = 0.125
            actions = np.clip(actions + np.random.normal(size=actions.shape) * scale,
                              -self.max_action, self.max_action)
        if state.ndim == 2:
            return actions[0], output.graph.logits[0], output.graph.weights[0]
        return actions, output.graph.logits, output.graph.weights

    def act(self, state):
        actions, logits, weights = self.get_action(state, False)
        return actions.flatten(), logits, weights

    def train(self, replay_buffer, iterations, batch_size, **overrides):
        """Optional TrainingConfig field overrides persist and are saved in checkpoints."""
        if iterations < 0 or batch_size < 1:
            raise ValueError("iterations must be nonnegative and batch_size positive")
        if overrides:
            self.training_config = replace(self.training_config, **overrides)
        config = self.training_config
        if iterations == 0 or replay_buffer.size() == 0:
            return {}
        # Fixed graphs and G2ANet do not use IGA's score estimator or auxiliary teacher.
        learned_iga = (self.actor.graph_mode == "learned"
                       and not self.actor.attention.relaxed_selection and self.num_robots > 1)
        drop_weight = config.drop_bce_weight if learned_iga else 0.0
        totals = {}

        def record(**values):
            for key, value in values.items():
                totals.setdefault(key, []).append(float(value))

        for _ in range(iterations):
            arrays = replay_buffer.sample_batch(batch_size)
            state, action, reward, done, next_state = [
                torch.as_tensor(x, dtype=torch.float32, device=self.device) for x in arrays]
            batch = state.shape[0]
            state = state.reshape(batch, self.num_robots, self.state_dim)
            next_state = next_state.reshape_as(state)
            action = action.reshape(batch, self.num_robots, self.action_dim)
            reward = reward.reshape(batch, self.num_robots, 1)
            done = done.reshape_as(reward)

            with torch.no_grad():
                target = self.actor_target(next_state, sampling_mode="stochastic")
                next_action = target.actions * self.max_action
                noise = (torch.randn_like(next_action) * config.policy_noise).clamp(
                    -config.noise_clip, config.noise_clip)
                next_action = (next_action + noise).clamp(-self.max_action, self.max_action)
                next_q1, next_q2 = self.critic_target(next_state, next_action)
                target_q = reward + config.discount * (1 - done) * torch.minimum(next_q1, next_q2)
            q1, q2 = self.critic(state, action)
            critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
            self.critic_optimizer.zero_grad(set_to_none=True)
            critic_loss.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), config.max_grad_norm)
            self.critic_optimizer.step()
            self.critic_optimizer.zero_grad(set_to_none=True)
            self.gradient_steps += 1
            record(critic_loss=critic_loss.detach(), target_q=target_q.mean())

            # Global cadence survives short train() calls and checkpoint resumes.
            if self.gradient_steps % config.policy_freq:
                continue
            cost_weight, entropy_weight = config.weights(self.gradient_steps)
            self.critic.requires_grad_(False)
            try:
                output = self.actor(state, sampling_mode="stochastic")
                scene_q = self.critic.q1(state, output.actions * self.max_action).mean((1, 2))
                baseline = self.baseline(state)
                gate_loss = selector_loss(output.graph, scene_q, baseline)
                policy_loss = -scene_q.mean()
                drop_loss = scene_q.new_zeros(())
                drop_fraction = scene_q.new_zeros(())
                drop_probability = scene_q.new_zeros(())
                if drop_weight > 0:
                    teacher_weights = self.actor.attention.full_attention_weights(state)
                    drop_loss, drop_mask = drop_only_bce_loss(
                        output.graph.logits, teacher_weights, config.drop_bce_margin)
                    drop_fraction = drop_mask.sum() / (batch * self.num_robots * (self.num_robots - 1))
                    drop_probability = (output.graph.probabilities.detach()[drop_mask].sum()
                                        / drop_mask.sum().clamp_min(1))
                actor_loss = (policy_loss + gate_loss
                              + cost_weight * output.graph.expected_density.mean()
                              + drop_weight * drop_loss
                              - entropy_weight * output.graph.selector_entropy.mean())
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), config.max_grad_norm)
                self.actor_optimizer.step()
            finally:
                self.critic.requires_grad_(True)
            baseline_loss = F.mse_loss(baseline, scene_q.detach())
            self.baseline_optimizer.zero_grad(set_to_none=True)
            baseline_loss.backward()
            nn.utils.clip_grad_norm_(self.baseline.parameters(), config.max_grad_norm)
            self.baseline_optimizer.step()
            self.actor_updates += 1
            with torch.no_grad():
                for online, target in ((self.actor, self.actor_target), (self.critic, self.critic_target)):
                    for param, target_param in zip(online.parameters(), target.parameters()):
                        target_param.lerp_(param, config.tau)
            graph = output.graph
            degree = (graph.gates.detach() > 0).sum(-1).float()
            record(actor_loss=actor_loss.detach(), policy_loss=policy_loss.detach(),
                   selector_loss=gate_loss.detach(), baseline_loss=baseline_loss.detach(),
                   drop_bce_loss=drop_loss.detach(), drop_bce_weight=drop_weight,
                   drop_target_fraction=drop_fraction, drop_flagged_probability=drop_probability,
                   advantage_std=(scene_q - baseline).detach().std(unbiased=False),
                   expected_density=graph.expected_density.detach().mean(),
                   active_edges=degree.sum(-1).mean(), isolated_fraction=(degree == 0).float().mean(),
                   multiple_neighbor_fraction=(degree >= 2).float().mean(),
                   selector_entropy=graph.selector_entropy.detach().mean(),
                   soft_entropy=graph.soft_entropy.detach().mean(),
                   communication_weight=cost_weight, entropy_weight=entropy_weight)

        self.iter_count += 1
        metrics = {key: sum(values) / len(values) for key, values in totals.items()}
        for key, value in metrics.items():
            self.writer.add_scalar(f"train/{key}", value, self.gradient_steps)
        if self.save_every > 0 and self.iter_count % self.save_every == 0:
            self.save(self.model_name, self.save_directory, replay_buffer=replay_buffer)
        return metrics

    def save(self, filename, directory, replay_buffer=None, extra_state=None):
        """Versioned, atomic training snapshot including schedules, optimizers and RNG."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "version": self.CHECKPOINT_VERSION, "architecture": self.architecture,
            "training_config": asdict(self.training_config),
            "gradient_steps": self.gradient_steps, "actor_updates": self.actor_updates,
            "iter_count": self.iter_count, "rng": rng_state(), "extra_state": extra_state or {},
        }
        for name in ("actor", "actor_target", "critic", "critic_target", "baseline",
                     "actor_optimizer", "critic_optimizer", "baseline_optimizer"):
            checkpoint[name] = getattr(self, name).state_dict()
        if replay_buffer is not None:
            # Tensor-only serialization permits weights_only=True on loading.
            checkpoint["replay"] = {
                "capacity": replay_buffer.buffer_size,
                "columns": [torch.as_tensor(np.stack(column))
                            for column in zip(*replay_buffer.buffer)],
            }
        path = directory / f"{filename}_training.pth"
        temporary = path.with_suffix(".tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(path)
        return path

    def load(self, filename, directory, replay_buffer=None, restore_rng=True):
        path = Path(directory) / f"{filename}_training.pth"
        if not path.exists():
            raise FileNotFoundError(f"{path}: this architecture requires a versioned training "
                                    "snapshot; legacy weight-only checkpoints are incompatible")
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        if checkpoint.get("version") != self.CHECKPOINT_VERSION:
            raise ValueError("Unsupported training checkpoint version")
        if checkpoint["architecture"] != self.architecture:
            raise ValueError("Checkpoint architecture does not match this model")
        for name in ("actor", "actor_target", "critic", "critic_target", "baseline",
                     "actor_optimizer", "critic_optimizer", "baseline_optimizer"):
            getattr(self, name).load_state_dict(checkpoint[name])
        self.training_config = TrainingConfig(**checkpoint["training_config"])
        for name in ("gradient_steps", "actor_updates", "iter_count"):
            setattr(self, name, checkpoint[name])
        if replay_buffer is not None:
            if "replay" not in checkpoint:
                raise ValueError("Checkpoint does not contain replay for a full training resume")
            replay_buffer.clear()
            replay_buffer.buffer_size = checkpoint["replay"]["capacity"]
            for entry in zip(*checkpoint["replay"]["columns"]):
                replay_buffer.add(*(v.cpu().numpy() for v in entry))
        if restore_rng:
            restore_rng_state(checkpoint["rng"])
        return checkpoint["extra_state"]

    def prepare_state(self, poses, distance, cos, sin, collision, action, goal_positions):
        """Legacy point-navigation adapter; velocities now consistently use physical units."""
        states = []
        for i in range(self.num_robots):
            px, py, theta = poses[i]
            state = [px, py, np.cos(theta), np.sin(theta), distance[i] / 17,
                     cos[i], sin[i], *action[i], *goal_positions[i]]
            if len(state) != self.state_dim:
                raise ValueError(f"State length mismatch: expected {self.state_dim}, got {len(state)}")
            states.append(state)
        return states, list(collision)
