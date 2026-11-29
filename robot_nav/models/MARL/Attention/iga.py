"""Binary graph selection followed by soft attention on the selected graph.

Observations are [position(2), heading(2), local trajectory state, target(2)].
The local state starts with distance, bearing cos/sin and physical linear/angular
velocity. Selection needs basic peer metadata; action computation reads target
payloads only for selected edges. TD3 also uses a detached, full-peer teacher
during actor updates to discourage low-attention connections with auxiliary BCE.
"""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.utils import softmax


DISTANCE_SCALE = 12.0


def batched_observation(observation):
    if observation.ndim == 2:
        observation = observation.unsqueeze(0)
    if observation.ndim != 3 or observation.shape[1] < 1 or observation.shape[2] < 11:
        raise ValueError("Expected observations [B,N,D] or [N,D], with N >= 1 and D >= 11")
    return observation


def normalized_state(observation):
    """Scale world coordinates for the training-only critic and baseline."""
    return torch.cat((observation[..., :2] / DISTANCE_SCALE,
                      observation[..., 2:-2], observation[..., -2:] / DISTANCE_SCALE), -1)


def polar_features(vector, heading):
    distance = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    direction = vector / distance.clamp_min(1e-8)
    cosine = (direction * heading).sum(-1, keepdim=True)
    sine = (heading[..., :1] * direction[..., 1:]
            - heading[..., 1:] * direction[..., :1])
    return torch.cat((distance / DISTANCE_SCALE, cosine, sine), -1)


def hard_edge_features(observation):
    """Seven features per candidate [receiver,sender]; no target payloads."""
    batch, count, _ = observation.shape
    relative = observation[:, None, :, :2] - observation[:, :, None, :2]
    polar = polar_features(relative, observation[:, :, None, 2:4])
    peer = observation[:, None, :, :].expand(batch, count, count, -1)
    return torch.cat((polar, peer[..., 2:4], peer[..., 7:9]), -1)


def selected_edge_features(observation, basic_features, indices):
    """Enrich only selected edges with the sender's target in the receiver frame."""
    batch, receiver, sender = indices
    target_vector = observation[batch, sender, -2:] - observation[batch, receiver, :2]
    target = polar_features(target_vector, observation[batch, receiver, 2:4])
    return torch.cat((basic_features[batch, receiver, sender], target), -1)


def graph_indices(adjacency):
    batch, receiver, sender = adjacency.nonzero(as_tuple=True)
    count = adjacency.shape[1]
    edges = torch.stack((batch * count + sender, batch * count + receiver))
    return (batch, receiver, sender), edges


def entropy_from_attention(weights, target_nodes, num_nodes, eps=1e-10):
    contributions = -(weights * weights.clamp_min(eps).log())
    entropies = weights.new_zeros(num_nodes).index_add(0, target_nodes, contributions)
    counts = weights.new_zeros(num_nodes).index_add(0, target_nodes, torch.ones_like(weights))
    return entropies.sum() / (counts > 0).sum().clamp_min(1)


@dataclass
class GraphDiagnostics:
    """Matrices use [B,receiver,sender]; edge_index uses flattened [src,dst]."""
    logits: torch.Tensor
    probabilities: torch.Tensor
    gates: torch.Tensor
    weights: torch.Tensor
    edge_index: torch.Tensor
    log_prob: torch.Tensor  # joint log probability, one scalar per scene
    selector_entropy: torch.Tensor  # mean binary entropy per scene
    expected_density: torch.Tensor
    soft_entropy: torch.Tensor


@dataclass
class AttentionOutput:
    features: torch.Tensor  # [B,N,2*embedding_dim]
    graph: GraphDiagnostics


class GoalAttentionLayer(nn.Module):
    """Sparse edge-to-node aggregation, normalized over incoming graph edges."""
    def __init__(self, node_dim, edge_dim, out_dim, score_mode="additive"):
        super().__init__()
        self.q = nn.Linear(node_dim, out_dim, bias=False)
        self.k = nn.Linear(edge_dim, out_dim, bias=False)
        self.v = nn.Linear(edge_dim, out_dim)
        self.score_mode = score_mode
        if score_mode == "additive":
            self.attn_score_layer = nn.Sequential(
                nn.Linear(2 * out_dim, out_dim), nn.ReLU(), nn.Linear(out_dim, 1))

    def forward(self, nodes, edge_index, edge_attr, edge_gate=None):
        receiver = edge_index[1]
        query = self.q(nodes)[receiver]
        key = self.k(edge_attr)
        if self.score_mode == "dot":
            value = F.relu(self.v(edge_attr))
            scores = (query * key).sum(-1) / key.shape[-1] ** 0.5
        else:
            key = F.leaky_relu(key)
            value = F.leaky_relu(self.v(edge_attr))
            scores = self.attn_score_layer(torch.cat((query, key), -1)).squeeze(-1)
        weights = softmax(scores, receiver, num_nodes=nodes.shape[0])
        # Only the G2ANet comparison gates after candidate-neighbor softmax.
        if edge_gate is not None:
            weights = weights * edge_gate
        messages = value * weights.unsqueeze(-1)
        output = nodes.new_zeros((nodes.shape[0], value.shape[-1]))
        return output.index_add(0, receiver, messages), weights


class Attention(nn.Module):
    """IGA/IGS: sampled binary topology and within-graph soft attention."""
    relaxed_selection = False

    def __init__(self, embedding_dim, local_state_dim=5):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.embedding1 = nn.Linear(local_state_dim, 128)
        self.embedding2 = nn.Linear(128, embedding_dim)
        self.hard_mlp = nn.Sequential(nn.Linear(embedding_dim + 7, embedding_dim),
                                      nn.ReLU(), nn.Linear(embedding_dim, embedding_dim))
        self.hard_encoding = nn.Linear(embedding_dim, 2)
        nn.init.normal_(self.hard_encoding.weight, std=0.01)
        nn.init.zeros_(self.hard_encoding.bias)
        self.message_graph = GoalAttentionLayer(embedding_dim, 10, embedding_dim)
        self.decode_1 = nn.Linear(2 * embedding_dim, 2 * embedding_dim)
        self.decode_2 = nn.Linear(2 * embedding_dim, 2 * embedding_dim)

    def encode_agent_features(self, features):
        return F.leaky_relu(self.embedding2(F.leaky_relu(self.embedding1(features))))

    def decode(self, features):
        return F.leaky_relu(self.decode_2(F.leaky_relu(self.decode_1(features))))

    @torch.no_grad()
    def full_attention_weights(self, observation):
        """Training-only teacher over all peers, independent of sampled gates."""
        observation = batched_observation(observation)
        batch, count, _ = observation.shape
        nodes = self.encode_agent_features(observation[..., 4:-2])
        peers = (~torch.eye(count, dtype=torch.bool, device=observation.device)).expand(batch, -1, -1)
        indices, edges = graph_indices(peers)
        attributes = selected_edge_features(observation, hard_edge_features(observation), indices)
        _, weights = self.message_graph(nodes.reshape(batch * count, -1), edges, attributes)
        return weights.new_zeros((batch, count, count)).index_put(indices, weights)

    def forward(self, observation, sampling_mode=None, adjacency=None):
        observation = batched_observation(observation)
        batch, count, _ = observation.shape
        mode = sampling_mode or ("stochastic" if self.training else "deterministic")
        if mode not in {"stochastic", "deterministic", "full", "none"}:
            raise ValueError(f"Unknown graph sampling mode: {mode}")
        nodes = self.encode_agent_features(observation[..., 4:-2])
        basic = hard_edge_features(observation)
        receiver = nodes[:, :, None, :].expand(-1, -1, count, -1)
        classes = self.hard_encoding(self.hard_mlp(torch.cat((receiver, basic), -1)))
        logits = classes[..., 1] - classes[..., 0]
        distribution = torch.distributions.Bernoulli(logits=logits)
        peers = (~torch.eye(count, dtype=torch.bool, device=observation.device)).expand(batch, -1, -1)
        denominator = max(count * (count - 1), 1)
        probabilities = distribution.probs * peers

        if adjacency is not None:
            if adjacency.shape != peers.shape or not ((adjacency == 0) | (adjacency == 1)).all():
                raise ValueError("adjacency must be binary with shape [B,N,N]")
            gates = adjacency.detach().to(observation) * peers
        elif mode == "full":
            gates = peers.to(observation)
        elif mode == "none":
            gates = torch.zeros_like(logits)
        elif mode == "deterministic":
            gates = (probabilities > 0.5).to(observation) * peers
        elif self.relaxed_selection:
            gates = F.gumbel_softmax(classes, tau=0.5, hard=False, dim=-1)[..., 1] * peers
        else:
            gates = distribution.sample() * peers

        # Fixed-graph baselines do not optimize a latent selector distribution.
        if mode in {"full", "none"}:
            probabilities = gates
            log_prob = logits.sum((1, 2)) * 0
            selector_entropy = log_prob
        else:
            log_prob = ((distribution.log_prob(gates.detach()) * peers).sum((1, 2))
                        if not self.relaxed_selection else logits.sum((1, 2)) * 0)
            selector_entropy = (distribution.entropy() * peers).sum((1, 2)) / denominator

        # IGA builds attributes and computes softmax ONLY for selected edges.
        selected = peers if self.relaxed_selection else gates.bool()
        indices, edges = graph_indices(selected)
        attributes = selected_edge_features(observation, basic, indices)
        edge_gates = gates[indices] if self.relaxed_selection else None
        messages, weights = self.message_graph(nodes.reshape(batch * count, -1),
                                               edges, attributes, edge_gates)
        dense_weights = torch.zeros_like(logits).index_put(indices, weights)
        # Diagnostic only: no soft-entropy objective that rewards larger degrees.
        normalized = dense_weights / dense_weights.sum(-1, keepdim=True).clamp_min(1e-8)
        per_node_entropy = -(normalized * normalized.clamp_min(1e-8).log()).sum(-1)
        nonempty = dense_weights.sum(-1) > 0
        soft_entropy = per_node_entropy.sum(-1) / nonempty.sum(-1).clamp_min(1)
        features = torch.cat((nodes, messages.reshape(batch, count, -1)), -1)
        features = self.decode(features)
        graph = GraphDiagnostics(logits, probabilities, gates, dense_weights, edges,
                                 log_prob, selector_entropy,
                                 probabilities.sum((1, 2)) / denominator, soft_entropy)
        return AttentionOutput(features, graph)
