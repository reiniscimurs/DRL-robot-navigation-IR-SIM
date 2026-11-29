"""Behavioral checks for sparse graph selection and the discrete task gradient."""
from itertools import product
from types import SimpleNamespace

import pytest
import torch

from robot_nav.models.MARL.Attention.iga import Attention, GoalAttentionLayer
from robot_nav.models.MARL.Attention.g2anet import G2ANet
from robot_nav.models.MARL.marlTD3.marlTD3 import (
    Actor, Critic, drop_only_bce_loss, selector_loss,
)


def test_training_graph_is_binary_and_softmax_has_multiple_neighbors():
    torch.manual_seed(12)
    attention = Attention(16, local_state_dim=12)
    observation = torch.randn(2, 5, 18)
    adjacency = torch.zeros(2, 5, 5)
    adjacency[:, 0, 1:4] = 1
    adjacency[:, 2, 4] = 1
    received = []
    hook = attention.message_graph.register_forward_pre_hook(
        lambda module, args: received.append((args[1].clone(), args[2].shape)))
    result = attention(observation, adjacency=adjacency)
    hook.remove()
    graph = result.graph
    assert graph.gates.shape == (2, 5, 5)
    assert graph.weights.shape == (2, 5, 5)
    assert received[0][1] == (8, 10)  # only selected payloads are constructed
    assert received[0][0].shape == (2, 8)
    assert ((graph.gates == 0) | (graph.gates == 1)).all()
    assert not graph.gates.diagonal(dim1=1, dim2=2).any()
    torch.testing.assert_close(graph.weights[adjacency == 0], torch.zeros_like(graph.weights[adjacency == 0]))
    torch.testing.assert_close(graph.weights.sum(-1), (adjacency.sum(-1) > 0).float())
    assert graph.weights[0, 0, 1:4].unique().numel() > 1
    graph.weights[0, 0, 1].backward()
    assert attention.message_graph.attn_score_layer[-1].weight.grad.abs().sum() > 0


def test_no_peer_payload_leaks_through_closed_edges():
    torch.manual_seed(10)
    actor = Actor(2, 16, "iga", local_state_dim=12)
    observation = torch.randn(1, 5, 18)
    adjacency = torch.zeros(1, 5, 5)
    adjacency[0, 0, 1] = 1
    original = actor(observation, adjacency=adjacency).actions
    changed = observation.clone()
    changed[:, 2:, -2:] += 100  # target payloads of disconnected senders
    updated = actor(changed, adjacency=adjacency).actions
    torch.testing.assert_close(original[:, 0], updated[:, 0])
    all_closed = torch.zeros_like(adjacency)
    original = actor(observation, adjacency=all_closed).actions
    changed[:, 1:, :] += 20
    updated = actor(changed, adjacency=all_closed).actions
    torch.testing.assert_close(original[:, 0], updated[:, 0])


def test_attention_empty_and_single_neighbor_are_well_defined():
    layer = GoalAttentionLayer(8, 10, 8)
    nodes, attributes = torch.randn(5, 8), torch.randn(1, 10)
    edges = torch.tensor([[1], [0]])
    _, weights = layer(nodes, edges, attributes)
    torch.testing.assert_close(weights, torch.ones(1))
    output, weights = layer(nodes, edges[:, :0], attributes[:0])
    assert weights.numel() == 0
    torch.testing.assert_close(output, torch.zeros_like(output))


def test_task_signal_reaches_closed_selector_without_regularizers():
    torch.manual_seed(4)
    actor = Actor(2, 16, "iga")
    observation = torch.randn(2, 5, 11)
    output = actor(observation, adjacency=torch.zeros(2, 5, 5))
    # A disconnected sample performs worse than the state-only expected return.
    loss = selector_loss(output.graph, torch.tensor([-1., -2.]), torch.zeros(2))
    loss.backward()
    gradient = actor.attention.hard_encoding.bias.grad
    assert torch.isfinite(gradient).all()
    assert gradient[1] < 0 < gradient[0]  # descent increases connect probability
    assert actor.attention.hard_encoding.weight.grad.abs().sum() > 0
    assert not output.graph.gates.any()


def test_score_function_gradient_matches_exact_graph_expectation():
    logits = torch.tensor([-0.7, 0.3], requires_grad=True)
    gates = torch.tensor(list(product((0., 1.), repeat=2)))
    distribution = torch.distributions.Bernoulli(logits=logits)
    log_prob = distribution.log_prob(gates).sum(-1)
    payoff = 3 * gates[:, 0] - 2 * gates[:, 1] + gates[:, 0] * gates[:, 1]
    exact = -(log_prob.exp() * payoff).sum()
    exact_gradient = torch.autograd.grad(exact, logits, retain_graph=True)[0]
    # Weight all possible sampled score losses by their sampling probability.
    expected_loss = sum(
        log_prob[i].exp().detach() * selector_loss(
            SimpleNamespace(log_prob=log_prob[i:i + 1]), payoff[i:i + 1],
            torch.tensor([0.8]))
        for i in range(len(gates)))
    estimated_gradient = torch.autograd.grad(expected_loss, logits)[0]
    torch.testing.assert_close(estimated_gradient, exact_gradient)


def test_return_training_recovers_useful_edges_and_drops_unhelpful_edges():
    logits = torch.tensor([-3., 1.], requires_grad=True)
    optimizer = torch.optim.SGD([logits], lr=0.5)
    gates = torch.tensor(list(product((0., 1.), repeat=2)))
    before = logits.detach().sigmoid().clone()
    # Tiny task reward: first message useful, second message harmful.
    payoff = 3 * gates[:, 0] - 2 * gates[:, 1]
    for _ in range(35):
        log_prob = torch.distributions.Bernoulli(logits=logits).log_prob(gates).sum(-1)
        baseline = (log_prob.exp().detach() * payoff).sum()
        losses = -(payoff - baseline).detach() * log_prob
        loss = (log_prob.exp().detach() * losses).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert logits.sigmoid()[0] > 0.9 > before[0]
    assert logits.sigmoid()[1] < 0.1 < before[1]


def test_connection_cost_reduces_open_probability():
    attention = Attention(16)
    graph = attention(torch.randn(2, 5, 11)).graph
    graph.expected_density.mean().backward()
    gradient = attention.hard_encoding.bias.grad
    assert gradient[1] > 0 > gradient[0]


@pytest.mark.parametrize("weights,drop", [
    ([.25, .25, .25, .25], [False, False, False, False]),
    ([.70, .20, .08, .02], [False, False, True, True]),
    ([.27, .26, .24, .23], [False, False, False, False]),
    ([.625, .1875, .125, .0625], [False, False, True, True]),
])
def test_drop_bce_only_pushes_flagged_peer_logits_down(weights, drop):
    teacher = torch.full((1, 5, 5), .25)
    teacher.diagonal(dim1=1, dim2=2).zero_()
    teacher[0, 0, 1:] = torch.tensor(weights)
    teacher.requires_grad_(True)
    # Saturated open logits must still get a finite, nonvanishing correction.
    logits = torch.full((1, 5, 5), 100., requires_grad=True)
    loss, mask = drop_only_bce_loss(logits, teacher, margin=.25)
    expected = torch.zeros_like(mask)
    expected[0, 0, 1:] = torch.tensor(drop)
    assert torch.equal(mask, expected)
    assert torch.isfinite(loss)
    loss.backward()
    assert teacher.grad is None
    torch.testing.assert_close(logits.grad[~mask], torch.zeros_like(logits.grad[~mask]))
    torch.testing.assert_close(logits.grad[mask], torch.full_like(logits.grad[mask], 1 / 20))
    # The auxiliary coefficient has the same scale across replay batch sizes.
    repeated, _ = drop_only_bce_loss(logits.detach().repeat(3, 1, 1), teacher.repeat(3, 1, 1), .25)
    torch.testing.assert_close(repeated, loss.detach())


@pytest.mark.parametrize("count", [1, 2, 5])
def test_drop_bce_uniform_teacher_has_zero_loss_and_gradients(count):
    teacher = (~torch.eye(count, dtype=torch.bool)).float().unsqueeze(0) / max(count - 1, 1)
    logits = torch.randn_like(teacher, requires_grad=True)
    loss, mask = drop_only_bce_loss(logits, teacher, .25)
    assert loss.item() == 0
    assert not mask.any()
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits))


def test_drop_bce_reaches_closed_selector_without_training_soft_attention():
    torch.manual_seed(21)
    actor = Actor(2, 16, "iga")
    output = actor(torch.randn(1, 5, 11), adjacency=torch.zeros(1, 5, 5))
    teacher = torch.full((1, 5, 5), .25)
    teacher.diagonal(dim1=1, dim2=2).zero_()
    teacher[0, 0, 1:] = torch.tensor([.70, .20, .08, .02])
    loss, _ = drop_only_bce_loss(output.graph.logits, teacher, .25)
    loss.backward()
    gradient = actor.attention.hard_encoding.bias.grad
    assert gradient[1] > 0 > gradient[0]
    assert not output.graph.gates.any()
    assert all(p.grad is None for p in actor.attention.message_graph.parameters())
    assert all(p.grad is None for p in actor.policy_head.parameters())


def test_full_teacher_is_detached_and_preserves_sparse_actions_and_rng():
    torch.manual_seed(23)
    actor = Actor(2, 16, "iga", local_state_dim=12)
    state = torch.randn(2, 5, 18, requires_grad=True)
    adjacency = torch.zeros(2, 5, 5)
    adjacency[:, 0, 1] = 1
    original = actor(state, adjacency=adjacency)
    received = []
    hook = actor.attention.message_graph.register_forward_pre_hook(
        lambda module, args: received.append((torch.is_grad_enabled(), args[1].shape[1])))
    before_rng = torch.get_rng_state().clone()
    try:
        teacher = actor.attention.full_attention_weights(state)
    finally:
        hook.remove()
    assert received == [(False, 40)]  # all 20 peers in each of two independent scenes
    assert not teacher.requires_grad
    assert not teacher.diagonal(dim1=1, dim2=2).any()
    torch.testing.assert_close(teacher.sum(-1), torch.ones(2, 5))
    torch.testing.assert_close(torch.get_rng_state(), before_rng)
    torch.testing.assert_close(teacher, actor(state, sampling_mode="full").graph.weights)
    after = actor(state, adjacency=adjacency)
    torch.testing.assert_close(after.actions, original.actions)
    torch.testing.assert_close(after.graph.weights, original.graph.weights)
    assert not after.graph.weights[adjacency == 0].any()


@pytest.mark.parametrize("count", [1, 3, 5])
def test_batch_isolation_and_permutation_equivariance(count):
    torch.manual_seed(14)
    attention = Attention(16).eval()
    observations = torch.randn(2, count, 11)
    original = attention(observations)
    separate = torch.cat([attention(scene).features for scene in observations])
    torch.testing.assert_close(original.features, separate)
    permutation = torch.randperm(count)
    permuted = attention(observations[:, permutation])
    torch.testing.assert_close(permuted.features, original.features[:, permutation])
    torch.testing.assert_close(permuted.graph.weights,
                               original.graph.weights[:, permutation][:, :, permutation])
    torch.testing.assert_close(permuted.graph.probabilities,
                               original.graph.probabilities[:, permutation][:, :, permutation])


def test_single_agent_has_zero_finite_graph_statistics():
    attention = Attention(16)
    result = attention(torch.randn(2, 1, 11))
    graph = result.graph
    assert torch.isfinite(result.features).all()
    for statistic in (graph.log_prob, graph.selector_entropy, graph.expected_density, graph.soft_entropy):
        assert torch.equal(statistic, torch.zeros_like(statistic))
    (-graph.log_prob.mean() - graph.selector_entropy.mean()).backward()
    assert torch.isfinite(attention.hard_encoding.bias.grad).all()


def test_explicit_evaluation_mode_is_deterministic_even_while_training():
    attention = Attention(16).train()
    observation = torch.randn(2, 5, 11)
    a = attention(observation, sampling_mode="deterministic")
    b = attention(observation, sampling_mode="deterministic")
    torch.testing.assert_close(a.features, b.features)
    torch.testing.assert_close(a.graph.gates, b.graph.gates)


def test_critic_uses_peer_actions_and_twins_do_not_share_parameters():
    torch.manual_seed(21)
    critic = Critic(2, 16, local_state_dim=12)
    observations = torch.randn(2, 5, 18)
    actions = torch.randn(2, 5, 2, requires_grad=True)
    q1, q2 = critic(observations, actions)
    q1[0, 0].backward()
    assert actions.grad[0, 1:].abs().sum() > 0
    assert actions.grad[1].abs().sum() == 0
    assert not ({id(p) for p in critic.q1.parameters()} & {id(p) for p in critic.q2.parameters()})
    permutation = torch.tensor([4, 1, 3, 0, 2])
    reordered = critic(observations[:, permutation], actions.detach()[:, permutation])
    torch.testing.assert_close(reordered[0], q1[:, permutation])
    torch.testing.assert_close(reordered[1], q2[:, permutation])


def test_g2anet_baseline_receives_trajectory_features_and_uses_pathwise_gradients():
    torch.manual_seed(7)
    attention = G2ANet(16, local_state_dim=12)
    observation = torch.randn(2, 5, 18)
    output = attention(observation, sampling_mode="stochastic")
    assert attention.embedding1.in_features == 12
    assert ((output.graph.gates > 0) & (output.graph.gates < 1)).any()
    output.features.square().mean().backward()
    assert attention.hard_encoding.weight.grad.abs().sum() > 0
    assert not output.graph.log_prob.any()
    deterministic = attention(observation, sampling_mode="deterministic")
    assert ((deterministic.graph.gates == 0) | (deterministic.graph.gates == 1)).all()
