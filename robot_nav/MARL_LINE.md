Train five robots on moving spline references from the repository root:

    poetry run python -m robot_nav.marl_line_train --headless --seed 0

The default world, robot_nav/worlds/marl_line_world.yaml, contains five robots
and five trajectories. Each receiver can select any subset of four peers.
A single retained peer correctly gets softmax weight one; two or more retained
peers allow learned relative weighting. There is no minimum-degree constraint.
Zero-neighbor robots continue using their local trajectory policy.

The single-robot entry point robot_nav.rl_line_train remains available.

## Actor and graph

Each observation is [x, y, cos(theta), sin(theta), distance,
cos(projection_angle), sin(projection_angle), linear_velocity, angular_velocity,
tangent_heading_error, lookahead_forward_1, lookahead_left_1, ...,
target_x, target_y]. Velocities use physical units. The target is three arc
units ahead on the reference path. The local encoder receives all local features
between the pose and final target coordinates, including lookahead information.

Hard selection uses the receiver's local embedding and seven pair features:
distance, bearing cosine/sine in the receiver frame, sender heading cosine/sine,
and sender linear/angular velocity. One Bernoulli variable selects each directed
peer edge. Self-edges are excluded. Initial probabilities are near 0.5.

IGA rebuilds a sparse graph from the binary samples. It then constructs the
selected edges' additional features: distance and bearing cosine/sine from the
receiver to the sender's target. Both distance features use the same 12-unit
scale. Soft attention normalizes only over selected incoming edges. The decoder
combines this context with the receiver's own embedding.

Basic metadata must be observable/advertised to discover candidate peers.
Sparsity concerns selected message exchange, not elimination of peer discovery.

Attention returns named features and diagnostics. Probability, gate and weight
matrices have shape [batch, receiver, sender]; sparse indices use flattened
[source, destination]. TD3.get_action returns action, logits and actual message
weights, with the batch dimension removed for a single scene. Plotted edge width
and opacity reflect the actual weights.

## One continuous training procedure

There are no externally supplied connection labels, supervised pretraining,
forced connections or separate training phases. All learned components update
during the same run after initial replay collection. Learned IGA also uses a
drop-only auxiliary BCE whose targets come from its current soft attention.

* Two independent, training-only graph critics use every peer's state and joint
  actions. Their only loss is the twin TD error. Their graph is independent of
  actor connectivity.
* The continuous actor gradient through Q trains the local encoder, selected-edge
  features, soft attention and action decoder.
* A score-function gradient trains the binary selector:
  -stop_gradient(mean_agent_Q - baseline) * log P(graph | state).
  Each replay state supplies one sampled graph. The learned state baseline
  predicts its detached mean-agent Q. Joint log probability includes both
  open and closed decisions.
* Actor regularization adds communication_weight * mean_peer_probability and
  subtracts entropy_weight * mean_binary_entropy. Costs exclude self-edges and
  are zero for a single robot. Soft attention entropy is logged, not optimized.
* On each delayed IGA actor update, a detached teacher computes soft attention
  over all candidate peers. A connection is flagged for dropping when its weight
  is strictly below (1 - drop_bce_margin) / (N - 1). BCE with target zero applies
  only to flagged selector logits; unflagged edges get no auxiliary gradient.
  The BCE sum is divided by the number of candidate peer edges in the batch,
  then multiplied by drop_bce_weight. No positive connection labels are created.

With five robots and the default margin 0.25, the cutoff is 0.1875. Weights
[0.70, 0.20, 0.08, 0.02] flag only the last two peers. Uniform weights
[0.25, 0.25, 0.25, 0.25] produce zero auxiliary loss. All edges, including
unflagged ones, still incur the general connection cost. Empty neighborhoods
remain possible. Low attention is a heuristic teaching signal, not proof that
an edge is unnecessary; navigation and edge-removal evaluation remain essential.

The teacher reads all peer targets from centralized replay under no_grad. It
does not sample gates or produce executed actions. The action pass still builds
the actual sparse graph and normalizes only over selected incoming edges.
The teacher never runs during rollout, target-action computation or evaluation.
Fixed-graph and G2ANet comparisons skip this IGA-specific auxiliary loss.

The score-function estimator avoids differentiating through deleted edges. It
can have substantial variance; critic accuracy and baseline quality matter.
There is no guarantee that a short run learns useful sparse graphs.

Defaults ramp connection cost from zero to 0.01 over 10,000 critic updates and
decay binary entropy weight from 0.01 to 0.0001 over the same interval. These are
starting settings requiring multi-seed validation against navigation performance.
CLI options expose both weights and schedules; TrainingConfig also controls
the usual TD3 settings. A zero communication warmup applies full cost immediately;
zero entropy decay steps keeps the initial entropy coefficient constant.

For a first tuning comparison, hold margin and communication cost fixed and try
--drop-bce-weight 0.03 alongside 0.01 with matched seeds. Compare flagged-edge
probability, evaluation edge density, collisions and completion. If few peers
are flagged, lowering the margin expands the set eligible for the penalty.

The default auxiliary coefficient is --drop-bce-weight 0.01. Set it to zero
to disable the loss and its teacher pass. --drop-bce-margin 0.25 tolerates a
25% deficit below mean peer attention; larger margins flag fewer edges. Its
valid range is [0, 1]. These are experimental defaults requiring validation.
TensorBoard logs train/drop_bce_loss (unweighted), train/drop_bce_weight (effective)
and train/drop_target_fraction (fraction of candidate peer edges flagged).
train/drop_flagged_probability reports their mean connection probability (zero
when no edge is flagged).

Rollout and actor-update graphs are sampled. Target actor graphs are independently
sampled under no_grad. Evaluation thresholds at probability > 0.5 and adds no
action noise. Sampling modes are explicit. Delayed updates use the global critic
update counter across train calls and resumes.

## Scene distribution and rewards

--scenario mixed samples configured crossings, separated paths, merging and
overtaking corridors throughout training. Configured routes weave across several
lanes. Merging routes bend through a common corridor and finish in reverse
lane order, so every pair must pass across the other’s route in the default world.
Interior waypoints and initial poses
also vary. Individual families can be selected with --scenario.

The task reward remains:

    2*v - 0.5*max(distance-0.3,0) - 0.5*max(abs(heading_error)-0.2,0)
        - 0.1*abs(angular_velocity) - 12*clip(1-nearest_peer_distance/5,0,1)^2
        - 100*collision

This proximity term is an environment reward, not a graph label. Joint replay
stores synchronized scenes. Any collision, any agent reaching its endpoint
(within 0.3 units), or any departure from world bounds ends the whole scene.
Time limits truncate and retain bootstrapping. Completion metrics report the
fraction of agents actually at their endpoint when the scene ends.

## Checkpoints and evaluation

New learned IGA runs use names such as iga-line-5-learned-drop-bce-seed0.
Use --model-name to distinguish tuning runs. A versioned snapshot contains actor and
critic targets, all optimizers, the learned baseline, schedule settings and
counters, replay, RNG state and epoch-boundary trainer state.

    poetry run python -m robot_nav.marl_line_train --headless --seed 0 \
      --resume robot_nav/models/MARL/marlTD3/checkpoint/iga-line-5-learned-drop-bce-seed0_training.pth \
      --epochs 120

Resume with matching architecture, seed, world and rollout/update settings.
New runs use version 5 checkpoints. Resume restores training settings. Explicit
--drop-bce-weight and --drop-bce-margin override their saved values.
Snapshots resume at epoch boundaries. CUDA execution may still have nondeterministic kernels.

Held-out evaluation cycles through scene families using fixed separate seeds.
It restores training RNG state afterward. TensorBoard logs tracking RMSE,
collisions, progress, completion, edge density, neighbors per agent, isolation,
multiple-neighbor fraction, edge switching and soft entropy. Pass
--metrics-file results/run.jsonl to append machine-readable epoch summaries.
Evaluation also prints/logs mean connection probability alongside thresholded
edge density: 100% selected edges can occur with probabilities only just above 0.5.

Evaluate a checkpoint with --resume ... --eval-only. Use
--eval-edge-ablation weakest, strongest, or all to remove selected edges
during evaluation. Weakest/strongest remove one selected incoming edge per
receiver. These interventions evaluate usefulness; they do not train the selector.

## Comparisons

Run each setting with the same seeds (at least 0, 1, 2), world, training budget,
evaluation seeds and scenarios:

| Setting | CLI options |
| --- | --- |
| IGA with connection cost and auxiliary BCE | --attention iga --graph-mode learned |
| IGA without auxiliary BCE | --attention iga --graph-mode learned --drop-bce-weight 0 |
| IGA with auxiliary BCE, without connection cost | --attention iga --graph-mode learned --communication-weight 0 |
| IGA without either sparsity penalty | --attention iga --graph-mode learned --communication-weight 0 --drop-bce-weight 0 |
| Fully connected | --attention iga --graph-mode full |
| Local-only control | --attention iga --graph-mode none |
| G2ANet comparison | --attention g2anet --graph-mode learned |

The G2ANet comparison uses the same trajectory features and independent critics.
It retains relaxed Gumbel selection and candidate-neighbor softmax followed by
gate multiplication. Its selector learns by the pathwise action gradient rather
than a score-function loss. It uses deterministic binary gates in evaluation,
so report the resulting training/evaluation difference when comparing it to IGA.

Compare connectivity savings alongside collisions, tracking and progress.
Example acceptance criteria to set before experiments: tracking RMSE within 5%
of the fully connected baseline, no increase in collision rate beyond sampling
uncertainty, and no loss of progress/completion. Fewer edges alone is insufficient.

A short integration run (not a convergence experiment):

    poetry run python -m robot_nav.marl_line_train --headless --device cpu \
      --epochs 1 --episodes-per-epoch 2 --max-steps 8 --training-iterations 2 \
      --batch-size 4 --eval-episodes 2 --embedding-dim 16 \
      --save-directory /tmp/marl-smoke --log-dir /tmp/marl-smoke/logs
