Run multi-robot line following from the repository root:

```bash
python -m robot_nav.marl_line_train --headless
```

The existing single-robot entry point `robot_nav.rl_line_train` remains available.
Edit `worlds/marl_line_world.yaml` to set the robot count and one reference path
per robot. References use the same `SplineTrajectory` interpolation and
lookahead distances as the single-robot trainer. Interior waypoints and initial
poses vary on training resets; evaluation uses the configured paths and poses.

The shared MARL TD3 actor produces all robot actions in one call. Both actor and
critic exchange peer information only through the existing IGA geometry and
attention edges. Each policy head receives its own encoding plus its IGA output;
there is no flattened global-state or joint-action input to the policy or critic.

Each observation is `[x, y, cos(theta), sin(theta), distance, cos(projection_angle),
sin(projection_angle), linear_velocity, angular_velocity, tangent_heading_error,
lookahead_forward_1, lookahead_left_1, ..., target_x, target_y]`.
The target is three arc units ahead and occupies IGA's existing goal fields.
The local encoder includes heading error and lookahead points; peer messages
retain IGA's existing pose, velocity and target geometry. Original 11-feature
IGA observations and checkpoints keep their original encoder dimensions.
Line-following checkpoints have a larger input encoder and are saved as
`IGA-line` under the existing MARL checkpoint directory.

`JointReplayBuffer` stores entire synchronized scene transitions. Rewards use
the original tracking formula with a 20-point collision penalty. Any collision,
path completion (within 0.3 of the endpoint), or departure from world bounds
ends the scene for all robots and marks all agents terminal. Step limits truncate
the episode and retain bootstrapping. Collision mode is unobstructed so IRSim
reports collisions while this wrapper controls episode termination.

Evaluation disables exploration and stochastic IGA edge selection. Training
keeps IGA Gumbel sampling with learned connections. Metrics and
checkpoint cadence follow MARL TD3; a final checkpoint is saved on completion.
Useful quick-run options include `--epochs`, `--episodes-per-epoch`,
`--max-steps`, `--training-iterations`, `--batch-size`, and `--eval-episodes`.

Connection learning uses no BCE or distance-based labels. During training every
peer edge is evaluated and its message is multiplied by its Gumbel gate after
softmax, without renormalization. Evaluation thresholds gates at 0.5 while
preserving that attention normalization. Displayed connection strengths include
the gate. Selector logits returned by IGA are open-minus-closed log-odds.

The actor minimizes `-Q + communication_weight * mean_peer_probability
- entropy_weight * entropy`. The critic minimizes TD error minus the entropy
bonus and has no communication cost. Entropy includes binary selector entropy
and soft attention entropy over candidate peers. Defaults ramp actor cost from
zero to 0.01 over 1,000 gradient steps and decay entropy from 0.01 to zero over
10,000 steps. `TD3.train` exposes `communication_weight`, `communication_warmup`,
`entropy_weight`, `entropy_decay_steps`, and `final_entropy_weight`. Schedules
persist across training calls within a run; loading weights starts them afresh.
These starting values require validation in a full training run.

Displayed training and evaluation show connection lines using the actor's actual
`gate * soft_attention` weights. Thicker, more opaque lines indicate stronger
connections; the color identifies the receiving robot. Opposite directions are
slightly offset to keep both visible. Closed connections are hidden, and the
lines refresh alongside the existing projection and lookahead markers.

## Interactive validator

Draw paths for any number of robots and watch a trained policy follow them:

```bash
python -m robot_nav.marl_line_web                  # browser, http://localhost:8765
python -m robot_nav.marl_line_validate             # desktop window
python -m robot_nav.marl_line_validate --random 5  # desktop, 5 random curves
```

Each path you draw adds one robot. Robots start on their path's first point,
facing along it, and the policy drives them until you exit the run. A robot
that finishes, collides or leaves the world stops in place and stays visible
to the others; the clock stops once every robot has stopped. On exit the paths
remain for editing and a per-robot report is printed.

| Key | Action |
|---|---|
| drag | add a robot |
| right-click a path | remove it |
| `r` | random curves, keeping the robot count |
| `z` | undo the last path |
| `c` | remove all paths |
| `enter` | run |
| `esc` | exit the run |

By default the newest actor checkpoint in the MARL checkpoint directory is
loaded; `--model IGA-line` or a `.pth` path picks another and
`--checkpoint-dir` changes the folder. In the browser, the model name in the
header lists that folder's checkpoints and loads any `.pth` by path.

Random curves are six-waypoint random walks, 25-50 m long, turning at most
0.6 rad per segment, with starts and ends at least 3 m apart; `--seed N` makes
them reproducible. The IGA actor accepts any number of robots, so scenes larger
than the training scene test scalability. The validator loads only the actor
and runs it deterministically, with exploration noise off and IGA gates
thresholded as in evaluation. The desktop window needs a matplotlib GUI
backend (`pip install PyQt6`, plus `libxcb-cursor0` on X11).
