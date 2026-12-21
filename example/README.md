# AutoREC examples

This directory contains progressively more advanced examples for constructing, training,
continuing, evaluating, tuning, and experimentally modifying AutoREC agents. This index
describes only examples that are tracked by Git.

Activate the AutoREC environment and install the package before running an example. Commands
for top-level scripts below assume the current directory is `example/`.

## Choosing an example

| Example | Purpose | Default or typical cost |
|---|---|---|
| [`main.py`](main.py) | Construct the data preparation, environment, and agent directly in Python | Quick mode trains for 50 trials |
| [`main_factory.py`](main_factory.py) | Build the same pipeline from YAML configuration | Defaults to the 50-trial demo configuration |
| [`checkpoint/`](checkpoint/) | Compare continuous, bounded, complete-checkpoint, and model-only continuation | Four controlled 1,000-trial scenarios; intentionally expensive |
| [`hyperparameter_tuning/`](hyperparameter_tuning/) | Run checkpointed full-budget Optuna tuning on Slurm | Potentially expensive HPC workflow |
| [`deadloop_exploration/`](deadloop_exploration/) | Repeat full-budget tuning with both deadloop-mitigation triggers effectively disabled | Potentially expensive HPC workflow |
| [`reward_exploration/`](reward_exploration/) | Compare the standard reward with simplified-circuit and FIM-based complexity penalties | Experimental workflows range from a 50-trial demo to 10,000-trial HPC runs |
| [`x2_range_exploration/`](x2_range_exploration/) | Repeat the reward comparisons with X2-range ECM parameter fitting | Experimental workflows range from a 50-trial demo to 10,000-trial HPC runs |
| [`progressive_exploration/`](progressive_exploration/) | Compare the same reward variants with three cumulative spectrum windows | Experimental workflows range from a 50-trial demo to 10,000-trial HPC runs |

## Direct Python construction

[`main.py`](main.py) demonstrates the individual AutoREC APIs without a YAML configuration:

1. Load and validate an EIS dataset.
2. Construct `EIS_ECM_Env`.
3. Construct and train `DDQN_ECM`.
4. Evaluate a deterministic sample and save the results.

The script defaults to `RUN_MODE = "quick"`, which trains for 50 trials. Edit `RUN_MODE` in
the script to select its longer hard-coded workflow.

```bash
python main.py
```

## Configuration-driven training

[`main_factory.py`](main_factory.py) demonstrates the recommended configuration-driven
pipeline. With no arguments it uses
`configs_yaml/examples/demo_pipeline_config.yaml`, which trains for 50 trials:

```bash
python main_factory.py
```

Select another configuration explicitly when needed:

```bash
python main_factory.py \
  --config ../configs_yaml/examples/pipeline_config.yaml \
  --run-mode full
```

`--run-mode` controls the evaluation sample size; training length comes from
`agent.num_trials` in the selected YAML file. The standard `pipeline_config.yaml` is the
long-training configuration and currently specifies 10,000 trials.

## Checkpoint equivalence experiment

The [`checkpoint/`](checkpoint/) workflow compares a continuous 1,000-trial run with retained
same-process sessions, complete-checkpoint fresh processes, and deliberately incomplete
model-only restarts. It includes tools that compare complete state and run fresh-process agent
evaluation with exact equality checks where equality is expected.

See [`checkpoint/README.md`](checkpoint/README.md) for commands, output structure, comparison
categories, and reproducibility limitations.

## Full-budget hyperparameter tuning

The [`hyperparameter_tuning/`](hyperparameter_tuning/) workflow uses Optuna, Slurm, and
complete checkpoints. Every candidate trains for the configured 10,000-trial budget and is
evaluated once on separate validation data. It supports:

- direct orchestration from a login node;
- separate training, validation, and held-out test datasets;
- periodic recovery checkpoints for interrupted candidate jobs;
- final objective-component and Optuna reports.

See [`hyperparameter_tuning/readme.md`](hyperparameter_tuning/readme.md) for configuration,
cluster requirements, recovery behavior, and submission commands. Its dedicated dataset
pickle files are included in `hyperparameter_tuning/data/`.

## Deadloop-mitigation exploration

The [`deadloop_exploration/`](deadloop_exploration/) workflow is a controlled copy of the
full-budget tuning example. Its only training-configuration difference is that both deadloop
thresholds are set far above the episode action cap, preventing continuous and latent
deadloop mitigation from changing the next action. It retains the same datasets, search
space, tuning objective, checkpoint recovery, and Slurm orchestration so results can be
compared with the standard tuning workflow. See
[`deadloop_exploration/readme.md`](deadloop_exploration/readme.md) for commands and caveats.

## Reward exploration

The [`reward_exploration/`](reward_exploration/) collection provides four isolated,
configuration-driven workflows, each with both a single full-training job and a
full-budget tuning workflow with periodic recovery checkpoints:

- the standard AutoREC reward as a baseline;
- component-count and depth penalties calculated after circuit simplification;
- a discrete penalty based on weak Fisher information matrix (FIM) directions in the
  simplified circuit; and
- a bounded continuous penalty based on the same normalized FIM spectrum.

Use identical configurations, datasets, seeds, run modes, and execution environments when
comparing these methods. The included tests validate the reward calculations and workflow
mechanics, but they do not demonstrate that one reward produces better circuits or training
performance. See [`reward_exploration/README.md`](reward_exploration/README.md) for the
formulas, local commands, HPC workflow, and scientific validation caveats.

## X2-range fitting exploration

The [`x2_range_exploration/`](x2_range_exploration/) collection repeats all four reward
cases while replacing the log-B residual used for ECM parameter fitting with real and
imaginary residuals normalized by their respective measured impedance ranges. It retains
AutoREC's standard fitting bounds, restart schedule, convergence metric, rewards, datasets,
checkpointing, tuning, and evaluation workflows. The implementation is example-local and
does not change AutoREC's default fitting behavior. See
[`x2_range_exploration/README.md`](x2_range_exploration/README.md) for the exact objective,
commands, and comparison constraints.

## Progressive reward exploration

The [`progressive_exploration/`](progressive_exploration/) collection repeats the four
reward cases with three cumulative high-to-low-frequency windows. All cases share the same
window selector, fixed-size observation encoder, stage-transition policy, data, and
checkpointed tuning infrastructure. Physical circuit fitting still uses every original
measurement selected for the active window; interpolation is limited to the neural-network
observation.

This workflow changes both the reward experiment and the spectrum-presentation schedule,
so equal trial counts do not guarantee equal compute relative to the full-spectrum cases.
See [`progressive_exploration/README.md`](progressive_exploration/README.md) for commands,
configuration, checkpoint behavior, and comparison limitations.

## Runtime expectations

Several workflows initialize AutoEIS/Julia, TensorFlow, and numerical thread pools. Their
runtime setup should occur before importing the scientific stack, as shown in the scripts.
Real training and circuit fitting can be substantially slower than CLI or unit-test checks.
Use demo configurations for smoke tests and the long configurations only for deliberate
training runs.
