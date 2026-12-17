# Advanced examples

The repository contains small Python entry points in `example/` in addition to
the maintained {doc}`notebook tutorials <../tutorials/index>`. Read each script
and configuration before running it: examples perform real fitting or training
and may write substantial output.

## Direct and factory-based pipelines

- [`example/main.py`](https://github.com/AUTODIAL/AutoREC/blob/main/example/main.py)
  constructs components directly.
- [`example/main_factory.py`](https://github.com/AUTODIAL/AutoREC/blob/main/example/main_factory.py)
  builds the configured pipeline through the factory.

These are development examples rather than stable command-line interfaces. For
new automation, prefer the documented {doc}`CLI <cli>` or the public
{doc}`factory API <../api/factory>`.

## Continuous and checkpoint-resumed training

`example/checkpoint/` contains named scenarios for comparing one continuous
training run with retained same-process sessions and complete-checkpoint
fresh-process sessions. A model-only restart scenario demonstrates why restoring
a `.keras` file is not equivalent to restoring training state. The workflow also
provides exact persisted-state and greedy-evaluation comparison reports. Run
these examples from the repository root in the active environment, and review
the deterministic CPU requirements in the
{doc}`checkpoint guide <checkpointing>` first.

## Progressive-spectrum training with checkpoints

`example/progressive_checkpoint/` provides paired progressive and ordinary
full-spectrum YAML configurations plus small wrappers around the public CLI. It
demonstrates progressive training, automatic and explicit checkpoint resume,
progressive evaluation, and recovery of the original behavior by omitting the
optional progressive section.

The example uses a small trial count for workflow inspection, but it performs
real fitting and is not a scientific benchmark. Follow its
[`README.md`](https://github.com/AUTODIAL/AutoREC/blob/main/example/progressive_checkpoint/README.md)
for exact commands and output locations.

## Hyperparameter tuning on Slurm

[`example/hyperparameter_tuning/`](https://github.com/AUTODIAL/AutoREC/tree/main/example/hyperparameter_tuning)
contains an Optuna workflow that generates configurations, submits Slurm jobs,
waits for batches, and scores their outputs. Every candidate runs to the full
budget configured in `base_config.yaml`; periodic checkpoints let a resubmitted
candidate continue after an interrupted job. Run the orchestrator on the login
node. It has extra requirements in its own `requirements.txt` and
cluster-specific job-script assumptions in `tuning_utils.py`.

Treat this workflow as a template requiring review for your scheduler,
partitions, environment modules, filesystem, resource limits, and accounting.
Run its smallest dry/controlled case before scheduling a sweep. Hyperparameter
search can consume substantial compute and does not by itself validate
generalization; preserve held-out evaluation data and report the search space
and selection procedure.

The example's own
[`readme.md`](https://github.com/AUTODIAL/AutoREC/blob/main/example/hyperparameter_tuning/readme.md)
documents its arguments and output layout.

## Deadloop-mitigation exploration

[`example/deadloop_exploration/`](https://github.com/AUTODIAL/AutoREC/tree/main/example/deadloop_exploration)
is a controlled copy of the full-budget tuning workflow in which both deadloop-mitigation
thresholds are fixed above the episode action cap. This prevents the training-only mitigation
policy from changing the next action while preserving the standard datasets, search space,
tuning objective, checkpoint behavior, and Slurm orchestration.

Use this example for a controlled comparison with the standard tuning workflow, not as a
general recommendation to disable deadloop handling. Its
[`readme.md`](https://github.com/AUTODIAL/AutoREC/blob/main/example/deadloop_exploration/readme.md)
documents the experimental assumption and HPC commands.

## Example configurations and artifacts

Tracked configurations under
[`configs_yaml/examples/`](https://github.com/AUTODIAL/AutoREC/tree/main/configs_yaml/examples)
are starting points. The repository also includes one small processed dataset
and one trained model for functional walkthroughs. They are not benchmark
datasets or universal pretrained models.

Keep generated runs outside tracked example directories, record the exact
configuration used, and review {doc}`models and results <models_and_results>`
before comparing experiments.
