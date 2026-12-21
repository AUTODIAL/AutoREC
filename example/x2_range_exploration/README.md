# X2-range fitting exploration

This suite repeats the four `example/reward_exploration/` calculations while changing the
ECM parameter-fitting objective from AutoREC's standard log-B residual to X2-range. The
implementation is entirely local to this example; AutoREC's package defaults are unchanged.

For measured impedance `Z` and predicted impedance `Z_hat`, the optimized residual is

```text
concat(
    (Re(Z_hat) - Re(Z)) / range(Re(Z)),
    (Im(Z_hat) - Im(Z)) / range(-Im(Z)),
)
```

This matches `EISObjective.obj_X2_range` in the referenced
`EIS_active_learning_via_FIM` project. AutoREC's parameter bounds, random restarts,
least-squares tolerances, early-stopping criterion, reported R-squared values, and reported
chi-square metric remain unchanged. In particular, successful-fit termination and reward
thresholds still use the standard magnitude-weighted chi-square metric; X2-range changes
which fitted parameters are found, not the definition of those downstream metrics.
Both measured component ranges must be nonzero; a spectrum with constant real or imaginary
impedance is rejected rather than producing non-finite optimization residuals.

## Experiments

| Example | Complexity term for a successful fit |
| --- | --- |
| [`baseline/`](baseline/) | Standard AutoREC component-count and depth penalties calculated from the proposed circuit, with X2-range fitting. |
| [`reward_calculated_on_simplified_circuits/`](reward_calculated_on_simplified_circuits/) | Standard component-count and depth penalties calculated after structural circuit simplification. |
| [`reward_calculated_with_fim_on_simplified_circuits/`](reward_calculated_with_fim_on_simplified_circuits/) | Number of normalized Fisher information matrix (FIM) eigenvalues below an identifiability threshold, with depth calculated from the simplified circuit. |
| [`reward_calculated_with_continuous_fim_on_simplified_circuits/`](reward_calculated_with_continuous_fim_on_simplified_circuits/) | Bounded continuous penalty for weak normalized FIM directions, with depth calculated from the simplified circuit. |

The FIM examples continue to use their original unweighted, log-parameter residuals when
calculating the FIM itself. Only the preceding ECM parameter fit changes to X2-range. See
each case README for its exact reward definition, defaults, and assumptions.

## Running an example

Run commands from the selected case directory so the shared `../../data/` paths have the
same meaning in every exploration case. With no `--config`, the runner uses the local
10,000-trial full-spectrum configuration:

```bash
cd example/x2_range_exploration/baseline
python main_factory.py
```

To choose the configuration and output directory explicitly, run:

```bash
python main_factory.py \
  --config ../pipeline_config.yaml \
  --output-dir calculation_output
```

Replace `baseline` with another experiment directory to run that method. Use a different
output directory for every experiment; an existing `dqn_model.keras` in the selected
directory causes the runner to load that model instead of training a new one.

## Evaluation datasets and outputs

Every runner performs four complete evaluations after training or loading its model:

1. `training`: the training dataset selected by the YAML configuration;
2. `test`: `../data/test_dataset.pkl`;
3. `battery`: `../data/battery_dataset.pkl`; and
4. `experimental`: `../data/experimental_dataset.pkl`.

The three external datasets must be available in `example/data/` on the
machine running the example. Each external dataset is loaded into a fresh environment with
the same environment settings as the configured evaluation or training environment. This
prevents circuit-cache entries from being shared between datasets.

Each evaluation writes `eval_results_<dataset>.csv` and
`eval_results_<dataset>.pkl` under the selected output directory's `results/` folder.
Its fit images are moved into `results/fit_plots_<dataset>/`, preventing spectra with the
same row number in different datasets from overwriting one another. Repeating an evaluation
replaces the corresponding dataset-specific fit-plot directory.

On a later invocation, a dataset evaluation is skipped when its CSV and pickle results both
exist and its fit plots are available either as `fit_plots_<dataset>/` or the archived
`fit_plots_<dataset>.tar.gz`. If any of those outputs are incomplete, that dataset is
evaluated again. Delete one of the required outputs to force reevaluation of a dataset.

## Comparing methods

For a controlled comparison, use the same YAML configuration, datasets, random seed, and
software/hardware environment for every method. The runners set the global seed to 42 before
constructing the pipeline, reset all global random generators to the configured agent seed
before each dataset evaluation, and evaluate every spectrum in all four datasets. The methods
intentionally change the reward, so their learned trajectories and final models are not
expected to be numerically equal.

The included tests verify the X2-range residual, environment integration, reward
calculations, and edge cases. They do not establish that X2-range produces better circuits
or RL performance; that requires replicated training runs and scientific analysis of the
resulting models and evaluation outputs.

## SLURM execution

Each directory includes a `submit_job.sh` intended to be submitted from that directory:

```bash
cd example/x2_range_exploration/baseline
sbatch submit_job.sh
```

Before submission, review the cluster-specific account, constraint, environment path,
resources, and repository location in the script. The scripts use the full pipeline
configuration from `../pipeline_config.yaml`, evaluate all four datasets, and write to
`calculation_output/`. At the end of a successful job, `models/` is archived as
`models.tar.gz`. Each `results/fit_plots_<dataset>/` directory is archived beside itself as
`fit_plots_<dataset>.tar.gz`. The original directories are then removed to reduce HPC file
counts.

The job changes to `SLURM_SUBMIT_DIR` before invoking Python. Submit from the selected case
directory as shown above; this remains reliable on clusters that execute the copied batch
script from a Slurm spool directory.

## Hyperparameter tuning

Each experiment directory contains a full-budget tuning workflow matching
`example/hyperparameter_tuning`. Every candidate trains for the 10,000 trials configured in
its local `tuning_base_config.yaml`; there is no early pruning or promotion. Complete
checkpoints are saved every 1,000 trials by default, allowing a failed candidate job to
resume from its latest valid checkpoint. The shared orchestrator is included in this
folder's local `tuning/` package, so a copied `x2_range_exploration/` directory remains
self-contained.

The datasets have deliberately separate roles:

- `../data/training_dataset.pkl` supplies RL training interactions and learning-curve rewards;
- `../data/validation_dataset.pkl` supplies the evaluation success rate used in the tuning
  score; and
- `../data/test_dataset.pkl` is held back for assessment after hyperparameter selection.

Tuning does not evaluate the test, battery, or experimental datasets. Those evaluations
remain part of the separate full-run workflow so that model selection does not use held-out
results.

Install the additional orchestration dependencies once:

```bash
pip install -r example/x2_range_exploration/tuning/requirements.txt
```

Run the orchestrator from the selected case directory on a Slurm login node:

```bash
cd example/x2_range_exploration/baseline
python tuning_runner.py
```

`tuning_runner.py --help` lists the target directory, batch-size, iteration, and checkpoint
interval options. By default, it runs one seeded baseline and four other initial candidates,
then nine batches of five candidates, for 50 full-budget candidates in total. The runner
submits and monitors compute jobs and should not itself be submitted as a Slurm job.

After all candidates are complete and the final tuning reports are written,
`tuning_runner.py` immediately submits the case-local `submit_eval_job.sh`. The resolved
`--target-dir` is forwarded to that job, so nondefault tuning output locations are evaluated
correctly. The runner prints the evaluation job ID but does not wait for this final job to
finish.

The two Slurm scripts serve different purposes:

- `submit_job.sh` trains one selected configuration and evaluates all four datasets.
- `tuning_runner.py` orchestrates many full-budget candidates and evaluates only the
  validation data needed for hyperparameter scoring.

Tuning outputs are written under the case's `hyperparameter_tuning/` directory. The main
summary files are `candidate_scores.csv`, `optuna_trials.csv`,
`optimization_history.png`, and `param_importances.png`; candidate directories contain
configurations, checkpoints, and final validation results. After a successful candidate job,
the complete checkpoint tree is stored in `checkpoints.tar.gz`; the latest checkpoint remains
unpacked so completion checks and direct restoration continue to work.

If a child job is interrupted, rerun the same `python tuning_runner.py` command after fixing
the external cause. Completed candidates are skipped, while incomplete candidates restore
their newest checkpoint and train only the remaining trials. The wrappers depend on the
shared `tuning/` package and sibling `example/data/` directory; preserve that relative
layout when copying the workflow to HPC storage.

### Evaluate the best tuned candidate

After tuning, run the case-local evaluator from the same experiment directory:

```bash
python evaluate_best.py
```

For a Slurm calculation using the same resource and environment settings as the tuning
jobs, submit the accompanying evaluation job instead:

```bash
sbatch submit_eval_job.sh
```

Arguments after the Slurm script are forwarded to `evaluate_best.py`. For example, a manual
reevaluation can be submitted with:

```bash
sbatch submit_eval_job.sh --force
```

Use the same mechanism for `--config-id`, `--evaluation-seed`, or `--tuning-dir`.

The evaluator reads `hyperparameter_tuning/candidate_scores.csv`, selects the highest score,
and breaks ties using the lower stable configuration ID. It loads that candidate's final
model and evaluates the complete training, validation, test, battery, and experimental
datasets. Use `--config-id ID` to select another completed candidate explicitly.

Results are written directly under `hyperparameter_tuning/` as
`eval_results_<dataset>.pkl`. Fit plots are archived beside them as
`fit_plots_<dataset>.tar.gz`; the uncompressed plot directory is removed only after the
archive succeeds. An evaluation is skipped when both its result pickle and fit-plot archive
exist. Pass `--force` to regenerate every dataset.

The selected configuration, tuning score, model path, evaluation seed, and output paths are
recorded in `hyperparameter_tuning/best_candidate_evaluation.json`. Run this evaluation on a
compute node or within an interactive allocation because it performs circuit fitting for all
five datasets.
