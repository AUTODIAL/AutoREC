# Baseline reward with X2-range fitting

This folder provides the baseline comparison for
`reward_calculated_on_simplified_circuits/`. It retains AutoREC's standard reward, so
complexity penalties are calculated from the raw circuit proposed by the agent. Its
example-local environment changes only the ECM parameter-fitting objective to X2-range.

The baseline and simplified-reward calculations use the same configuration, random seed,
training workflow, and evaluation behavior. Evaluation runs on every spectrum in the
training, test, battery, and experimental datasets described in the parent README.

From this directory, run the 10,000-trial exploration with:

```bash
python main_factory.py
```

To submit on SLURM, enter this directory and run:

```bash
sbatch submit_job.sh
```

The runner and SLURM job use `../pipeline_config.yaml`, activate the configured Python
environment, perform all four evaluations, and write outputs to `calculation_output/`.

## Hyperparameter tuning

From this directory, run `python tuning_runner.py` on the Slurm login node. Every candidate
uses the full 10,000-trial budget and saves periodic recovery checkpoints. The tuning
configuration uses `../../data/training_dataset.pkl` for training and
`../../data/validation_dataset.pkl` for its final score; it does not use held-out test,
battery, or experimental results. See the parent [reward exploration
README](../README.md#hyperparameter-tuning) for recovery, outputs, and requirements.

After tuning completes, run `python evaluate_best.py` on a compute node or within an
interactive allocation, or submit `sbatch submit_eval_job.sh`, to evaluate the
highest-scoring candidate on all five datasets. See the parent [evaluation
instructions](../README.md#evaluate-the-best-tuned-candidate).
