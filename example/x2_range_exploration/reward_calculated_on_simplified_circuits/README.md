# Reward calculated on simplified circuits

The experimental `EIS_ECM_Env` subclasses the suite's X2-range environment and overrides
only its reward-calculation hook. Observations, cached identities, and reported circuits
retain the reward-exploration behavior. For a successful fit, the override first applies
`autorec.parser.simplify(circuit)` and uses that structurally simplified circuit to
calculate both the component-count penalty and the nesting-depth penalty.

From this directory, run the 10,000-trial exploration with:

```bash
python main_factory.py
```

The runner accepts `--config` and `--output-dir`. It evaluates every spectrum in the
training, test, battery, and experimental datasets described in the parent README. By
default, results are written to `demo_output/` beside the experimental runner so they do not
mix with the standard example's outputs.

For SLURM, review the account and resource directives in `submit_job.sh`, then submit from
this directory:

```bash
sbatch submit_job.sh
```

The runner and job use `../pipeline_config.yaml` (10,000 training trials), activate the
configured Python environment, perform all four evaluations, and write calculation artifacts
to `calculation_output/`. The SLURM log is written beside the submission script.

## Hyperparameter tuning

From this directory, run `python tuning_runner.py` on the Slurm login node. Every candidate
uses the full 10,000-trial budget, periodic recovery checkpoints, and this directory's
simplified-circuit reward environment. Training uses
`../../data/training_dataset.pkl`, while final tuning scores use
`../../data/validation_dataset.pkl`. See the parent [reward exploration
README](../README.md#hyperparameter-tuning) for requirements, recovery, and outputs.

After tuning completes, run `python evaluate_best.py` on a compute node or within an
interactive allocation, or submit `sbatch submit_eval_job.sh`, to evaluate the
highest-scoring candidate on all five datasets. See the parent [evaluation
instructions](../README.md#evaluate-the-best-tuned-candidate).
