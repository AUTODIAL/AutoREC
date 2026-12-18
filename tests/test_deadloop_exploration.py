"""Checks for the no-deadloop-mitigation tuning exploration."""

from pathlib import Path
import subprocess

import yaml


REPOSITORY_ROOT = Path(__file__).parents[1]
REFERENCE_DIR = REPOSITORY_ROOT / "example" / "hyperparameter_tuning"
EXPLORATION_DIR = REPOSITORY_ROOT / "example" / "deadloop_exploration"


def test_deadloop_exploration_changes_only_deadloop_thresholds():
    reference = yaml.safe_load((REFERENCE_DIR / "base_config.yaml").read_text())
    exploration = yaml.safe_load((EXPLORATION_DIR / "base_config.yaml").read_text())

    assert exploration["agent"]["continuous_deadloop"] == 1_000_000
    assert exploration["agent"]["latent_deadloop"] == 1_000_000

    for name in ("continuous_deadloop", "latent_deadloop"):
        exploration["agent"][name] = reference["agent"][name]
    assert exploration == reference


def test_deadloop_exploration_preserves_tuning_workflow_and_data():
    for filename in (
        "evaluate_best.py",
        "main_factory.py",
        "requirements.txt",
        "runner.py",
        "search_space.yaml",
        "tuning_utils.py",
    ):
        assert (EXPLORATION_DIR / filename).read_bytes() == (
            REFERENCE_DIR / filename
        ).read_bytes()

    for filename in (
        "training_dataset.pkl",
        "validation_dataset.pkl",
        "test_dataset.pkl",
    ):
        assert (EXPLORATION_DIR / "data" / filename).read_bytes() == (
            REFERENCE_DIR / "data" / filename
        ).read_bytes()


def test_deadloop_evaluation_slurm_job_uses_expected_resources():
    script_path = EXPLORATION_DIR / "submit_eval_job.sh"
    script = script_path.read_text()

    assert "#SBATCH --time=12:00:00" in script
    assert "#SBATCH --cpus-per-task=2" in script
    assert "#SBATCH --mem-per-cpu=12G" in script
    assert "#SBATCH --job-name=deadloop_eval" in script
    assert "#SBATCH --constraint=turin" in script
    assert "RUN_DIR=${SLURM_SUBMIT_DIR:" in script
    assert 'cd "$RUN_DIR"' in script
    assert "BASH_SOURCE" not in script
    assert 'python evaluate_best.py "${ARGS[@]}"' in script
    subprocess.run(["bash", "-n", script_path], check=True)


def test_deadloop_thresholds_are_fixed_outside_the_search_space():
    search_space = yaml.safe_load((EXPLORATION_DIR / "search_space.yaml").read_text())

    assert "continuous_deadloop" not in search_space
    assert "latent_deadloop" not in search_space
