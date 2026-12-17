"""Checks for the no-deadloop-mitigation tuning exploration."""

from pathlib import Path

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


def test_deadloop_thresholds_are_fixed_outside_the_search_space():
    search_space = yaml.safe_load((EXPLORATION_DIR / "search_space.yaml").read_text())

    assert "continuous_deadloop" not in search_space
    assert "latent_deadloop" not in search_space
