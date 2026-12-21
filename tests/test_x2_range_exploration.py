"""Focused checks for the example-local X2-range fitting exploration."""

from pathlib import Path

import numpy as np
import pytest

from example.x2_range_exploration import environment, fitting
from example.x2_range_exploration.reward_calculated_on_simplified_circuits import (
    environment as simplified_environment,
)
from example.x2_range_exploration.reward_calculated_with_continuous_fim_on_simplified_circuits import (
    environment as continuous_fim_environment,
)
from example.x2_range_exploration.reward_calculated_with_fim_on_simplified_circuits import (
    environment as fim_environment,
)


REPOSITORY_ROOT = Path(__file__).parents[1]
REFERENCE_ROOT = REPOSITORY_ROOT / "example" / "reward_exploration"
EXPLORATION_ROOT = REPOSITORY_ROOT / "example" / "x2_range_exploration"
CASES = (
    "baseline",
    "reward_calculated_on_simplified_circuits",
    "reward_calculated_with_fim_on_simplified_circuits",
    "reward_calculated_with_continuous_fim_on_simplified_circuits",
)


def test_x2_range_residual_matches_reference_definition():
    measured = np.array([1.0 - 2.0j, 3.0 - 6.0j, 5.0 - 10.0j])
    predicted = measured + np.array([4.0 + 8.0j, -2.0 - 4.0j, 1.0 + 2.0j])

    residual = fitting.x2_range_residual(predicted, measured)

    expected = np.hstack(
        (
            (predicted.real - measured.real) / 4.0,
            (predicted.imag - measured.imag) / 8.0,
        )
    )
    np.testing.assert_allclose(residual, expected, rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    "measured",
    [
        np.array([1.0 - 1.0j, 1.0 - 2.0j]),
        np.array([1.0 - 1.0j, 2.0 - 1.0j]),
    ],
)
def test_x2_range_rejects_zero_component_range(measured):
    with pytest.raises(ValueError, match="nonzero real and imaginary"):
        fitting.x2_range_residual(measured, measured)


def test_environment_uses_x2_range_fitter_without_changing_reward_contract(monkeypatch):
    instance = object.__new__(environment.EIS_ECM_Env)
    instance.freq = np.array([1.0, 10.0])
    instance.Z = np.array([2.0 - 1.0j, 4.0 - 3.0j])
    instance.chi_threshold = 0.01
    captured = {}

    def fake_fit(circuit, frequency, impedance, **kwargs):
        captured["fit"] = (circuit, frequency, impedance, kwargs)
        return {"R1": 3.0}, 0.005, 0.8, 0.9, 0.7

    def fake_reward(*args):
        captured["reward"] = args
        return 1.25, True, 0.2

    monkeypatch.setattr(environment, "fit_circuit_parameters_x2_range", fake_fit)
    monkeypatch.setattr(environment.ae.utils, "eval_circuit", lambda *args: np.ones(2))
    instance._calculate_reward = fake_reward

    result = instance._evaluate_circuit("R1", components_number=1)

    assert captured["fit"][0] == "R1"
    assert captured["fit"][3] == {
        "min_iters": 10,
        "max_iters": 30,
        "tol_chi_squared": 0.01,
    }
    assert captured["reward"] == (0.8, 0.9, 0.7, 0.005, "R1", 1)
    assert result["reward"] == 1.25
    assert result["terminated"] is True
    assert result["metrics"] == {
        "chi_square": 0.005,
        "r2_score": 0.8,
        "r2_mag": 0.9,
        "r2_phase": 0.7,
    }


def test_all_reward_cases_inherit_x2_range_fitting_and_checkpoint_source():
    classes = (
        simplified_environment.EIS_ECM_Env,
        fim_environment.EIS_ECM_Env,
        continuous_fim_environment.EIS_ECM_Env,
    )
    fitting_module = fitting.fit_circuit_parameters_x2_range.__module__

    for environment_class in classes:
        assert issubclass(environment_class, environment.EIS_ECM_Env)
        assert fitting_module in environment_class.CHECKPOINT_SOURCE_MODULES


def test_x2_range_suite_preserves_reward_configs_and_uses_local_package():
    assert (EXPLORATION_ROOT / "pipeline_config.yaml").read_bytes() == (
        REFERENCE_ROOT / "pipeline_config.yaml"
    ).read_bytes()

    for case_name in CASES:
        case_dir = EXPLORATION_ROOT / case_name
        reference_dir = REFERENCE_ROOT / case_name
        for filename in ("tuning_base_config.yaml", "tuning_search_space.yaml"):
            assert (case_dir / filename).read_bytes() == (
                reference_dir / filename
            ).read_bytes()

        combined_python = "\n".join(path.read_text() for path in case_dir.glob("*.py"))
        assert "reward_exploration" not in combined_python
        assert "x2_range_exploration" in combined_python
        assert (case_dir / "submit_job.sh").is_file()
        assert (case_dir / "submit_eval_job.sh").is_file()
