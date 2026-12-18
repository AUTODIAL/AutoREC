"""Evaluate the best completed reward-exploration tuning candidate."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
import csv
import json
import math
import os
from pathlib import Path
import shutil
import tarfile

import yaml


EXTERNAL_DATASETS = {
    "test": "test_dataset.pkl",
    "battery": "battery_dataset.pkl",
    "experimental": "experimental_dataset.pkl",
}
EVALUATION_NAMES = ("training", "validation", *EXTERNAL_DATASETS)


def _nonnegative_integer(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be a nonnegative integer")
    return parsed


@contextmanager
def _working_directory(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def _read_candidate_scores(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Candidate score file not found: {path}")

    candidates = []
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"config_id", "score"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path} must contain config_id and score columns.")
        for row in reader:
            try:
                config_id = int(float(row["config_id"]))
                score = float(row["score"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid candidate score row in {path}: {row}") from error
            if config_id < 0 or not math.isfinite(score):
                raise ValueError(f"Invalid candidate score row in {path}: {row}")
            candidates.append({"config_id": config_id, "score": score})

    if not candidates:
        raise ValueError(f"No completed candidates were found in {path}.")
    return candidates


def select_candidate(tuning_dir: Path, config_id: int | None = None) -> dict:
    """Select the highest-scoring candidate or a requested configuration ID."""
    candidates = _read_candidate_scores(tuning_dir / "candidate_scores.csv")
    if config_id is not None:
        matches = [item for item in candidates if item["config_id"] == config_id]
        if not matches:
            raise ValueError(f"Configuration {config_id} has no completed candidate score.")
        return max(matches, key=lambda item: item["score"])

    # Prefer the lower stable configuration ID when scores tie.
    return min(candidates, key=lambda item: (-item["score"], item["config_id"]))


def _read_config(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Candidate configuration not found: {path}")
    with path.open() as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict) or not isinstance(config.get("agent"), dict):
        raise ValueError(f"Candidate configuration is invalid: {path}")
    return config


def _evaluation_paths(tuning_dir: Path, dataset_name: str) -> tuple[Path, Path]:
    return (
        tuning_dir / f"eval_results_{dataset_name}.pkl",
        tuning_dir / f"fit_plots_{dataset_name}.tar.gz",
    )


def _evaluation_complete(tuning_dir: Path, dataset_name: str) -> bool:
    return all(path.is_file() for path in _evaluation_paths(tuning_dir, dataset_name))


def _publish_evaluation(results, tuning_dir: Path, dataset_name: str) -> tuple[Path, Path]:
    """Atomically publish one result pickle and compressed fit-plot directory."""
    result_path, archive_path = _evaluation_paths(tuning_dir, dataset_name)
    result_temporary = result_path.with_name(f".{result_path.name}.tmp")
    archive_temporary = archive_path.with_name(f".{archive_path.name}.tmp")
    working_fit_plots = tuning_dir / "fit_plots"
    named_fit_plots = tuning_dir / f"fit_plots_{dataset_name}"

    results.to_pickle(result_temporary)
    if not working_fit_plots.is_dir():
        raise FileNotFoundError(
            f"Evaluation did not create its expected fit-plot directory: {working_fit_plots}"
        )
    if named_fit_plots.exists():
        if not named_fit_plots.is_dir():
            raise NotADirectoryError(f"Fit-plot path is not a directory: {named_fit_plots}")
        shutil.rmtree(named_fit_plots)
    working_fit_plots.replace(named_fit_plots)

    try:
        with tarfile.open(archive_temporary, mode="w:gz") as archive:
            archive.add(named_fit_plots, arcname=named_fit_plots.name)
        shutil.rmtree(named_fit_plots)
        archive_temporary.replace(archive_path)
        result_temporary.replace(result_path)
    except Exception:
        archive_temporary.unlink(missing_ok=True)
        result_temporary.unlink(missing_ok=True)
        raise

    return result_path, archive_path


def _external_environment(config: dict, environment_class, dataset_path: Path, pandas):
    environment_config = config["environment"]
    if "eval" in environment_config:
        environment_config = environment_config["eval"]
    elif "training" in environment_config:
        environment_config = environment_config["training"]
    environment_config = deepcopy(environment_config)
    environment_config["dataset"] = pandas.read_pickle(dataset_path)
    return environment_class(**environment_config)


def _write_metadata(destination: Path, metadata: dict) -> None:
    temporary = destination.with_name(f".{destination.name}.tmp")
    with temporary.open("w") as stream:
        json.dump(metadata, stream, indent=2, sort_keys=True)
        stream.write("\n")
    temporary.replace(destination)


def evaluate_best_candidate(
    case_dir: Path,
    tuning_dir: Path,
    evaluation_seed: int,
    force: bool = False,
    config_id: int | None = None,
    pipeline_builder_function=None,
    prepare_runtime_function=None,
) -> dict:
    """Load and evaluate the selected tuning candidate on all five datasets."""
    case_dir = case_dir.resolve()
    tuning_dir = tuning_dir.resolve()
    selection = select_candidate(tuning_dir, config_id)
    selected_id = selection["config_id"]
    config_file = tuning_dir / "configs" / f"config_{selected_id:04d}.yaml"
    model_file = tuning_dir / f"run_{selected_id:04d}" / "dqn_model.keras"
    config = _read_config(config_file)
    if not model_file.is_file():
        raise FileNotFoundError(f"Selected candidate model not found: {model_file}")

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

    from autorec.runtime import configure_autorec_runtime

    configure_autorec_runtime(thread_count=1, warmup_autoeis=True, suppress_tf_logs=True)

    from .stage import (
        _configure_deterministic_tensorflow,
        _set_evaluation_seed,
    )

    _configure_deterministic_tensorflow()
    if prepare_runtime_function is not None:
        prepare_runtime_function()

    import pandas as pd

    from autorec.factory import pipeline_builder
    from autorec.utils import set_global_seed

    if pipeline_builder_function is None:
        pipeline_builder_function = pipeline_builder

    config["agent"]["save_dir"] = str(tuning_dir)
    set_global_seed(config["agent"].get("random_seed", 42), True)
    with _working_directory(case_dir):
        _, _, training_env, validation_env, agent = pipeline_builder_function(config)
    if validation_env is None:
        raise ValueError("The selected tuning configuration has no validation environment.")
    agent.load_model(model_file)

    data_dir = case_dir.parent.parent / "data"
    environments = {
        "training": training_env,
        "validation": validation_env,
    }
    retained_external_environments = []
    completed_outputs = {}

    for dataset_name in EVALUATION_NAMES:
        result_path, archive_path = _evaluation_paths(tuning_dir, dataset_name)
        if not force and _evaluation_complete(tuning_dir, dataset_name):
            print(f"Skipping completed {dataset_name} evaluation.")
            completed_outputs[dataset_name] = {
                "results": str(result_path),
                "fit_plots": str(archive_path),
            }
            continue

        working_fit_plots = tuning_dir / "fit_plots"
        if working_fit_plots.exists():
            if not working_fit_plots.is_dir():
                raise NotADirectoryError(
                    f"Fit-plot path is not a directory: {working_fit_plots}"
                )
            shutil.rmtree(working_fit_plots)

        _set_evaluation_seed(evaluation_seed)
        if dataset_name in EXTERNAL_DATASETS:
            dataset_path = data_dir / EXTERNAL_DATASETS[dataset_name]
            if not dataset_path.is_file():
                raise FileNotFoundError(f"Evaluation dataset not found: {dataset_path}")
            evaluation_env = _external_environment(
                config, type(training_env), dataset_path, pd
            )
            retained_external_environments.append(evaluation_env)
            agent.set_eval_env(evaluation_env)
            use_eval_env = True
            dataset_source = dataset_path
        else:
            evaluation_env = environments[dataset_name]
            use_eval_env = dataset_name == "validation"
            if use_eval_env:
                agent.set_eval_env(evaluation_env)
            dataset_source = f"the configured {dataset_name} dataset"

        if evaluation_env.EIS_INPUT_SIZE != training_env.EIS_INPUT_SIZE:
            raise ValueError(
                f"{dataset_name} dataset has input size {evaluation_env.EIS_INPUT_SIZE}; "
                f"the trained agent expects {training_env.EIS_INPUT_SIZE}."
            )
        print(
            f"Evaluating all {len(evaluation_env.dataset)} {dataset_name} spectra "
            f"from {dataset_source}..."
        )
        results = agent.eval_all_eis(
            max_actions=agent.action_cap,
            verbose=False,
            use_eval_env=use_eval_env,
        )
        result_path, archive_path = _publish_evaluation(results, tuning_dir, dataset_name)
        completed_outputs[dataset_name] = {
            "results": str(result_path),
            "fit_plots": str(archive_path),
        }

    metadata = {
        "config_id": selected_id,
        "score": selection["score"],
        "config_file": str(config_file),
        "model_file": str(model_file),
        "evaluation_seed": evaluation_seed,
        "outputs": completed_outputs,
    }
    _write_metadata(tuning_dir / "best_candidate_evaluation.json", metadata)
    return metadata


def main(
    case_dir: Path,
    pipeline_builder_function=None,
    prepare_runtime_function=None,
) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tuning-dir",
        type=Path,
        default=case_dir / "hyperparameter_tuning",
        help="Hyperparameter-tuning results directory.",
    )
    parser.add_argument(
        "--config-id",
        type=_nonnegative_integer,
        default=None,
        help="Evaluate this completed configuration instead of the highest score.",
    )
    parser.add_argument(
        "--evaluation-seed",
        type=int,
        default=42,
        help="Seed reset before every dataset evaluation (default: 42).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate completed dataset evaluations.",
    )
    args = parser.parse_args()
    metadata = evaluate_best_candidate(
        case_dir=case_dir,
        tuning_dir=args.tuning_dir,
        evaluation_seed=args.evaluation_seed,
        force=args.force,
        config_id=args.config_id,
        pipeline_builder_function=pipeline_builder_function,
        prepare_runtime_function=prepare_runtime_function,
    )
    print(
        f"Completed evaluation of configuration {metadata['config_id']} "
        f"(score={metadata['score']:.6f})."
    )
