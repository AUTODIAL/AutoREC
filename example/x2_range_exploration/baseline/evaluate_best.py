"""Evaluate the best baseline reward tuning candidate fitted with X2-range."""

from pathlib import Path
import sys


CASE_DIR = Path(__file__).resolve().parent
EXPLORATION_ROOT = CASE_DIR.parent
sys.path.insert(0, str(EXPLORATION_ROOT.parent))

from x2_range_exploration.tuning.evaluate_best import main
from tuning_main_factory import build_experimental_pipeline, prepare_experimental_runtime


if __name__ == "__main__":
    main(
        CASE_DIR,
        pipeline_builder_function=build_experimental_pipeline,
        prepare_runtime_function=prepare_experimental_runtime,
    )
