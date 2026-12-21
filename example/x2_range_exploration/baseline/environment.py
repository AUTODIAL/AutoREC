"""Baseline reward environment using the shared X2-range fitter."""

from pathlib import Path
import sys


if __package__:
    from ..environment import EIS_ECM_Env
else:
    EXPLORATION_ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(EXPLORATION_ROOT.parent))
    from x2_range_exploration.environment import EIS_ECM_Env


__all__ = ["EIS_ECM_Env"]
