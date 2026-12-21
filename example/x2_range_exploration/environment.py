"""AutoREC environment that fits ECM parameters with the X2-range objective."""

import autoeis as ae
import numpy as np

from autorec.environment import EIS_ECM_Env as BaseEISECMEnv

from .fitting import fit_circuit_parameters_x2_range


class EIS_ECM_Env(BaseEISECMEnv):
    """Change only the parameter-fitting objective from log-B to X2-range."""

    CHECKPOINT_FIELDS = frozenset()
    CHECKPOINT_SOURCE_MODULES = (fit_circuit_parameters_x2_range.__module__,)
    FITTING_METHOD = "X2-range"

    def _evaluate_circuit(self, circuit: str, components_number: int) -> dict:
        """Evaluate a circuit using X2-range parameter fitting."""
        try:
            parameter, chi_square, r2_score, r2_magnitude, r2_phase = (
                fit_circuit_parameters_x2_range(
                    circuit,
                    self.freq,
                    self.Z,
                    min_iters=10,
                    max_iters=30,
                    tol_chi_squared=self.chi_threshold,
                )
            )

            parameter_values = np.array(list(parameter.values()))
            predicted_Z = ae.utils.eval_circuit(circuit, self.freq, parameter_values)
            metrics = {
                "chi_square": chi_square,
                "r2_score": r2_score,
                "r2_mag": r2_magnitude,
                "r2_phase": r2_phase,
            }
            reward, terminated, depth_penalty = self._calculate_reward(
                r2_score,
                r2_magnitude,
                r2_phase,
                chi_square,
                circuit,
                components_number,
            )
            return {
                "reward": reward,
                "metrics": metrics,
                "predicted_Z": predicted_Z,
                "param": parameter,
                "terminated": terminated,
                "depth_penalty": depth_penalty,
            }
        except Exception as error:
            print(f"Error in circuit evaluation: {error}")
            return {
                "reward": -0.05,
                "metrics": None,
                "predicted_Z": None,
                "param": {},
                "terminated": False,
                "depth_penalty": 0,
            }

    @property
    def metadata(self) -> dict:
        """Record the fixed example-local fitting objective."""
        metadata = super().metadata
        metadata["fitting_method"] = self.FITTING_METHOD
        return metadata
