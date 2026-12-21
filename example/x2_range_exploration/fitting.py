"""Example-local circuit fitting with the X2-range objective."""

from collections.abc import Iterable, Mapping
from functools import lru_cache
import logging

import autoeis as ae
from autoeis.utils import generate_circuit_fn, generate_initial_guess, parse_initial_guess
import jax.numpy as jnp
import numpy as np
from numpy.linalg import norm
from scipy.optimize import least_squares

from autorec.utils import DivergenceError, get_parameter_bounds


log = logging.getLogger(__name__)


@lru_cache(maxsize=256)
def _get_compiled_circuit_fn(circuit: str):
    """Return a bounded, reusable JAX circuit function for one topology."""
    return generate_circuit_fn(circuit, jit=True)


def x2_range_residual(predicted_Z, measured_Z):
    """Return real and imaginary residuals normalized by their measured ranges.

    This implements ``EISObjective.obj_X2_range`` from the referenced
    ``EIS_active_learning_via_FIM`` project. The imaginary range is calculated from
    ``-Im(Z)`` to follow that implementation exactly.
    """
    measured_Z = np.asarray(measured_Z)
    real_range = np.max(measured_Z.real) - np.min(measured_Z.real)
    imaginary_range = np.max(-measured_Z.imag) - np.min(-measured_Z.imag)
    if real_range == 0 or imaginary_range == 0:
        raise ValueError("X2-range requires nonzero real and imaginary impedance ranges.")

    residual_real = predicted_Z.real - measured_Z.real
    residual_imaginary = predicted_Z.imag - measured_Z.imag
    return jnp.hstack((residual_real / real_range, residual_imaginary / imaginary_range))


def fit_circuit_parameters_x2_range(
    circuit: str,
    freq: np.ndarray,
    Z: np.ndarray,
    p0: Mapping[str, float] | Iterable[float] | None = None,
    max_iters: int = 50,
    min_iters: int = 25,
    bounds: Iterable[tuple] | None = None,
    max_nfev: int | None = None,
    ftol: float = 1e-15,
    xtol: float = 1e-15,
    tol_chi_squared: float = 1e-2,
    verbose: bool = False,
) -> tuple[dict[str, float], float, float, float, float]:
    """Fit circuit parameters using X2-range while preserving AutoREC's fit workflow.

    Bounds, random restarts, least-squares tolerances, early stopping, reported metrics,
    and return values intentionally match ``autorec.utils.fit_circuit_parameters_NEW``.
    Only the residual minimized by ``least_squares`` is changed.
    """
    if len(freq) != len(Z):
        raise ValueError("Length of frequency and impedance data must match.")

    fn = _get_compiled_circuit_fn(circuit)

    def objective(parameters):
        return x2_range_residual(fn(freq, parameters), Z)

    def chi_squared_objective(parameters):
        predicted_Z = fn(freq, parameters)
        residual = (predicted_Z.real - Z.real) ** 2 + (predicted_Z.imag - Z.imag) ** 2
        weight = 1 / (Z.real**2 + Z.imag**2)
        return residual * weight

    p0 = parse_initial_guess(p0) if p0 is not None else generate_initial_guess(circuit)
    parameter_count = ae.parser.count_parameters(circuit)
    if len(p0) != parameter_count:
        raise ValueError("Wrong number of parameters in initial guess.")

    bounds = get_parameter_bounds(circuit) if bounds is None else bounds
    kwargs = {
        "x0": p0,
        "bounds": bounds,
        "max_nfev": max_nfev,
        "ftol": ftol,
        "xtol": xtol,
    }

    for index, (lower, upper) in enumerate(zip(*bounds, strict=True)):
        p0[index] = np.clip(p0[index], lower, upper)

    min_iters = max_iters if min_iters is None else min_iters
    error_minimum = np.inf

    for iteration in range(max_iters):
        result = least_squares(objective, verbose=verbose, **kwargs)
        if (error := norm(objective(result.x))) < error_minimum:
            error_minimum = error
            p0 = result.x
        converged = chi_squared_objective(result.x).mean() < tol_chi_squared
        if iteration + 1 >= min_iters and converged:
            break
        kwargs["x0"] = generate_initial_guess(circuit)

    predicted_Z = fn(freq, p0)
    r2_score = ae.metrics.r2_score(Z, predicted_Z)
    r2_magnitude = ae.metrics.r2_score(jnp.abs(Z), jnp.abs(predicted_Z))
    r2_phase = ae.metrics.r2_score(jnp.angle(Z), jnp.angle(predicted_Z))
    chi_square = chi_squared_objective(p0).mean()
    log.info(
        "Converged in %d iterations with X^2 = %.3e, R^2 (|Z|) = %.4f, R^2 (phase) = %.4f",
        iteration + 1,
        chi_square,
        r2_magnitude,
        r2_phase,
    )

    if error_minimum == np.inf:
        raise DivergenceError(
            "Failed to fit the circuit parameters. Try increasing 'iters' or "
            "'maxfev', or narrow down the search by providing 'bounds'."
        )

    variables = ae.parser.get_parameter_labels(circuit)
    return (
        dict(zip(variables, p0, strict=True)),
        chi_square,
        r2_score,
        r2_magnitude,
        r2_phase,
    )
