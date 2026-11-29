from functools import lru_cache

import numpy as np

WH_INPUT = (1, 0.12 * np.exp(1j * np.pi / 4), 0.04)
WH_OUTPUT = (1, 0.10 * np.exp(-1j * np.pi / 3), 0.03)
MP_MEMORY = np.array(
    [
        [1, 1, 1, 1],
        [0.10 * np.exp(1j * np.pi / 3), 0.25j, 0.40, 0.40],
        [0.04 * np.exp(-1j * np.pi / 6), 0.10, 0.15, 0.15],
    ]
)


def rapp(samples):
    power = np.abs(samples) ** 2
    return (1 + power**2) ** -0.25 * np.exp(0.1j * power / (1 + power)) * samples


@lru_cache(maxsize=1)
def polynomial_coefficients():
    amplitude = np.linspace(1e-3, 3.0, 800)
    weight = np.sqrt(amplitude * np.exp(-(amplitude**2)))
    basis = amplitude[:, None] ** np.arange(0, 8, 2)
    return np.linalg.lstsq(
        weight[:, None] * basis, weight * rapp(amplitude) / amplitude, rcond=None
    )[0]


def _delay(samples, taps, circular):
    if taps == 0:
        return samples
    shifted = np.roll(samples, taps, axis=-1)
    if not circular:
        shifted[..., :taps] = 0
    return shifted


def apply_pa(samples, model, ibo_db, *, circular=False):
    """Apply the PA at the given input back-off and undo the input scaling."""
    if model == "linear":
        return samples
    scale = 10 ** (-ibo_db / 20)
    x = samples * scale
    if model == "rapp":
        output = rapp(x)
    elif model == "wh":
        filtered = sum(gain * _delay(x, tap, circular) for tap, gain in enumerate(WH_INPUT))
        amplified = rapp(filtered)
        output = sum(gain * _delay(amplified, tap, circular) for tap, gain in enumerate(WH_OUTPUT))
    elif model == "mp":
        output = np.zeros_like(x)
        for tap, coefficients in enumerate(MP_MEMORY * polynomial_coefficients()):
            delayed = _delay(x, tap, circular)
            output += delayed * np.polynomial.polynomial.polyval(np.abs(delayed) ** 2, coefficients)
    else:
        raise ValueError(f"Unknown PA model {model!r}")
    return (output / scale).astype(samples.dtype, copy=False)
