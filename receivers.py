from functools import cache

import numpy as np

from .signals import CONSTELLATION, FFT_SIZE, NUM_SYMBOLS, SUBCARRIER_SPACING, decide_indices


def least_squares(received, reference, pilot_rows):
    """Estimate each TX channel from its two pilot symbols, with time extrapolation."""
    times = np.arange(NUM_SYMBOLS)
    estimates = []
    for start, end in pilot_rows:
        first = received[:, :, start, :] / reference
        last = received[:, :, end, :] / reference
        weight = ((times - start) / (end - start))[None, None, :, None]
        estimates.append(first[:, :, None, :] * (1 - weight) + last[:, :, None, :] * weight)
    return np.stack(estimates, axis=-1).transpose(0, 2, 3, 1, 4).astype(np.complex64)


@cache
def smoothing_matrix(method):
    bins = np.arange(FFT_SIZE)
    if method.startswith("lin"):
        window = int(method[3:])
        matrix = np.zeros((FFT_SIZE, FFT_SIZE), dtype=np.float32)
        for center in bins:
            active = bins[np.abs(bins - center) <= window // 2]
            design = np.stack((np.ones(len(active)), active - center), axis=1)
            matrix[center, active] = np.linalg.pinv(design)[0]
        return matrix
    if method.startswith("lm"):
        delay_spread = float(method[2:]) * 1e-9
        separation = (bins[:, None] - bins) * SUBCARRIER_SPACING
        correlation = 1 / (1 + 2j * np.pi * delay_spread * separation)
        return (correlation @ np.linalg.inv(correlation + 0.02 * np.eye(FFT_SIZE))).astype(
            np.complex64
        )
    raise ValueError(f"Unknown smoother {method!r}")


def equalize(received, channel, noise_variance):
    adjoint = channel.conj().swapaxes(-2, -1)
    regularizer = noise_variance * np.eye(channel.shape[-1], dtype=np.complex64)
    rhs = adjoint @ received.transpose(0, 2, 3, 1)[..., None]
    symbols = np.linalg.solve(adjoint @ channel + regularizer, rhs)[..., 0]
    return symbols.transpose(0, 3, 1, 2)


def track_phase(symbols, data_rows, iterations=3):
    result = symbols.copy()
    data = result[:, :, data_rows, :]
    for _ in range(iterations):
        decisions = CONSTELLATION[decide_indices(data)]
        phase = np.angle((data * decisions.conj()).sum(axis=-1))
        data *= np.exp(-1j * phase)[..., None]
    result[:, :, data_rows, :] = data
    return result


class ReceiverFrontEnd:
    def __init__(self, link, batch, memorized_pilots):
        self.link = link
        self.batch = batch
        self.memorized_pilots = memorized_pilots
        self.estimates = {}
        self.symbols = {}

    def estimate(self, method):
        if method in self.estimates:
            return self.estimates[method]
        batch = self.batch
        if method == "ideal":
            estimate = batch.channel
        elif method == "pa":
            reference = self.link.pilot_output(batch.pilot) / self.link.data_gain
            estimate = least_squares(batch.received, reference, self.link.pilot_rows)
        elif method == "plain":
            estimate = least_squares(batch.received, batch.pilot, self.link.pilot_rows)
        elif method in self.memorized_pilots:
            reference = batch.pilot * self.memorized_pilots[method]
            estimate = least_squares(batch.received, reference, self.link.pilot_rows)
        else:
            source = "pa" if method.startswith("pa-") else "plain"
            matrix = smoothing_matrix(method.removeprefix("pa-"))
            estimate = np.einsum("fg,btgij->btfij", matrix, self.estimate(source)).astype(
                np.complex64
            )
        self.estimates[method] = estimate
        return estimate

    def detect(self, method):
        if method not in self.symbols:
            symbols = equalize(
                self.batch.received, self.estimate(method), self.batch.noise_variance
            )
            self.symbols[method] = track_phase(symbols, self.link.data_rows)
        return self.symbols[method]
