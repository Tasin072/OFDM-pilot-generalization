from dataclasses import dataclass
from functools import lru_cache

import numpy as np

FFT_SIZE = 64
NUM_SYMBOLS = 14
CP_LENGTH = 16
SUBCARRIER_SPACING = 30e3
CARRIER_FREQUENCY = 3.5e9
PHASE_LINEWIDTH = 100.0
BITS_PER_SYMBOL = 4

TRAIN_PILOT = 42
LEGACY_PILOTS = (123, 7, 2024)
UNSEEN_PILOTS = tuple(range(10000, 10032))
VALIDATION_PILOT = 9999
POOL_BASE = 30000

_levels = np.array([-3.0, -1.0, 1.0, 3.0]) / np.sqrt(10)
CONSTELLATION = (_levels[:, None] + 1j * _levels).astype(np.complex64).ravel()
_gray = (0, 1, 3, 2)
BIT_LABELS = np.array(
    [(i >> 1, i & 1, q >> 1, q & 1) for i in _gray for q in _gray], dtype=np.float32
)


def decide_indices(symbols):
    return np.abs(symbols[..., None] - CONSTELLATION).argmin(axis=-1)


def symbol_bits(symbols):
    return BIT_LABELS[decide_indices(symbols)]


@dataclass(frozen=True)
class NRPilot:
    slot: int
    identity: int
    scrambling: int

    def __str__(self):
        return f"nr:{self.slot}:{self.identity}:{self.scrambling}"


@dataclass(frozen=True)
class PilotPool:
    size: int


NR_DEFAULT = NRPilot(0, 1, 0)


def nr_unseen_pilots():
    rng = np.random.default_rng(5555)
    pilots = []
    while len(pilots) < 32:
        pilot = NRPilot(int(rng.integers(20)), int(rng.integers(1008)), int(rng.integers(2)))
        if pilot != NR_DEFAULT and pilot not in pilots:
            pilots.append(pilot)
    return tuple(pilots)


def gold_bits(initial_state, length):
    """Generate the length-31 Gold sequence in 3GPP TS 38.211 section 5.2.1."""
    skip = 1600
    x1 = np.zeros(skip + length + 31, dtype=np.uint8)
    x2 = np.zeros_like(x1)
    x1[0] = 1
    x2[:31] = (initial_state >> np.arange(31)) & 1
    for i in range(skip + length):
        x1[i + 31] = x1[i + 3] ^ x1[i]
        x2[i + 31] = x2[i + 3] ^ x2[i + 2] ^ x2[i + 1] ^ x2[i]
    return (x1[skip : skip + length] ^ x2[skip : skip + length]).astype(int)


@lru_cache(maxsize=256)
def nr_dmrs(pilot, length=FFT_SIZE, symbol=2):
    """Generate the NR QPSK DMRS used as a wideband pilot in the simulated link."""
    state = (
        (1 << 17) * (14 * pilot.slot + symbol + 1) * (2 * pilot.identity + 1)
        + 2 * pilot.identity
        + pilot.scrambling
    ) % (1 << 31)
    bits = gold_bits(state, 2 * length)
    return ((1 - 2 * bits[0::2]) + 1j * (1 - 2 * bits[1::2])).astype(np.complex64) / np.float32(
        np.sqrt(2)
    )


def pilot_sequence(spec):
    if isinstance(spec, np.ndarray):
        return spec
    if spec == "random-nr":
        spec = NRPilot(
            int(np.random.randint(20)), int(np.random.randint(1008)), int(np.random.randint(2))
        )
    if isinstance(spec, NRPilot):
        return nr_dmrs(spec)
    if isinstance(spec, PilotPool):
        spec = POOL_BASE + int(np.random.randint(spec.size))
    if spec == "random":
        spec = int(np.random.randint(1, 2**31 - 1))
    return np.random.default_rng(spec).choice([1.0, -1.0], FFT_SIZE).astype(np.complex64)
