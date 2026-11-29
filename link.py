from dataclasses import dataclass
from functools import cached_property

import numpy as np
import tensorflow as tf
from sionna.phy import config as sionna_config
from sionna.phy.channel import cir_to_ofdm_channel, subcarrier_frequencies
from sionna.phy.channel.tr38901 import TDL
from sionna.phy.mapping import BinarySource, Mapper
from sionna.phy.ofdm import OFDMDemodulator, OFDMModulator
from sionna.phy.utils import ebnodb2no

from .amplifiers import apply_pa
from .signals import (
    BITS_PER_SYMBOL,
    CARRIER_FREQUENCY,
    CONSTELLATION,
    CP_LENGTH,
    FFT_SIZE,
    NUM_SYMBOLS,
    PHASE_LINEWIDTH,
    SUBCARRIER_SPACING,
    pilot_sequence,
)


def seed_simulation(seed):
    sionna_config.seed = seed
    tf.random.set_seed(seed)
    np.random.seed(seed)


@dataclass(frozen=True)
class LinkConfig:
    streams: int = 2
    channel: str = "TDL-A"
    pa: str = "rapp"
    ibo_db: float = 3.0
    phase_noise: str = "wiener"
    clean_pilots: bool = False


@dataclass
class FrameBatch:
    received: np.ndarray
    transmitted: np.ndarray
    channel: np.ndarray
    noise_variance: float
    pilot: np.ndarray
    information_bits: np.ndarray | None = None


class MIMOOFDM:
    def __init__(self, config):
        self.config = config
        self.pilot_rows = (
            ((0, 9), (4, 13)) if config.streams == 2 else tuple((i, i + 8) for i in range(4))
        )
        self.all_pilot_rows = sorted(row for pair in self.pilot_rows for row in pair)
        self.data_rows = [i for i in range(NUM_SYMBOLS) if i not in self.all_pilot_rows]
        self.codeword_length = len(self.data_rows) * FFT_SIZE * BITS_PER_SYMBOL
        self.source = BinarySource()
        self.mapper = Mapper("qam", BITS_PER_SYMBOL)
        self.modulator = OFDMModulator(CP_LENGTH)
        self.demodulator = OFDMDemodulator(FFT_SIZE, 0, CP_LENGTH)
        self.frequencies = subcarrier_frequencies(FFT_SIZE, SUBCARRIER_SPACING)
        if config.channel != "iid":
            model = config.channel.removeprefix("TDL-")
            self.tdl = TDL(
                model=model,
                delay_spread={"A": 30e-9, "C": 100e-9}[model],
                carrier_frequency=CARRIER_FREQUENCY,
                num_tx_ant=config.streams,
                num_rx_ant=config.streams,
                min_speed=0.0,
                max_speed=0.0,
            )

    def _grids(self, batch_size, pilot, encoder):
        shape = (batch_size, self.config.streams, NUM_SYMBOLS, FFT_SIZE)
        grids = np.zeros(shape, dtype=np.complex64)
        information_bits = []
        for antenna, rows in enumerate(self.pilot_rows):
            grids[:, antenna, rows, :] = pilot
            length = self.codeword_length if encoder is None else encoder.k
            bits = self.source([batch_size, length])
            if encoder is not None:
                information_bits.append(bits.numpy())
                bits = encoder(bits)
            symbols = self.mapper(bits).numpy().reshape(batch_size, len(self.data_rows), FFT_SIZE)
            grids[:, antenna, self.data_rows, :] = symbols
        return grids, np.stack(information_bits, axis=1) if information_bits else None

    def _transmit(self, grid, *, impair=True):
        time = self.modulator(tf.convert_to_tensor(grid)).numpy()
        distorted = apply_pa(time, self.config.pa, self.config.ibo_db)
        symbol_length = FFT_SIZE + CP_LENGTH
        if impair and self.config.clean_pilots:
            for row in self.all_pilot_rows:
                interval = slice(row * symbol_length, (row + 1) * symbol_length)
                distorted[:, interval] = time[:, interval]
        if impair and self.config.phase_noise != "off":
            sigma = np.sqrt(2 * np.pi * PHASE_LINEWIDTH / (FFT_SIZE * SUBCARRIER_SPACING))
            phase = np.cumsum(np.random.normal(0, sigma, time.shape).astype(np.float32), axis=-1)
            if self.config.phase_noise == "cpe":
                phase = phase.reshape(-1, NUM_SYMBOLS, symbol_length)
                phase = np.repeat(phase.mean(-1), symbol_length, axis=1)
            distorted = distorted * np.exp(1j * phase)
        return self.demodulator(tf.convert_to_tensor(distorted))

    def pilot_output(self, pilot):
        grid = np.zeros((1, NUM_SYMBOLS, FFT_SIZE), dtype=np.complex64)
        grid[0, 0, :] = pilot
        return self._transmit(grid, impair=False).numpy()[0, 0, :]

    @cached_property
    def data_gain(self):
        rng = np.random.RandomState(7)
        grid = CONSTELLATION[rng.randint(16, size=(512, NUM_SYMBOLS, FFT_SIZE))]
        output = self._transmit(grid, impair=False).numpy()
        axes = (0, 1) if self.config.pa in ("wh", "mp") else None
        return np.sum(output * grid.conj(), axis=axes) / np.sum(np.abs(grid) ** 2, axis=axes)

    def sample(self, batch_size, ebno_db, pilot_spec, encoder=None):
        pilot = pilot_sequence(pilot_spec)
        grids, information_bits = self._grids(batch_size, pilot, encoder)
        signals = [self._transmit(grids[:, i]) for i in range(self.config.streams)]
        if self.config.channel == "iid":
            shape = (batch_size, self.config.streams, self.config.streams, 1, 1)
            channel = (np.random.randn(*shape) + 1j * np.random.randn(*shape)) / np.sqrt(2)
            response = tf.convert_to_tensor(channel, dtype=tf.complex64)
        else:
            gains, delays = self.tdl(batch_size, NUM_SYMBOLS, FFT_SIZE * SUBCARRIER_SPACING)
            response = tf.squeeze(
                cir_to_ofdm_channel(self.frequencies, gains, delays, normalize=True), axis=(1, 3)
            )
        received = tf.reduce_sum(response * tf.stack(signals, axis=1)[:, None], axis=2)
        # The paper uses a common symbol-energy reference in both the coded and uncoded sweeps.
        variance = ebnodb2no(ebno_db, BITS_PER_SYMBOL, coderate=1.0)
        std = tf.sqrt(variance / 2)
        noise = tf.complex(
            tf.random.normal(tf.shape(received), stddev=std),
            tf.random.normal(tf.shape(received), stddev=std),
        )
        channel = np.broadcast_to(
            response.numpy().transpose(0, 3, 4, 1, 2),
            (batch_size, NUM_SYMBOLS, FFT_SIZE, self.config.streams, self.config.streams),
        )
        return FrameBatch(
            (received + noise).numpy(), grids, channel, float(variance), pilot, information_bits
        )
