import csv

import numpy as np

from .amplifiers import apply_pa
from .signals import CONSTELLATION, FFT_SIZE, pilot_sequence


def _through_pa(grid, ibo_db):
    waveform = np.fft.ifft(np.fft.ifftshift(grid, axes=-1), norm="ortho")
    distorted = apply_pa(waveform, "rapp", ibo_db)
    return np.fft.fftshift(np.fft.fft(distorted, norm="ortho"), axes=-1)


def run_fingerprint(output, ibo_db):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    data = CONSTELLATION[np.random.RandomState(7).randint(16, size=(512 * 14, FFT_SIZE))]
    distorted = _through_pa(data, ibo_db)
    gain = np.sum(distorted * data.conj()) / np.sum(np.abs(data) ** 2)
    evm = np.linalg.norm(distorted - gain * data) / np.linalg.norm(gain * data)
    pilots = {seed: pilot_sequence(seed) for seed in (42, 123)}
    factors = {seed: _through_pa(pilot, ibo_db) / pilot for seed, pilot in pilots.items()}
    with (output / "pilot_gain.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("pilot_seed", "subcarrier", "gain_real", "gain_imag", "gain_magnitude"))
        for seed, factor in factors.items():
            for index, value in enumerate(factor, 1):
                writer.writerow((seed, index, value.real, value.imag, abs(value)))

    fig, ax = plt.subplots(figsize=(8, 3.4), layout="constrained")
    for seed, factor in factors.items():
        ax.plot(np.arange(1, FFT_SIZE + 1), np.abs(factor), linewidth=1.35, label=f"Pilot {seed}")
    ax.axhline(abs(gain), color="0.3", linestyle="--", linewidth=1, label="Data gain")
    ax.set(xlabel="Subcarrier", ylabel=r"Pilot gain $|b_k|$", xlim=(1, FFT_SIZE))
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, ncols=3)
    fig.savefig(output / "pilot_fingerprint.png", dpi=160)
    plt.close(fig)
    print(f"Data gain magnitude {abs(gain):.4f}, data EVM {100 * evm:.2f}%")
    print(f"Results saved in {output.resolve()}")
