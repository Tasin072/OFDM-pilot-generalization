# Pilot generalization in learned MIMO-OFDM receivers

Research code for **Fixed pilot sequences can overstate the gains of learned MIMO-OFDM receivers under power amplifier distortion** by Mohammad Tasin and Al-Imran.

A nonlinear power amplifier distorts OFDM pilot sequences in a sequence-specific way. This study tests how much of a learned receiver's bit error rate (BER) improvement carries over from the training pilot to unseen pilots. The experiments compare fixed, random, and pooled pilot training against conventional receivers and evaluate the impact on an LDPC-coded link.

In the manuscript, the 4,000-iteration neural receiver trained on one pilot reduced BER by 28.0% on that pilot at 30 dB. Across 32 unseen pilots, its BER rose by 16.9% relative to the conventional receiver. Random-pilot training yielded a 30.3% BER reduction on those unseen pilots.

## Quick start

Use Python 3.11 or 3.12 in a virtual environment. From the repository root, run the NumPy pilot-fingerprint example.

```sh
python -m pip install -e .
ofdm-study fingerprint
```

This writes a plot and per-subcarrier gains for BPSK pilot seeds 42 and 123 to `results/fingerprint/`. The default settings use the paper's 64-subcarrier Rapp PA case at 3 dB input back-off.

For the link experiments, install the simulation dependencies and run a short CPU check.

```sh
python -m pip install -e ".[simulation]"
ofdm-study run nrx --quick --device cpu
ofdm-study coded coded-rapp --quick --device cpu
```

The quick runs use smaller models, three training iterations, and small test batches to exercise the code. Full runs use Sionna PHY 1.2.2 for the communications link and PyTorch for the learned receivers. Use a CUDA-enabled PyTorch build for the full neural-receiver runs. The 36,000-iteration runs can take several hours per model.

## Experiments

| Command | Manuscript result |
| --- | --- |
| `ofdm-study run psn` | Fixed and random BPSK training for the per-subcarrier network (PSN) and shared-matrix network (SMN) on 2×2 TDL-A. Use `psn-iid` for i.i.d. Rayleigh. |
| `ofdm-study run psn-4x4` | 4×4 TDL-A pilot comparison with plain and PA-aware channel estimates. |
| `ofdm-study run psn-controls` | PSN and SMN with ideal channel knowledge or pilots that bypass the PA. Use `psn-controls-iid` for i.i.d. Rayleigh. |
| `ofdm-study run sharing` | Matrix sharing across blocks of 1 to 64 subcarriers. |
| `ofdm-study run nrx` | The 4,000-iteration neural receiver (NRX) with Rapp and linear PAs. |
| `ofdm-study run nrx-long` | The 36,000-iteration neural receiver. |
| `ofdm-study run nrx-variants` | Pilot conditioning, masked raw pilot inputs, per-channel normalization, and phase-noise controls. |
| `ofdm-study run nr-dmrs` | NR Gold-sequence pilots with fixed and varying DMRS configurations. |
| `ofdm-study run pilot-pools` | BPSK pilot pools of 4, 16, and 64 sequences compared with fixed and random training. |
| `ofdm-study run nrx-memory` | Wiener–Hammerstein and memory-polynomial PAs. |
| `ofdm-study coded coded-rapp` | 5G LDPC block error rate (BLER) after 4,000 training iterations. Use `coded-long` and `coded-channel-norm` for long-trained models, or `nrx-memory` for PAs with memory. |

Append `--seed 0 --device cuda` to run a single seed on a GPU. Omit `--seed` for the full preset. Append `--output PATH` to choose an output directory. Completed model checkpoints are reused when the configuration matches.

### Reading the results

- `ber.csv` records the error counts and BER on each test pilot. Learned receivers and training-free references use the same frames within each evaluation group.
- `pilot_gaps.csv` reports BER reductions relative to the receiver's input reference, the gap between the reference and unseen pilots, and paired comparisons with random-pilot training where available. `summary.csv` reports means and 95% Student-*t* intervals over training seeds.
- `bler.csv` records codeword error counts. `bler_thresholds.csv` gives the interpolated SNR at 0.1 BLER and the loss on unseen pilots when both curves cross that threshold within the sweep.

This repository packages the main experiments from the revised manuscript. It generates fresh frames with explicit NumPy, TensorFlow, and Sionna seeds. Exact values can differ from the original notebook runs. The manuscript and supplement describe the full experiment and statistical analysis, including the additional diagnostics and hypothesis tests.

## Code layout

| Module | Role |
| --- | --- |
| `signals.py`, `amplifiers.py`, `link.py` | Pilot sequences, PA models, and the MIMO-OFDM simulator |
| `receivers.py`, `models.py` | LS estimates, smoothing, LMMSE detection, phase tracking, and learned receivers |
| `configurations.py`, `experiments.py`, `coded.py` | Presets, training, and paired BER and BLER evaluation |
| `fingerprint.py` | CPU-only pilot-distortion example |

## Citation

Mohammad Tasin and Al-Imran. *Fixed pilot sequences can overstate the gains of learned MIMO-OFDM receivers under power amplifier distortion.*

## License

Released under the [MIT License](LICENSE). Copyright © 2026 Mohammad Tasin and Al-Imran.
