import itertools

import numpy as np
import tensorflow as tf
from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
from sionna.phy.mapping import Demapper

from .experiments import evaluation_groups, memorizer, predict, symbol_truth
from .link import MIMOOFDM, seed_simulation
from .models import neural_targets
from .receivers import ReceiverFrontEnd
from .signals import BITS_PER_SYMBOL, TRAIN_PILOT

_SIONNA_BIT_ORDER = [0, 2, 1, 3]


def neural_llrs(logits):
    """Convert the receiver's Gray labels to Sionna's bit order and sign."""
    bits = logits.reshape(logits.shape[0], 2, BITS_PER_SYMBOL, *logits.shape[2:])
    ordered = -bits[:, :, _SIONNA_BIT_ORDER, :, :]
    return ordered.transpose(0, 1, 3, 4, 2).reshape(logits.shape[0] * 2, -1)


def _baseline_llrs(symbols, truth, demapper):
    estimate = symbols.reshape(-1, symbols.shape[-2] * symbols.shape[-1])
    reference = truth.reshape(estimate.shape)
    # Genie-aided error variance follows the paper's coded baseline.
    variance = np.maximum(np.mean(np.abs(estimate - reference) ** 2, axis=1), 1e-5)
    return demapper(tf.constant(estimate), tf.constant(variance[:, None])).numpy()


def evaluate_bler(study, models, device, quick):
    rates = (0.5,) if quick else (0.5, 0.75)
    snrs = (30,) if quick else (14, 18, 22, 26, 30)
    runs, frames = (1, 4) if quick else (8, 128)
    baselines = ("plain", "lin9", "pa", "memorizer")
    demapper = Demapper("app", "qam", BITS_PER_SYMBOL)
    rows = []
    for (config, _), group in evaluation_groups(models, False):
        link = MIMOOFDM(config)
        memorized = memorizer(link, TRAIN_PILOT)
        for rate in rates:
            length = link.codeword_length
            encoder = LDPC5GEncoder(int(rate * length), length)
            decoder = LDPC5GDecoder(encoder, hard_out=True, num_iter=20)
            seed_simulation(778)
            oracle = link.sample(4, 30, TRAIN_PILOT, encoder)
            logits = 20 * (neural_targets(symbol_truth(oracle, link)) - 0.5)
            recovered = decoder(tf.constant(neural_llrs(logits))).numpy()
            if not np.array_equal(recovered, oracle.information_bits.reshape(recovered.shape)):
                raise RuntimeError("LDPC decoding failed the oracle-logit bit-order check.")
            for snr in snrs:
                for pilot in (TRAIN_PILOT, "random"):
                    seed_simulation(study.test_seed + 60 + snr)
                    counts = dict.fromkeys([(method, None) for method in baselines], 0)
                    counts.update({(arm.name, seed): 0 for arm, seed in group})
                    for _ in range(runs):
                        batch = link.sample(frames, snr, pilot, encoder)
                        front = ReceiverFrontEnd(link, batch, memorized)
                        truth = symbol_truth(batch, link)
                        information = batch.information_bits.reshape(2 * frames, encoder.k)
                        llrs = {
                            (method, None): _baseline_llrs(
                                front.detect(method)[:, :, link.data_rows, :], truth, demapper
                            )
                            for method in baselines
                        }
                        cache = {}
                        for (arm, seed), model in group.items():
                            llrs[arm.name, seed] = neural_llrs(
                                predict(arm, model, front, device, cache)
                            )
                        for key, values in llrs.items():
                            decoded = decoder(tf.constant(values)).numpy()
                            counts[key] += int(
                                np.count_nonzero(np.any(decoded != information, axis=1))
                            )
                    total = 2 * frames * runs
                    for (name, seed), errors in counts.items():
                        rows.append(
                            {
                                "receiver": name,
                                "seed": seed,
                                "pa": config.pa,
                                "code_rate": rate,
                                "ebno_db": snr,
                                "pilot": str(pilot),
                                "codewords": total,
                                "errors": errors,
                                "bler": errors / total,
                            }
                        )
            print(f"Evaluated LDPC BLER for {config.pa} PA at code rate {rate:g}", flush=True)
    return rows


def snr_at_bler(points, target=0.1):
    target_log = np.log10(target)
    points = sorted(points)
    for (left_snr, left), (right_snr, right) in itertools.pairwise(points):
        if left >= target >= right and left != right:
            start, end = np.log10(np.maximum([left, right], 1e-6))
            return float(left_snr + (right_snr - left_snr) * (target_log - start) / (end - start))
    return None


def summarize_bler(rows):
    groups = {}
    for row in rows:
        key = (row["receiver"], row["seed"], row["pa"], row["code_rate"])
        groups.setdefault(key, {}).setdefault(row["pilot"], []).append(
            (row["ebno_db"], row["bler"])
        )
    result = []
    for (receiver, seed, pa, rate), curves in groups.items():
        reference = snr_at_bler(curves[str(TRAIN_PILOT)])
        random = snr_at_bler(curves["random"])
        result.append(
            {
                "receiver": receiver,
                "seed": seed,
                "pa": pa,
                "code_rate": rate,
                "reference_ebno_db": reference,
                "random_ebno_db": random,
                "loss_db": random - reference
                if random is not None and reference is not None
                else None,
            }
        )
    return result
