import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from torch.nn import functional as F

from .configurations import STUDIES
from .link import MIMOOFDM, seed_simulation
from .models import (
    LearnedStage,
    NeuralReceiver,
    SymbolLoss,
    as_tensor,
    interleave,
    neural_features,
    neural_targets,
    stage_symbols,
)
from .receivers import ReceiverFrontEnd
from .signals import POOL_BASE, PilotPool, pilot_sequence, symbol_bits


def write_csv(path, rows):
    if rows:
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)


def inputs_for(arm, front, device):
    if arm.model == "nrx":
        features = neural_features(
            front, pilot_input=arm.pilot_input, zero_raw_pilots=arm.zero_raw_pilots
        )
    else:
        features = interleave(front.detect(arm.front_end)[:, :, front.link.data_rows, :])
    return as_tensor(features, device)


def symbol_truth(batch, link):
    return batch.transmitted[:, :, link.data_rows, :]


def torch_device(requested):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable in this PyTorch installation. Use --device cpu.")
    return torch.device(requested)


def _setup_model(arm, quick, device):
    if arm.model == "stage":
        return LearnedStage(arm.link.streams, arm.block_size, layers=2 if quick else 5).to(device)
    return NeuralReceiver(
        pilot_input=arm.pilot_input,
        per_channel=arm.per_channel,
        channels=16 if quick else 128,
        blocks=2 if quick else 4,
    ).to(device)


def _validation(arm, study, link, device, quick):
    seed_simulation(778)
    for label, pilot in (
        ("reference", study.comparison_pilot),
        ("held_out", study.validation_pilot),
    ):
        batch = link.sample(4 if quick else 128, 24, pilot)
        front = ReceiverFrontEnd(link, batch, {})
        yield (
            label,
            inputs_for(arm, front, device),
            as_tensor(neural_targets(symbol_truth(batch, link)), device),
        )


def train_or_load(arm, study, seed, output, device, quick):
    is_neural = arm.model == "nrx"
    steps = 3 if quick else study.iterations if is_neural else min(study.iterations, 500)
    base = (
        study.stage_seed_base
        if not is_neural and study.stage_seed_base is not None
        else study.seed_base
    )
    train_seed = base + study.seed_stride * seed
    init_seed = train_seed if is_neural else train_seed * 100 + arm.initialization_offset
    train_batch = 4 if quick else 64 if not is_neural and arm.link.streams == 2 else 32
    config = json.dumps(
        {
            "arm": asdict(arm),
            "study": asdict(study),
            "seed": seed,
            "steps": steps,
            "quick": quick,
            "device": device.type,
        },
        sort_keys=True,
    )
    checkpoint = output / "models" / f"{arm.name}-seed{seed}.pt"
    torch.manual_seed(init_seed)
    model = _setup_model(arm, quick, device)
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["config"] != config:
            raise SystemExit(
                f"Configuration changed for {checkpoint}. Choose a new --output directory."
            )
        model.load_state_dict(saved["state"])
        if not checkpoint.with_suffix(".csv").exists():
            write_csv(checkpoint.with_suffix(".csv"), saved["curve"])
        return model.eval()

    print(f"Training {arm.name}, seed {seed}, {steps:,} iterations on {device.type}", flush=True)
    link = MIMOOFDM(arm.link)
    validation = list(_validation(arm, study, link, device, quick)) if is_neural else []
    seed_simulation(train_seed + arm.training_seed_offset)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=1e-5)
    amp = is_neural and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    symbol_loss = SymbolLoss().to(device) if not is_neural else None
    curve = []
    for step in range(1, steps + 1):
        # Draw the training pilot before the SNR, as in the study notebooks.
        pilot = pilot_sequence(arm.training_pilot)
        ebno = np.random.uniform(10, 30 if is_neural else 25)
        batch = link.sample(train_batch, ebno, pilot)
        front = ReceiverFrontEnd(link, batch, {})
        inputs = inputs_for(arm, front, device)
        truth = symbol_truth(batch, link)
        optimizer.zero_grad(set_to_none=True)
        if is_neural:
            target = as_tensor(neural_targets(truth), device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                output_grid = model(inputs)
            loss = F.binary_cross_entropy_with_logits(
                output_grid[:, :, link.data_rows, :].float(), target
            )
        else:
            target = as_tensor(symbol_bits(truth), device)
            estimates, layers = model(inputs)
            loss = symbol_loss(estimates, target, batch.noise_variance)
            for index, intermediate in enumerate(layers[:-1], 1):
                loss = loss + (0.3 * index / len(layers)) * symbol_loss(
                    intermediate, target, batch.noise_variance
                )
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        if step % max(1, steps // 20) == 0 or step == steps:
            row = {"iteration": step, "train_loss": float(loss.detach())}
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                for label, features, target in validation:
                    logits = model(features)[:, :, link.data_rows, :].float()
                    row[f"validation_{label}"] = float(
                        F.binary_cross_entropy_with_logits(logits, target)
                    )
            curve.append(row)
        if step % max(1, steps // 10) == 0 or step == steps:
            print(f"  {step:,}/{steps:,}  loss {float(loss.detach()):.4f}", flush=True)

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint.with_suffix(".tmp")
    torch.save({"config": config, "state": model.state_dict(), "curve": curve}, temporary)
    temporary.replace(checkpoint)
    write_csv(checkpoint.with_suffix(".csv"), curve)
    return model.eval()


def memorizer(link, pilot_spec):
    reference = pilot_sequence(pilot_spec)
    return {"memorizer": link.pilot_output(reference) / reference / link.data_gain}


def predict(arm, model, front, device, cache):
    key = (arm.model, arm.pilot_input, arm.zero_raw_pilots, arm.front_end)
    if key not in cache:
        cache[key] = inputs_for(arm, front, device)
    with (
        torch.inference_mode(),
        torch.autocast(
            device.type, dtype=torch.float16, enabled=arm.model == "nrx" and device.type == "cuda"
        ),
    ):
        output = model(cache[key])
    if arm.model == "nrx":
        return output[:, :, front.link.data_rows, :].float().cpu().numpy()
    return stage_symbols(output[0].cpu().numpy())


def evaluation_groups(models, independent_test_seeds):
    groups = {}
    for (arm, seed), model in models.items():
        key = (arm.link, seed if independent_test_seeds else None)
        groups.setdefault(key, {})[(arm, seed)] = model
    return groups.items()


def evaluate_ber(study, models, device, quick):
    rows = []
    metrics = {}
    snrs = (30,) if quick else (18, 24, 30)
    for (link_config, test_seed), group in evaluation_groups(models, study.independent_test_seeds):
        link = MIMOOFDM(link_config)
        baselines = study.baselines
        memorized = memorizer(link, study.memorizer_pilot) if "memorizer" in baselines else {}
        seed_simulation(study.test_seed + (test_seed or 0) * study.seed_stride)
        for pilot_group in study.pilot_groups:
            pilots = pilot_group.pilots[:2] if quick else pilot_group.pilots
            for pilot in pilots:
                for snr in snrs:
                    base_errors = dict.fromkeys(baselines, 0)
                    model_errors = dict.fromkeys(group, 0)
                    total = 0
                    for _ in range(1 if quick else pilot_group.batches):
                        batch = link.sample(4 if quick else pilot_group.frames, snr, pilot)
                        front = ReceiverFrontEnd(link, batch, memorized)
                        truth = symbol_truth(batch, link)
                        bits = symbol_bits(truth)
                        targets = neural_targets(truth) if link_config.streams == 2 else None
                        total += bits.size
                        for method in baselines:
                            detected = front.detect(method)[:, :, link.data_rows, :]
                            base_errors[method] += int(
                                np.count_nonzero(symbol_bits(detected) != bits)
                            )
                        cache = {}
                        for (arm, seed), model in group.items():
                            output = predict(arm, model, front, device, cache)
                            actual = (output > 0) if arm.model == "nrx" else symbol_bits(output)
                            expected = targets if arm.model == "nrx" else bits
                            model_errors[arm, seed] += int(np.count_nonzero(actual != expected))
                    common = {
                        "channel": link_config.channel,
                        "pa": link_config.pa,
                        "ibo_db": link_config.ibo_db,
                        "phase_noise": link_config.phase_noise,
                        "clean_pilots": link_config.clean_pilots,
                        "streams": link_config.streams,
                        "pilot_group": pilot_group.name,
                        "pilot": str(pilot),
                        "ebno_db": snr,
                        "bits": total,
                    }
                    for method, errors in base_errors.items():
                        rows.append(
                            dict(
                                receiver=method,
                                training_seed="",
                                test_seed=test_seed,
                                **common,
                                errors=errors,
                                ber=errors / total,
                            )
                        )
                    for (arm, seed), errors in model_errors.items():
                        rows.append(
                            dict(
                                receiver=arm.name,
                                training_seed=seed,
                                test_seed=test_seed,
                                **common,
                                errors=errors,
                                ber=errors / total,
                            )
                        )
                        reference = base_errors[arm.front_end]
                        metrics.setdefault((arm, seed, snr), []).append(
                            (pilot_group.name, pilot, errors, reference, total)
                        )
        print(
            f"Evaluated BER for {link_config.streams}x{link_config.streams} {link_config.channel}, {link_config.pa}",
            flush=True,
        )
    return rows, _gaps(study, metrics)


def _reduction(pilots, pool):
    if not pilots:
        return None
    ber = np.array([(errors / total, baseline / total) for _, _, errors, baseline, total in pilots])
    ber = np.maximum(ber, 1e-7)
    if pool:
        ber = ber.sum(axis=0, keepdims=True)
    return float(100 * np.mean(1 - ber[:, 0] / ber[:, 1]))


def _gaps(study, metrics):
    gaps = {}
    for (arm, seed, snr), observations in metrics.items():
        if isinstance(arm.training_pilot, PilotPool):
            reference = [
                row
                for row in observations
                if row[0] == "pool" and row[1] < POOL_BASE + arm.training_pilot.size
            ]
        else:
            reference = [row for row in observations if row[0] == "reference"]
        unseen = [row for row in observations if row[0] == "unseen"]
        reference_gain = _reduction(reference, pool=True)
        unseen_gain = _reduction(unseen, pool=study.pool_unseen)
        gap = (
            reference_gain - unseen_gain
            if unseen_gain is not None and not isinstance(arm.training_pilot, PilotPool)
            else None
        )
        gaps[arm.name, seed, snr] = {
            "receiver": arm.name,
            "seed": seed,
            "ebno_db": snr,
            "reference_reduction_pct": reference_gain,
            "unseen_reduction_pct": unseen_gain,
            "gap_pp": gap,
            "offset_corrected_gap_pp": None,
            "unseen_cost_pp": None,
        }
    for arm, seed, snr in metrics:
        row = gaps[arm.name, seed, snr]
        control = gaps.get((arm.reference, seed, snr))
        if control is not None and row["unseen_reduction_pct"] is not None:
            row["unseen_cost_pp"] = control["unseen_reduction_pct"] - row["unseen_reduction_pct"]
            if row["gap_pp"] is not None:
                row["offset_corrected_gap_pp"] = row["gap_pp"] - control["gap_pp"]
    return list(gaps.values())


def summarize_gaps(rows):
    groups = {}
    for row in rows:
        for metric, value in row.items():
            if metric not in ("receiver", "seed", "ebno_db") and value is not None:
                groups.setdefault((row["receiver"], row["ebno_db"], metric), []).append(value)
    summary = []
    for (receiver, snr, metric), values in groups.items():
        count = len(values)
        mean = float(np.mean(values))
        radius = float(stats.t.ppf(0.975, count - 1) * stats.sem(values)) if count > 1 else None
        summary.append(
            {
                "receiver": receiver,
                "ebno_db": snr,
                "metric": metric,
                "seeds": count,
                "mean": mean,
                "ci95_low": mean - radius if radius is not None else None,
                "ci95_high": mean + radius if radius is not None else None,
            }
        )
    return summary


def run_study(name, output: Path, device, seeds, quick, coded=False):
    study = STUDIES[name]
    models = {}
    for arm in study.arms:
        selected = range(1 if quick else arm.seed_count) if seeds is None else seeds
        for seed in selected:
            if seed < arm.seed_count:
                models[arm, seed] = train_or_load(arm, study, seed, output, device, quick)
    if not models:
        raise SystemExit("None of the selected seeds is in this experiment.")
    if coded:
        from .coded import evaluate_bler, summarize_bler

        rows = evaluate_bler(study, models, device, quick)
        write_csv(output / "bler.csv", rows)
        write_csv(output / "bler_thresholds.csv", summarize_bler(rows))
    else:
        rows, gaps = evaluate_ber(study, models, device, quick)
        write_csv(output / "ber.csv", rows)
        write_csv(output / "pilot_gaps.csv", gaps)
        write_csv(output / "summary.csv", summarize_gaps(gaps))
    print(f"Results saved in {output.resolve()}")
