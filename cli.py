import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Run the MIMO-OFDM pilot generalization experiments."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    fingerprint = commands.add_parser(
        "fingerprint", help="Plot the two pilot gain profiles on CPU."
    )
    fingerprint.add_argument("--output", type=Path, default=Path("results/fingerprint"))
    fingerprint.add_argument("--ibo-db", type=float, default=3.0)
    for command, label in (
        ("run", "Run a BER experiment."),
        ("coded", "Run an LDPC BLER experiment."),
    ):
        experiment = commands.add_parser(command, help=label)
        experiment.add_argument("preset", help="Experiment preset listed in the README.")
        experiment.add_argument("--output", type=Path)
        experiment.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        experiment.add_argument(
            "--seed", type=int, nargs="+", help="Use only the specified training seed indices."
        )
        experiment.add_argument(
            "--quick", action="store_true", help="Use a reduced workload to check the pipeline."
        )
    args = parser.parse_args()

    if args.command == "fingerprint":
        from .fingerprint import run_fingerprint

        run_fingerprint(args.output, args.ibo_db)
        return

    if args.seed and min(args.seed) < 0:
        parser.error("training seed indices must be nonnegative")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    try:
        import torch  # noqa: I001 - Load PyTorch before TensorFlow, as in the original notebooks.
        import tensorflow as tf
    except ModuleNotFoundError as error:
        parser.error(
            f"Missing {error.name}. Install the simulation dependencies with pip install -e '.[simulation]'."
        )
    tf.config.set_visible_devices([], "GPU")

    from .configurations import STUDIES
    from .experiments import run_study, torch_device

    coded = args.command == "coded"
    choices = (
        ("coded-rapp", "coded-long", "coded-channel-norm", "nrx-memory")
        if coded
        else tuple(name for name in STUDIES if not name.startswith("coded-"))
    )
    if args.preset not in choices:
        parser.error(f"choose a preset from {', '.join(choices)}")
    device = torch_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    suffix = "-quick" if args.quick else ""
    prefix = "coded-" if coded and not args.preset.startswith("coded-") else ""
    output = args.output or Path("results") / f"{prefix}{args.preset}{suffix}"
    seeds = sorted(set(args.seed)) if args.seed is not None else None
    run_study(args.preset, output, device, seeds, args.quick, coded=coded)


if __name__ == "__main__":
    main()
