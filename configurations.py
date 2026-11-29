from dataclasses import dataclass, field, replace

from .link import LinkConfig
from .signals import (
    LEGACY_PILOTS,
    NR_DEFAULT,
    POOL_BASE,
    TRAIN_PILOT,
    UNSEEN_PILOTS,
    VALIDATION_PILOT,
    NRPilot,
    PilotPool,
    nr_unseen_pilots,
)


@dataclass(frozen=True)
class Arm:
    name: str
    training_pilot: int | str | NRPilot | PilotPool
    seed_count: int
    link: LinkConfig = field(default_factory=LinkConfig)
    model: str = "nrx"
    front_end: str = "plain"
    block_size: int = 1
    per_channel: bool = False
    pilot_input: bool = False
    zero_raw_pilots: bool = False
    reference: str | None = None
    initialization_offset: int = 0
    training_seed_offset: int = 0


@dataclass(frozen=True)
class PilotGroup:
    name: str
    pilots: tuple
    batches: int
    frames: int


@dataclass(frozen=True)
class Study:
    arms: tuple[Arm, ...]
    iterations: int
    seed_base: int
    pilot_groups: tuple[PilotGroup, ...]
    comparison_pilot: int | NRPilot = TRAIN_PILOT
    validation_pilot: int | NRPilot = VALIDATION_PILOT
    memorizer_pilot: int | NRPilot = TRAIN_PILOT
    independent_test_seeds: bool = False
    seed_stride: int = 1
    pool_unseen: bool = True
    stage_seed_base: int | None = None
    test_seed: int = 777
    baselines: tuple[str, ...] = ("plain", "lin9", "lm100", "pa", "pa-lin9", "memorizer")


def pair(name, seeds, **kwargs):
    return (
        Arm(f"{name}-fixed", TRAIN_PILOT, seeds, reference=f"{name}-random", **kwargs),
        Arm(f"{name}-random", "random", seeds, **kwargs),
    )


MAIN_PILOTS = (
    PilotGroup("reference", (TRAIN_PILOT,), 8, 128),
    PilotGroup("legacy", LEGACY_PILOTS, 8, 128),
    PilotGroup("random", ("random",), 8, 128),
    PilotGroup("unseen", UNSEEN_PILOTS, 1, 64),
)

PSN_PILOTS = (
    PilotGroup("reference", (TRAIN_PILOT,), 8, 128),
    PilotGroup("unseen", LEGACY_PILOTS, 8, 128),
    PilotGroup("random", ("random",), 8, 128),
)

LINEAR = LinkConfig(pa="linear")


def stage_pair(name, seeds, block_size, **kwargs):
    return pair(name, seeds, model="stage", block_size=block_size, **kwargs)


STUDIES = {
    "nrx": Study(
        pair("rapp", 8)
        + (
            Arm("linear-fixed", 42, 8, LINEAR, reference="linear-random"),
            Arm("linear-random", "random", 5, LINEAR),
        ),
        4000,
        71000,
        MAIN_PILOTS,
    ),
    "nrx-long": Study(
        (
            Arm("rapp-fixed", 42, 6, reference="rapp-random"),
            Arm("rapp-random", "random", 5),
            Arm("linear-fixed", 42, 4, LINEAR),
        ),
        36000,
        71000,
        MAIN_PILOTS,
    ),
    "nrx-variants": Study(
        pair("rapp", 5)
        + pair("linear", 5, link=LINEAR)
        + pair("rapp-channel-norm", 5, per_channel=True)
        + pair("linear-channel-norm", 5, link=LINEAR, per_channel=True)
        + pair("rapp-pilot-input", 5, pilot_input=True)
        + pair("rapp-masked-pilots", 5, zero_raw_pilots=True)
        + pair("linear-masked-pilots", 5, link=LINEAR, zero_raw_pilots=True)
        + (
            Arm(
                "linear-cpe-fixed",
                42,
                5,
                LinkConfig(pa="linear", phase_noise="cpe"),
                reference="linear-random",
            ),
            Arm("linear-phase-noise-off-fixed", 42, 5, LinkConfig(pa="linear", phase_noise="off")),
        ),
        4000,
        71000,
        MAIN_PILOTS,
    ),
    "nrx-memory": Study(
        pair("wiener-hammerstein", 5, link=LinkConfig(pa="wh"))
        + pair("memory-polynomial", 5, link=LinkConfig(pa="mp")),
        4000,
        71000,
        MAIN_PILOTS,
    ),
    "psn": Study(
        stage_pair("psn", 10, 1) + stage_pair("smn", 10, 64, initialization_offset=1),
        500,
        9001,
        PSN_PILOTS,
        independent_test_seeds=True,
        seed_stride=10,
        pool_unseen=False,
        test_seed=509001,
    ),
    "sharing": Study(
        tuple(
            Arm(f"block-{size}", 42, 20, model="stage", block_size=size, initialization_offset=i)
            for i, size in enumerate((1, 2, 4, 8, 16, 64))
        ),
        500,
        7001,
        (PilotGroup("reference", (42,), 8, 128),),
        independent_test_seeds=True,
        seed_stride=10,
        test_seed=500001,
    ),
}

STUDIES["psn-iid"] = replace(
    STUDIES["psn"],
    arms=tuple(replace(arm, link=LinkConfig(channel="iid")) for arm in STUDIES["psn"].arms),
    seed_base=9000,
    test_seed=509000,
)

STUDIES["psn-controls"] = Study(
    tuple(
        Arm(
            f"{condition}-{model}",
            TRAIN_PILOT,
            5,
            LinkConfig(clean_pilots=clean),
            model="stage",
            front_end=front,
            block_size=block_size,
            initialization_offset=offset,
        )
        for condition, front, clean in (
            ("distorted", "plain", False),
            ("ideal-channel", "ideal", False),
            ("clean-pilots", "plain", True),
        )
        for offset, (model, block_size) in enumerate((("psn", 1), ("smn", 64)))
    ),
    500,
    11001,
    (PilotGroup("reference", (TRAIN_PILOT,), 8, 128),),
    independent_test_seeds=True,
    seed_stride=10,
    test_seed=511001,
    baselines=("plain", "ideal"),
)

STUDIES["psn-controls-iid"] = replace(
    STUDIES["psn-controls"],
    arms=tuple(
        replace(arm, link=replace(arm.link, channel="iid")) for arm in STUDIES["psn-controls"].arms
    ),
    seed_base=11000,
    test_seed=511000,
)

_four_streams = LinkConfig(streams=4)
STUDIES["psn-4x4"] = Study(
    (
        Arm(
            "psn-fixed",
            42,
            6,
            _four_streams,
            model="stage",
            initialization_offset=9,
            training_seed_offset=7,
        ),
        Arm("psn-pa-random", "random", 6, _four_streams, model="stage", front_end="pa"),
        Arm(
            "smn-pa-random",
            "random",
            6,
            _four_streams,
            model="stage",
            front_end="pa",
            block_size=64,
            initialization_offset=1,
        ),
    ),
    500,
    51100,
    (
        PilotGroup("reference", (42,), 4, 64),
        PilotGroup("unseen", (123,), 4, 64),
        PilotGroup("random", ("random",), 4, 64),
    ),
    independent_test_seeds=True,
    seed_stride=10,
    test_seed=551100,
)

STUDIES["nr-dmrs"] = Study(
    tuple(
        arm
        for model, seeds in (("nrx", 4), ("stage", 5))
        for arm in (
            Arm(f"{model}-fixed", NR_DEFAULT, seeds, model=model, reference=f"{model}-random"),
            Arm(f"{model}-random", "random-nr", seeds, model=model),
        )
    ),
    4000,
    72000,
    (
        PilotGroup("reference", (NR_DEFAULT,), 4, 128),
        PilotGroup("unseen", nr_unseen_pilots(), 1, 64),
        PilotGroup("other-slots", tuple(NRPilot(slot, 1, 0) for slot in range(1, 20)), 1, 64),
    ),
    comparison_pilot=NR_DEFAULT,
    validation_pilot=NRPilot(3, 555, 1),
    memorizer_pilot=NR_DEFAULT,
    stage_seed_base=500,
)

STUDIES["pilot-pools"] = Study(
    tuple(
        arm
        for model, seeds in (("nrx", 4), ("stage", 5))
        for arm in pair(model, seeds, model=model)
        + tuple(
            Arm(
                f"{model}-pool-{size}",
                PilotPool(size),
                seeds,
                model=model,
                reference=f"{model}-random",
            )
            for size in (4, 16, 64)
        )
    ),
    4000,
    72000,
    (
        PilotGroup("reference", (TRAIN_PILOT,), 4, 128),
        PilotGroup("unseen", UNSEEN_PILOTS, 1, 64),
        PilotGroup("pool", tuple(range(POOL_BASE, POOL_BASE + 64)), 1, 64),
    ),
    stage_seed_base=500,
)

STUDIES["coded-rapp"] = Study(pair("rapp", 4), 4000, 72000, MAIN_PILOTS)
STUDIES["coded-long"] = Study(
    (Arm("rapp-fixed", 42, 4), Arm("rapp-random", "random", 3)),
    36000,
    71000,
    MAIN_PILOTS,
)
STUDIES["coded-channel-norm"] = Study(
    pair("rapp-channel-norm", 2, per_channel=True),
    36000,
    71000,
    MAIN_PILOTS,
)
