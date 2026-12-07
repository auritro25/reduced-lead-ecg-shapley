from __future__ import annotations

from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CONFIG_DIR = (
    PROJECT_ROOT
    / "configs"
    / "core72"
)

CACHE_DIR = (
    r"E:\ECG_Datasets\cache_anylead_250hz_10s"
)

DOMAINS = [
    "chapman_shaoxing",
    "cpsc2018",
    "cpsc_extra",
    "georgia",
    "ningbo",
    "ptbxl",
]

METHODS = {
    "erm": "erm",
    "domain_dro": "domain",
    "lead_dro": "lead",
    "joint_dro": "joint",
}

SEEDS = [
    42,
    123,
    2026,
]


def make_config(
    method_name: str,
    dro_mode: str,
    domain: str,
    seed: int,
):

    return {
        "seed": seed,
        "device": "auto",

        "output_dir": (
            f"outputs/core72/"
            f"{method_name}/"
            f"holdout_{domain}/"
            f"seed_{seed}"
        ),

        "data": {
            "mode": "cached",
            "manifest": (
                f"data/lodo/"
                f"holdout_{domain}.csv"
            ),
            "label_map": (
                "data/"
                "label_map_scored26.json"
            ),
            "cache_dir": CACHE_DIR,
            "sampling_rate": 250,
            "duration_seconds": 10,
        },

        "model": {
            "embedding_dim": 128,
            "encoder_channels": [
                32,
                64,
                128,
            ],
            "transformer_layers": 2,
            "attention_heads": 4,
            "dropout": 0.1,
        },

        "training": {
            "batch_size": 16,
            "epochs": 10,
            "learning_rate": 0.0003,
            "weight_decay": 0.0001,

            "num_workers": 0,

            "amp": False,

            # We run the same maximum budget for every model.
            # best.pt is selected using validation macro-AUPRC.
            "early_stopping_patience": 0,
            "early_stopping_min_delta": 0.0005,

            # Reliability is outside the 72-model
            # core classification comparison.
            "reliability_loss_weight": 0.0,
            "reliability_start_epoch": 999,

            "threshold": 0.5,
        },

        "lead_masking": {
            "min_leads": 1,
            "max_leads": 12,
        },

        "dro": {
            "mode": dro_mode,
            "eta": 0.01,
            "ema": 0.9,
        },
    }


def main():

    CONFIG_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    generated = []

    for method_name, dro_mode in METHODS.items():

        for domain in DOMAINS:

            for seed in SEEDS:

                cfg = make_config(
                    method_name=method_name,
                    dro_mode=dro_mode,
                    domain=domain,
                    seed=seed,
                )

                filename = (
                    f"{method_name}"
                    f"__holdout_{domain}"
                    f"__seed_{seed}.yaml"
                )

                path = (
                    CONFIG_DIR
                    / filename
                )

                with open(
                    path,
                    "w",
                    encoding="utf-8",
                ) as f:

                    yaml.safe_dump(
                        cfg,
                        f,
                        sort_keys=False,
                        default_flow_style=False,
                    )

                generated.append(
                    path
                )

    print("=" * 72)
    print("CORE EXPERIMENT CONFIGURATION")
    print("=" * 72)

    print(
        "Methods:",
        len(METHODS),
    )

    print(
        "LODO folds:",
        len(DOMAINS),
    )

    print(
        "Seeds:",
        len(SEEDS),
    )

    print()

    print(
        "TOTAL CONFIGS:",
        len(generated),
    )

    expected = (
        len(METHODS)
        * len(DOMAINS)
        * len(SEEDS)
    )

    if len(generated) != 72:
        raise RuntimeError(
            f"Expected 72 configs, "
            f"generated {len(generated)}."
        )

    if expected != 72:
        raise RuntimeError(
            f"Experiment design "
            f"does not equal 72: "
            f"{expected}"
        )

    print()
    print(
        "CONFIG DIRECTORY:",
        CONFIG_DIR,
    )

    print()
    print(
        "CORE72 CONFIG GENERATION = PASS"
    )


if __name__ == "__main__":
    main()