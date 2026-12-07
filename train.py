from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch

from src.losses.objective import (
    TrainingObjective,
)
from src.training.trainer import (
    run_epoch,
    save_checkpoint,
    write_metrics,
)
from src.utils.config import (
    load_config,
)
from src.utils.factory import (
    build_loaders,
    build_model,
    resolve_device,
)
from src.utils.seed import (
    seed_everything,
)


def build_grad_scaler(
    enabled: bool,
):
    """
    Compatible GradScaler construction.
    """

    try:
        return torch.amp.GradScaler(
            "cuda",
            enabled=enabled,
        )

    except Exception:
        return torch.cuda.amp.GradScaler(
            enabled=enabled,
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        required=True,
    )

    args = parser.parse_args()

    cfg = load_config(
        args.config
    )

    seed_everything(
        int(
            cfg[
                "seed"
            ]
        )
    )

    device = resolve_device(
        cfg.get(
            "device",
            "auto",
        )
    )

    print(
        f"Using device: {device}"
    )

    if (
        device.type
        == "cuda"
    ):
        print(
            "GPU:",
            torch.cuda.get_device_name(
                0
            ),
        )

    (
        train_loader,
        val_loader,
        test_loader,
        num_classes,
        num_domains,
    ) = build_loaders(
        cfg
    )

    model = build_model(
        cfg,
        num_classes,
    ).to(
        device
    )

    dcfg = cfg[
        "dro"
    ]

    tcfg = cfg[
        "training"
    ]

    reliability_weight = float(
        tcfg.get(
            "reliability_loss_weight",
            0.0,
        )
    )

    reliability_enabled = (
        reliability_weight
        > 0.0
    )

    amp_enabled = bool(
        tcfg.get(
            "amp",
            True,
        )
    ) and (
        device.type
        == "cuda"
    )

    print(
        "AMP enabled:",
        amp_enabled,
    )

    print(
        "Reliability enabled:",
        reliability_enabled,
    )

    objective = TrainingObjective(
        num_domains=(
            num_domains
        ),
        num_lead_groups=7,
        dro_mode=str(
            dcfg[
                "mode"
            ]
        ),
        dro_eta=float(
            dcfg[
                "eta"
            ]
        ),
        dro_ema=float(
            dcfg[
                "ema"
            ]
        ),
        reliability_weight=(
            reliability_weight
        ),
        device=device,
    ).to(
        device
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(
            tcfg[
                "learning_rate"
            ]
        ),
        weight_decay=float(
            tcfg[
                "weight_decay"
            ]
        ),
    )

    scaler = build_grad_scaler(
        amp_enabled
    )

    out_dir = Path(
        cfg[
            "output_dir"
        ]
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    max_epochs = int(
        tcfg[
            "epochs"
        ]
    )

    patience = int(
        tcfg.get(
            "early_stopping_patience",
            0,
        )
    )

    min_delta = float(
        tcfg.get(
            "early_stopping_min_delta",
            0.0,
        )
    )

    best = -math.inf
    bad_epochs = 0

    history = {}

    total_start = (
        time.perf_counter()
    )

    for epoch in range(
        1,
        max_epochs + 1,
    ):

        epoch_start = (
            time.perf_counter()
        )

        train_reliability = (
            reliability_enabled
            and epoch
            >= int(
                tcfg.get(
                    "reliability_start_epoch",
                    1,
                )
            )
        )

        (
            train_loss,
            train_metrics,
        ) = run_epoch(
            model=model,
            loader=train_loader,
            objective=objective,
            optimizer=optimizer,
            device=device,
            threshold=float(
                tcfg[
                    "threshold"
                ]
            ),
            train_reliability=(
                train_reliability
            ),
            training=True,
            amp_enabled=(
                amp_enabled
            ),
            scaler=scaler,
        )

        with torch.no_grad():

            (
                val_loss,
                val_metrics,
            ) = run_epoch(
                model=model,
                loader=val_loader,
                objective=objective,
                optimizer=optimizer,
                device=device,
                threshold=float(
                    tcfg[
                        "threshold"
                    ]
                ),
                train_reliability=(
                    train_reliability
                ),
                training=False,
                amp_enabled=(
                    amp_enabled
                ),
                scaler=None,
            )

        score = float(
            val_metrics[
                "macro_auprc"
            ]
        )

        epoch_seconds = (
            time.perf_counter()
            - epoch_start
        )

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_macro_AUPRC={score:.4f} | "
            f"time={epoch_seconds / 60:.1f} min"
        )

        history[
            str(
                epoch
            )
        ] = {
            "train_loss": (
                train_loss
            ),
            "val_loss": (
                val_loss
            ),
            "train_metrics": (
                train_metrics
            ),
            "val_metrics": (
                val_metrics
            ),
            "epoch_seconds": (
                epoch_seconds
            ),
        }

        write_metrics(
            out_dir
            / "history.json",
            history,
        )

        improved = (
            not math.isnan(
                score
            )
            and score
            > (
                best
                + min_delta
            )
        )

        if improved:

            best = score

            bad_epochs = 0

            save_checkpoint(
                out_dir
                / "best.pt",
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_metric=best,
                config=cfg,
            )

        else:

            bad_epochs += 1

        if (
            patience > 0
            and bad_epochs
            >= patience
        ):

            print(
                "Early stopping at "
                f"epoch {epoch}. "
                f"Best validation "
                f"AUPRC={best:.4f}"
            )

            break

    best_path = (
        out_dir
        / "best.pt"
    )

    if not best_path.exists():
        raise RuntimeError(
            "No valid best checkpoint "
            "was created."
        )

    checkpoint = torch.load(
        best_path,
        map_location=device,
    )

    model.load_state_dict(
        checkpoint[
            "model"
        ]
    )

    with torch.no_grad():

        (
            test_loss,
            test_metrics,
        ) = run_epoch(
            model=model,
            loader=test_loader,
            objective=objective,
            optimizer=optimizer,
            device=device,
            threshold=float(
                tcfg[
                    "threshold"
                ]
            ),
            train_reliability=(
                reliability_enabled
            ),
            training=False,
            amp_enabled=(
                amp_enabled
            ),
            scaler=None,
        )

    total_seconds = (
        time.perf_counter()
        - total_start
    )

    final = {
        "best_epoch": int(
            checkpoint[
                "epoch"
            ]
        ),
        "best_val_macro_auprc": float(
            checkpoint[
                "best_metric"
            ]
        ),
        "test_loss": (
            test_loss
        ),
        "test_metrics": (
            test_metrics
        ),
        "total_training_seconds": (
            total_seconds
        ),
    }

    write_metrics(
        out_dir
        / "test_metrics.json",
        final,
    )

    print(
        "Best epoch:",
        checkpoint[
            "epoch"
        ],
    )

    print(
        "Final test metrics:",
        final,
    )


if __name__ == "__main__":
    main()