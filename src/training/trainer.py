from __future__ import annotations

from pathlib import Path
from typing import Dict

import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.evaluation.metrics import (
    multilabel_metrics,
)
from src.evaluation.selective import (
    selective_metrics,
)


def move_batch(
    batch: Dict,
    device: torch.device,
) -> Dict:

    out = {}

    non_blocking = (
        device.type
        == "cuda"
    )

    for key, value in batch.items():

        if torch.is_tensor(
            value
        ):

            out[key] = value.to(
                device,
                non_blocking=(
                    non_blocking
                ),
            )

        else:

            out[key] = value

    return out


def get_amp_dtype(
    device: torch.device,
    amp_enabled: bool,
):

    if (
        not amp_enabled
        or device.type != "cuda"
    ):

        return None

    if (
        torch.cuda
        .is_bf16_supported()
    ):

        return (
            torch.bfloat16
        )

    return torch.float16


def run_epoch(
    model,
    loader: DataLoader,
    objective,
    optimizer,
    device: torch.device,
    threshold: float,
    train_reliability: bool,
    training: bool,
    return_outputs: bool = False,
    amp_enabled: bool = False,
    scaler=None,
):

    # ========================================================
    # CRITICAL:
    #
    # Both model AND objective must switch modes.
    #
    # This ensures AdaptiveGroupDRO updates its weights only
    # during training and remains frozen during val/test.
    # ========================================================

    model.train(
        training
    )

    objective.train(
        training
    )

    use_amp = bool(
        amp_enabled
        and device.type
        == "cuda"
    )

    amp_dtype = (
        get_amp_dtype(
            device,
            use_amp,
        )
    )

    use_scaler = bool(
        training
        and use_amp
        and amp_dtype
        == torch.float16
        and scaler
        is not None
    )

    losses = []

    all_targets = []
    all_probs = []
    all_reliability = []

    all_patient_ids = []
    all_domain_ids = []
    all_lead_group_ids = []

    iterator = tqdm(
        loader,
        leave=False,
    )

    for (
        batch_index,
        batch,
    ) in enumerate(
        iterator
    ):

        batch = move_batch(
            batch,
            device,
        )

        if training:

            optimizer.zero_grad(
                set_to_none=True
            )

        with torch.autocast(
            device_type=(
                device.type
            ),
            dtype=(
                amp_dtype
                if amp_dtype
                is not None
                else torch.float32
            ),
            enabled=(
                use_amp
            ),
        ):

            (
                diagnosis_logits,
                reliability_logits,
            ) = model(
                batch[
                    "signals"
                ],
                batch[
                    "lead_ids"
                ],
                batch[
                    "lead_mask"
                ],
            )

            if not torch.isfinite(
                diagnosis_logits
            ).all():

                raise RuntimeError(
                    "Non-finite diagnosis "
                    "logits detected in "
                    f"batch {batch_index}."
                )

            if not torch.isfinite(
                reliability_logits
            ).all():

                raise RuntimeError(
                    "Non-finite reliability "
                    "logits detected in "
                    f"batch {batch_index}."
                )

            (
                loss,
                _,
            ) = objective(
                diagnosis_logits=(
                    diagnosis_logits
                ),
                reliability_logits=(
                    reliability_logits
                ),
                targets=(
                    batch[
                        "targets"
                    ]
                ),
                domain_ids=(
                    batch[
                        "domain_ids"
                    ]
                ),
                lead_group_ids=(
                    batch[
                        "lead_group_ids"
                    ]
                ),
                threshold=(
                    threshold
                ),
                train_reliability=(
                    train_reliability
                ),
            )

        if not torch.isfinite(
            loss
        ):

            raise RuntimeError(
                "Non-finite loss "
                "detected in batch "
                f"{batch_index}."
            )

        if training:

            if use_scaler:

                scaler.scale(
                    loss
                ).backward()

                scaler.unscale_(
                    optimizer
                )

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=5.0,
                )

                scaler.step(
                    optimizer
                )

                scaler.update()

            else:

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=5.0,
                )

                optimizer.step()

        losses.append(
            float(
                loss
                .detach()
                .float()
                .cpu()
            )
        )

        all_targets.append(
            batch[
                "targets"
            ]
            .detach()
            .float()
            .cpu()
            .numpy()
        )

        all_probs.append(
            torch.sigmoid(
                diagnosis_logits
                .float()
            )
            .detach()
            .cpu()
            .numpy()
        )

        all_reliability.append(
            torch.sigmoid(
                reliability_logits
                .float()
            )
            .detach()
            .cpu()
            .numpy()
        )

        if (
            "patient_ids"
            in batch
        ):

            all_patient_ids.extend(
                [
                    str(x)
                    for x
                    in batch[
                        "patient_ids"
                    ]
                ]
            )

        all_domain_ids.extend(
            batch[
                "domain_ids"
            ]
            .detach()
            .cpu()
            .numpy()
            .astype(int)
            .tolist()
        )

        all_lead_group_ids.extend(
            batch[
                "lead_group_ids"
            ]
            .detach()
            .cpu()
            .numpy()
            .astype(int)
            .tolist()
        )

    if not all_targets:

        raise RuntimeError(
            "DataLoader produced "
            "no batches."
        )

    y_true = np.concatenate(
        all_targets,
        axis=0,
    )

    y_prob = np.concatenate(
        all_probs,
        axis=0,
    )

    r_prob = np.concatenate(
        all_reliability,
        axis=0,
    )

    if not np.isfinite(
        y_prob
    ).all():

        raise RuntimeError(
            "Non-finite probabilities "
            "detected after epoch."
        )

    metrics = (
        multilabel_metrics(
            y_true,
            y_prob,
            threshold=threshold,
        )
    )

    if train_reliability:

        metrics.update(
            selective_metrics(
                y_true,
                y_prob,
                r_prob,
            )
        )

    mean_loss = float(
        np.mean(
            losses
        )
    )

    if not return_outputs:

        return (
            mean_loss,
            metrics,
        )

    outputs = {
        "y_true": (
            y_true
        ),
        "y_prob": (
            y_prob
        ),
        "reliability_prob": (
            r_prob
        ),
        "patient_ids": (
            all_patient_ids
        ),
        "domain_ids": (
            np.asarray(
                all_domain_ids,
                dtype=np.int64,
            )
        ),
        "lead_group_ids": (
            np.asarray(
                all_lead_group_ids,
                dtype=np.int64,
            )
        ),
    }

    return (
        mean_loss,
        metrics,
        outputs,
    )


def save_checkpoint(
    path: Path,
    model,
    optimizer,
    epoch: int,
    best_metric: float,
    config: Dict,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        {
            "model": (
                model.state_dict()
            ),
            "optimizer": (
                optimizer.state_dict()
            ),
            "epoch": (
                int(epoch)
            ),
            "best_metric": (
                float(
                    best_metric
                )
            ),
            "config": (
                config
            ),
        },
        path,
    )


def write_metrics(
    path: Path,
    metrics: Dict,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            metrics,
            f,
            indent=2,
            allow_nan=True,
        )