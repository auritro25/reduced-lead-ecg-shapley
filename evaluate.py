from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.evaluation.metrics import (
    multilabel_metrics,
    per_class_metrics,
)
from src.losses.objective import (
    TrainingObjective,
)
from src.training.trainer import (
    run_epoch,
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


def load_json(
    path: Path,
):
    with open(
        path,
        "r",
        encoding="utf-8",
    ) as f:
        return json.load(
            f
        )


def infer_heldout_domain(
    cfg,
):
    """
    Infer held-out domain from a manifest such as:

        data/lodo/holdout_cpsc_extra.csv
    """

    evaluation_cfg = cfg.get(
        "evaluation",
        {},
    )

    explicit = evaluation_cfg.get(
        "heldout_domain"
    )

    if explicit:
        return str(
            explicit
        )

    manifest = Path(
        cfg["data"]["manifest"]
    )

    stem = manifest.stem

    prefix = "holdout_"

    if stem.startswith(
        prefix
    ):
        return stem[
            len(prefix):
        ]

    return None


def codes_to_indices(
    codes,
    label_map,
):
    indices = []

    for code in codes:
        code = str(
            code
        )

        if code not in label_map:
            raise KeyError(
                "Evaluation-policy code "
                f"{code} is not present "
                "in the model label map."
            )

        indices.append(
            int(
                label_map[
                    code
                ]
            )
        )

    return indices


def save_per_class_metrics(
    path: Path,
    rows,
):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    pd.DataFrame(
        rows
    ).to_csv(
        path,
        index=False,
    )


def save_predictions(
    path: Path,
    outputs,
    class_codes,
    record_ids=None,
    reliability_enabled=False,
):
    y_true = outputs[
        "y_true"
    ]

    y_prob = outputs[
        "y_prob"
    ]

    r_prob = outputs[
        "reliability_prob"
    ]

    n = y_true.shape[0]

    result = {
        "sample_index": np.arange(
            n
        ),
    }

    if record_ids is not None:
        if len(
            record_ids
        ) == n:
            result[
                "record_id"
            ] = record_ids

    patient_ids = outputs.get(
        "patient_ids",
        [],
    )

    if len(
        patient_ids
    ) == n:
        result[
            "patient_id"
        ] = patient_ids

    result[
        "domain_id"
    ] = outputs[
        "domain_ids"
    ]

    result[
        "lead_group_id"
    ] = outputs[
        "lead_group_ids"
    ]

    for class_index, code in enumerate(
        class_codes
    ):
        result[
            f"true_{code}"
        ] = y_true[
            :,
            class_index
        ]

        result[
            f"prob_{code}"
        ] = y_prob[
            :,
            class_index
        ]

        if reliability_enabled:
            result[
                f"reliability_{code}"
            ] = r_prob[
                :,
                class_index
            ]

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    pd.DataFrame(
        result
    ).to_csv(
        path,
        index=False,
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        required=True,
    )

    parser.add_argument(
        "--checkpoint",
        required=True,
    )

    args = parser.parse_args()

    cfg = load_config(
        args.config
    )

    device = resolve_device(
        cfg.get(
            "device",
            "auto",
        )
    )

    _, _, test_loader, num_classes, num_domains = (
        build_loaders(
            cfg
        )
    )

    model = build_model(
        cfg,
        num_classes,
    ).to(
        device
    )

    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
    )

    model.load_state_dict(
        checkpoint[
            "model"
        ]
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
        reliability_weight > 0.0
    )

    objective = TrainingObjective(
        num_domains=num_domains,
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

    # Optimizer is required by run_epoch's interface,
    # but is not used because training=False.
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
    )

    with torch.no_grad():
        loss, base_metrics, outputs = run_epoch(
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
            return_outputs=True,
        )

    # =====================================================
    # LABEL MAP
    # =====================================================

    label_map_path = Path(
        cfg[
            "data"
        ][
            "label_map"
        ]
    )

    label_map = load_json(
        label_map_path
    )

    label_map = {
        str(code): int(index)
        for code, index
        in label_map.items()
    }

    class_codes = [
        code
        for code, index
        in sorted(
            label_map.items(),
            key=lambda x: x[1],
        )
    ]

    if len(
        class_codes
    ) != num_classes:
        raise ValueError(
            "Label-map size does not "
            "match model outputs."
        )

    y_true = outputs[
        "y_true"
    ]

    y_prob = outputs[
        "y_prob"
    ]

    # =====================================================
    # EVALUATION POLICY
    # =====================================================

    heldout_domain = (
        infer_heldout_domain(
            cfg
        )
    )

    evaluation_cfg = cfg.get(
        "evaluation",
        {},
    )

    policy_path = Path(
        evaluation_cfg.get(
            "policy",
            "data/lodo/evaluation_policy.json",
        )
    )

    policy_metrics = {}

    policy_used = False

    if (
        heldout_domain is not None
        and policy_path.exists()
    ):
        policy = load_json(
            policy_path
        )

        if (
            heldout_domain
            not in policy[
                "folds"
            ]
        ):
            raise KeyError(
                "Held-out domain "
                f"'{heldout_domain}' "
                "is not present in "
                "evaluation policy."
            )

        fold_policy = (
            policy[
                "folds"
            ][
                heldout_domain
            ]
        )

        # ---------------------------------------------
        # Fold-specific evaluable classes.
        # ---------------------------------------------

        fold_codes = (
            fold_policy[
                "evaluable_ge1"
            ]
        )

        fold_indices = (
            codes_to_indices(
                fold_codes,
                label_map,
            )
        )

        policy_metrics[
            "fold_evaluable_ge1"
        ] = multilabel_metrics(
            y_true,
            y_prob,
            threshold=float(
                tcfg[
                    "threshold"
                ]
            ),
            class_indices=(
                fold_indices
            ),
        )

        # ---------------------------------------------
        # Common classes shared across every LODO test.
        # ---------------------------------------------

        common_ge1_codes = (
            policy[
                "common_all_folds_ge1"
            ]
        )

        common_ge1_indices = (
            codes_to_indices(
                common_ge1_codes,
                label_map,
            )
        )

        policy_metrics[
            "common_all_folds_ge1"
        ] = multilabel_metrics(
            y_true,
            y_prob,
            threshold=float(
                tcfg[
                    "threshold"
                ]
            ),
            class_indices=(
                common_ge1_indices
            ),
        )

        common_ge5_codes = (
            policy[
                "common_all_folds_ge5"
            ]
        )

        if common_ge5_codes:
            common_ge5_indices = (
                codes_to_indices(
                    common_ge5_codes,
                    label_map,
                )
            )

            policy_metrics[
                "common_all_folds_ge5"
            ] = multilabel_metrics(
                y_true,
                y_prob,
                threshold=float(
                    tcfg[
                        "threshold"
                    ]
                ),
                class_indices=(
                    common_ge5_indices
                ),
            )

        policy_metrics[
            "heldout_domain"
        ] = heldout_domain

        policy_metrics[
            "fold_evaluable_codes"
        ] = fold_codes

        policy_metrics[
            "common_ge1_codes"
        ] = common_ge1_codes

        policy_metrics[
            "common_ge5_codes"
        ] = common_ge5_codes

        policy_used = True

    # =====================================================
    # PER-CLASS METRICS
    # =====================================================

    class_rows = per_class_metrics(
        y_true,
        y_prob,
        threshold=float(
            tcfg[
                "threshold"
            ]
        ),
        class_codes=class_codes,
    )

    output_dir = Path(
        cfg[
            "output_dir"
        ]
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_per_class_metrics(
        output_dir
        / "test_per_class_metrics.csv",
        class_rows,
    )

    # =====================================================
    # RECORD IDS
    # =====================================================

    record_ids = None

    dataset = test_loader.dataset

    sampler_name = type(
        test_loader.sampler
    ).__name__

    if (
        sampler_name
        == "SequentialSampler"
        and hasattr(
            dataset,
            "manifest",
        )
        and "record_id"
        in dataset.manifest.columns
        and len(
            dataset.manifest
        )
        == len(
            y_true
        )
    ):
        record_ids = (
            dataset.manifest[
                "record_id"
            ]
            .astype(str)
            .tolist()
        )

    # =====================================================
    # PREDICTION EXPORT
    # =====================================================

    save_predictions(
        output_dir
        / "test_predictions.csv",
        outputs=outputs,
        class_codes=class_codes,
        record_ids=record_ids,
        reliability_enabled=(
            reliability_enabled
        ),
    )

    # Also save compact NumPy arrays.
    np.savez_compressed(
        output_dir
        / "test_predictions.npz",
        y_true=y_true,
        y_prob=y_prob,
        reliability_prob=(
            outputs[
                "reliability_prob"
            ]
        ),
        domain_ids=(
            outputs[
                "domain_ids"
            ]
        ),
        lead_group_ids=(
            outputs[
                "lead_group_ids"
            ]
        ),
    )

    # =====================================================
    # FINAL JSON
    # =====================================================

    output = {
        "loss": loss,
        "base_metrics": base_metrics,
        "policy_metrics": policy_metrics,
        "evaluation_policy_used": (
            policy_used
        ),
        "heldout_domain": (
            heldout_domain
        ),
        "reliability_enabled": (
            reliability_enabled
        ),
        "checkpoint_epoch": (
            checkpoint.get(
                "epoch"
            )
        ),
        "checkpoint_best_metric": (
            checkpoint.get(
                "best_metric"
            )
        ),
    }

    out_path = (
        output_dir
        / "evaluation.json"
    )

    write_metrics(
        out_path,
        output,
    )

    print()
    print(
        "=" * 72
    )
    print(
        "EVALUATION COMPLETE"
    )
    print(
        "=" * 72
    )

    print(
        "Held-out domain:",
        heldout_domain,
    )

    print(
        "Evaluation policy used:",
        policy_used,
    )

    print(
        "Reliability enabled:",
        reliability_enabled,
    )

    print()

    print(
        "Base metrics:"
    )
    print(
        base_metrics
    )

    if policy_metrics:
        print()
        print(
            "Policy metrics:"
        )

        for key, value in (
            policy_metrics.items()
        ):
            if isinstance(
                value,
                dict,
            ):
                print(
                    key,
                    "=",
                    value,
                )

    print()
    print(
        "Saved:"
    )

    print(
        out_path
    )

    print(
        output_dir
        / "test_per_class_metrics.csv"
    )

    print(
        output_dir
        / "test_predictions.csv"
    )

    print(
        output_dir
        / "test_predictions.npz"
    )


if __name__ == "__main__":
    main()