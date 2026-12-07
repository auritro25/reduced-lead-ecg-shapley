from __future__ import annotations

from typing import Dict

import json
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.cached_dataset import (
    CachedECGDataset,
)
from src.data.dataset import (
    SyntheticECGDataset,
    WFDBECGDataset,
    assert_no_patient_leakage,
    collate_variable_leads,
)
from src.models.anylead import (
    AnyLeadECGModel,
)


def resolve_device(
    name: str,
) -> torch.device:

    if name == "auto":
        return torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    return torch.device(
        name
    )


def build_datasets(
    cfg: Dict,
):

    dcfg = cfg[
        "data"
    ]

    mcfg = cfg[
        "lead_masking"
    ]

    mode = str(
        dcfg[
            "mode"
        ]
    ).lower()

    # ========================================================
    # SYNTHETIC
    # ========================================================

    if mode == "synthetic":

        common = dict(
            num_classes=int(
                dcfg[
                    "num_classes"
                ]
            ),
            num_domains=int(
                dcfg[
                    "num_domains"
                ]
            ),
            sampling_rate=int(
                dcfg[
                    "sampling_rate"
                ]
            ),
            duration_seconds=int(
                dcfg[
                    "duration_seconds"
                ]
            ),
            min_leads=int(
                mcfg[
                    "min_leads"
                ]
            ),
            max_leads=int(
                mcfg[
                    "max_leads"
                ]
            ),
        )

        train = SyntheticECGDataset(
            size=int(
                dcfg[
                    "synthetic_train_size"
                ]
            ),
            seed=int(
                cfg[
                    "seed"
                ]
            ),
            **common,
        )

        val = SyntheticECGDataset(
            size=int(
                dcfg[
                    "synthetic_val_size"
                ]
            ),
            seed=int(
                cfg[
                    "seed"
                ]
            ) + 1,
            **common,
        )

        test = SyntheticECGDataset(
            size=int(
                dcfg[
                    "synthetic_test_size"
                ]
            ),
            seed=int(
                cfg[
                    "seed"
                ]
            ) + 2,
            **common,
        )

        return (
            train,
            val,
            test,
            int(
                dcfg[
                    "num_classes"
                ]
            ),
            int(
                dcfg[
                    "num_domains"
                ]
            ),
        )

    # ========================================================
    # REAL ECG DATA
    # ========================================================

    if mode not in {
        "wfdb",
        "cached",
    }:
        raise ValueError(
            "data.mode must be "
            "'synthetic', 'wfdb', "
            "or 'cached'."
        )

    assert_no_patient_leakage(
        dcfg[
            "manifest"
        ]
    )

    with open(
        dcfg[
            "label_map"
        ],
        "r",
        encoding="utf-8",
    ) as f:
        label_map = json.load(
            f
        )

    manifest_df = pd.read_csv(
        dcfg[
            "manifest"
        ],
        dtype=str,
    )

    global_domains = sorted(
        manifest_df[
            "domain_id"
        ]
        .astype(str)
        .unique()
        .tolist()
    )

    global_domain_to_id = {
        domain: i
        for i, domain
        in enumerate(
            global_domains
        )
    }

    # ========================================================
    # ORIGINAL ON-THE-FLY LOADER
    # ========================================================

    if mode == "wfdb":

        common = dict(
            manifest_path=(
                dcfg[
                    "manifest"
                ]
            ),
            label_map_path=(
                dcfg[
                    "label_map"
                ]
            ),
            target_fs=int(
                dcfg[
                    "sampling_rate"
                ]
            ),
            duration_seconds=int(
                dcfg[
                    "duration_seconds"
                ]
            ),
            min_leads=int(
                mcfg[
                    "min_leads"
                ]
            ),
            max_leads=int(
                mcfg[
                    "max_leads"
                ]
            ),
            domain_to_id=(
                global_domain_to_id
            ),
        )

        train = WFDBECGDataset(
            split="train",
            random_leads=True,
            **common,
        )

        val = WFDBECGDataset(
            split="val",
            random_leads=False,
            **common,
        )

        test = WFDBECGDataset(
            split="test",
            random_leads=False,
            **common,
        )

    # ========================================================
    # FAST PREPROCESSED MEMMAP LOADER
    # ========================================================

    else:

        if "cache_dir" not in dcfg:
            raise ValueError(
                "data.cache_dir is required "
                "when data.mode='cached'."
            )

        common = dict(
            manifest_path=(
                dcfg[
                    "manifest"
                ]
            ),
            label_map_path=(
                dcfg[
                    "label_map"
                ]
            ),
            cache_dir=(
                dcfg[
                    "cache_dir"
                ]
            ),
            min_leads=int(
                mcfg[
                    "min_leads"
                ]
            ),
            max_leads=int(
                mcfg[
                    "max_leads"
                ]
            ),
            domain_to_id=(
                global_domain_to_id
            ),
            clean_extreme_leads=bool(
                dcfg.get("clean_extreme_leads", False)
            ),
            clip_value=float(
                dcfg.get("clip_value", 200.0)
            ),
        )

        train = CachedECGDataset(
            split="train",
            random_leads=True,
            **common,
        )

        val = CachedECGDataset(
            split="val",
            random_leads=False,
            **common,
        )

        test = CachedECGDataset(
            split="test",
            random_leads=False,
            **common,
        )

    return (
        train,
        val,
        test,
        len(
            label_map
        ),
        len(
            global_domains
        ),
    )


def build_loaders(
    cfg: Dict,
):

    (
        train,
        val,
        test,
        num_classes,
        num_domains,
    ) = build_datasets(
        cfg
    )

    tcfg = cfg[
        "training"
    ]

    num_workers = int(
        tcfg.get(
            "num_workers",
            0,
        )
    )

    kwargs = {
        "batch_size": int(
            tcfg[
                "batch_size"
            ]
        ),
        "num_workers": (
            num_workers
        ),
        "collate_fn": (
            collate_variable_leads
        ),
        "pin_memory": (
            torch.cuda.is_available()
        ),
    }

    if num_workers > 0:

        kwargs[
            "persistent_workers"
        ] = bool(
            tcfg.get(
                "persistent_workers",
                True,
            )
        )

        kwargs[
            "prefetch_factor"
        ] = int(
            tcfg.get(
                "prefetch_factor",
                2,
            )
        )

    train_loader = DataLoader(
        train,
        shuffle=True,
        **kwargs,
    )

    val_loader = DataLoader(
        val,
        shuffle=False,
        **kwargs,
    )

    test_loader = DataLoader(
        test,
        shuffle=False,
        **kwargs,
    )

    return (
        train_loader,
        val_loader,
        test_loader,
        num_classes,
        num_domains,
    )


def build_model(
    cfg: Dict,
    num_classes: int,
) -> AnyLeadECGModel:

    mcfg = cfg[
        "model"
    ]

    return AnyLeadECGModel(
        num_classes=(
            num_classes
        ),
        embedding_dim=int(
            mcfg[
                "embedding_dim"
            ]
        ),
        encoder_channels=tuple(
            mcfg[
                "encoder_channels"
            ]
        ),
        transformer_layers=int(
            mcfg[
                "transformer_layers"
            ]
        ),
        attention_heads=int(
            mcfg[
                "attention_heads"
            ]
        ),
        dropout=float(
            mcfg[
                "dropout"
            ]
        ),
    )