from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .dataset import ECGItem
from .lead_masks import (
    sample_lead_subset,
)
from .leads import (
    LEAD_TO_ID,
    STANDARD_LEADS,
    lead_count_group,
)


def _encode_labels(
    label_string,
    label_map: Dict[str, int],
) -> np.ndarray:

    y = np.zeros(
        len(label_map),
        dtype=np.float32,
    )

    if pd.isna(
        label_string
    ):
        return y

    raw = str(
        label_string
    ).strip()

    if not raw:
        return y

    for code in raw.split("|"):

        code = code.strip()

        if not code:
            continue

        if code not in label_map:
            raise KeyError(
                f"Unknown label: {code}"
            )

        y[
            label_map[
                code
            ]
        ] = 1.0

    return y


class CachedECGDataset(
    Dataset
):
    """
    Fast ECG dataset backed by a memory-mapped
    preprocessed signal cache.

    Expensive operations such as:
        MAT loading
        WFDB loading
        resampling
        length fixing
        robust normalization

    have already been completed once.

    Random lead masking remains dynamic and therefore
    changes during training exactly as required.
    """

    def __init__(
        self,
        manifest_path: str,
        label_map_path: str,
        cache_dir: str,
        split: str,
        random_leads: bool = True,
        min_leads: int = 1,
        max_leads: int = 12,
        domain_to_id: Optional[
            Dict[str, int]
        ] = None,
        clean_extreme_leads: bool = False,
        clip_value: float = 200.0,
    ):
        # clean_extreme_leads=True applies the corrected preprocessing of the paper
        # (Section 2.6): a lead that is constant, or whose normalized values exceed
        # +/-clip_value anywhere, is treated as missing; remaining values are clipped
        # to +/-clip_value. If every chosen lead is invalid, all are kept (clipped).
        # Default False reproduces the original core72 runs exactly.
        self.clean_extreme_leads = bool(clean_extreme_leads)
        self.clip_value = float(clip_value)

        self.cache_dir = Path(
            cache_dir
        )

        metadata_path = (
            self.cache_dir
            / "metadata.json"
        )

        index_path = (
            self.cache_dir
            / "index.csv"
        )

        if not metadata_path.exists():
            raise FileNotFoundError(
                metadata_path
            )

        if not index_path.exists():
            raise FileNotFoundError(
                index_path
            )

        with open(
            metadata_path,
            "r",
            encoding="utf-8",
        ) as f:
            metadata = json.load(
                f
            )

        self.cache_shape = tuple(
            int(x)
            for x
            in metadata[
                "shape"
            ]
        )

        self.cache_dtype = np.dtype(
            metadata[
                "dtype"
            ]
        )

        self.signals_path = (
            self.cache_dir
            / "signals_float32.dat"
        )

        if not self.signals_path.exists():
            raise FileNotFoundError(
                self.signals_path
            )

        if (
            self.cache_shape[1]
            != 12
        ):
            raise ValueError(
                "Cache must contain "
                "12 canonical leads."
            )

        if list(
            metadata[
                "standard_leads"
            ]
        ) != list(
            STANDARD_LEADS
        ):
            raise ValueError(
                "Cache lead order does "
                "not match STANDARD_LEADS."
            )

        self.manifest = pd.read_csv(
            manifest_path,
            dtype=str,
        )

        required = {
            "record_id",
            "patient_id",
            "domain_id",
            "split",
            "labels",
        }

        missing = (
            required
            - set(
                self.manifest.columns
            )
        )

        if missing:
            raise ValueError(
                "Manifest missing columns: "
                f"{sorted(missing)}"
            )

        self.manifest = (
            self.manifest[
                self.manifest[
                    "split"
                ]
                == split
            ]
            .copy()
            .reset_index(
                drop=True
            )
        )

        if self.manifest.empty:
            raise ValueError(
                f"No records for "
                f"split '{split}'."
            )

        index_df = pd.read_csv(
            index_path,
            dtype={
                "record_id": str,
            },
        )

        cache_row_map = dict(
            zip(
                index_df[
                    "record_id"
                ],
                index_df[
                    "cache_row"
                ].astype(int),
            )
        )

        self.manifest[
            "cache_row"
        ] = (
            self.manifest[
                "record_id"
            ]
            .map(
                cache_row_map
            )
        )

        missing_cache = (
            self.manifest[
                "cache_row"
            ]
            .isna()
        )

        if missing_cache.any():

            examples = (
                self.manifest.loc[
                    missing_cache,
                    "record_id",
                ]
                .head(10)
                .tolist()
            )

            raise ValueError(
                "Records missing from "
                "ECG cache. Examples: "
                f"{examples}"
            )

        self.manifest[
            "cache_row"
        ] = (
            self.manifest[
                "cache_row"
            ]
            .astype(int)
        )

        with open(
            label_map_path,
            "r",
            encoding="utf-8",
        ) as f:
            self.label_map = json.load(
                f
            )

        self.label_map = {
            str(k): int(v)
            for k, v
            in self.label_map.items()
        }

        self.random_leads = bool(
            random_leads
        )

        self.min_leads = int(
            min_leads
        )

        self.max_leads = int(
            max_leads
        )

        if not (
            1
            <= self.min_leads
            <= self.max_leads
            <= 12
        ):
            raise ValueError(
                "Require "
                "1 <= min_leads "
                "<= max_leads <= 12."
            )

        domain_names = sorted(
            self.manifest[
                "domain_id"
            ]
            .astype(str)
            .unique()
            .tolist()
        )

        if domain_to_id is None:

            self.domain_to_id = {
                domain: i
                for i, domain
                in enumerate(
                    domain_names
                )
            }

        else:

            self.domain_to_id = dict(
                domain_to_id
            )

            unknown = (
                set(
                    domain_names
                )
                - set(
                    self.domain_to_id
                )
            )

            if unknown:
                raise ValueError(
                    "Domains missing "
                    "from global map: "
                    f"{sorted(unknown)}"
                )

        # Memmap is opened lazily inside each
        # DataLoader worker.
        self._signals = None

    def __len__(
        self,
    ) -> int:

        return len(
            self.manifest
        )

    def __getstate__(
        self,
    ):
        """
        Avoid pickling an open memmap when Windows
        DataLoader workers are spawned.
        """

        state = self.__dict__.copy()

        state[
            "_signals"
        ] = None

        return state

    def _get_signals(
        self,
    ):

        if self._signals is None:

            self._signals = np.memmap(
                self.signals_path,
                dtype=self.cache_dtype,
                mode="r",
                shape=self.cache_shape,
            )

        return self._signals

    def __getitem__(
        self,
        idx: int,
    ) -> ECGItem:

        row = self.manifest.iloc[
            idx
        ]

        if self.random_leads:

            chosen = (
                sample_lead_subset(
                    self.min_leads,
                    self.max_leads,
                )
            )

        else:

            chosen = list(
                STANDARD_LEADS
            )

        lead_indices = [
            LEAD_TO_ID[
                lead
            ]
            for lead in chosen
        ]

        signals = (
            self._get_signals()
        )

        cache_row = int(
            row[
                "cache_row"
            ]
        )

        # Advanced indexing returns a copy.
        # Convert explicitly to float32 Tensor input.
        x = np.array(
            signals[
                cache_row,
                lead_indices,
                :,
            ],
            dtype=np.float32,
            copy=True,
        )

        y = _encode_labels(
            row[
                "labels"
            ],
            self.label_map,
        )

        lead_ids = np.asarray(
            lead_indices,
            dtype=np.int64,
        )

        if self.clean_extreme_leads:
            valid = (
                (np.abs(x).max(axis=1) <= self.clip_value)
                & (x.std(axis=1) > 0)
            )
            if valid.any() and not valid.all():
                x = x[valid]
                lead_ids = lead_ids[valid]
            x = np.clip(x, -self.clip_value, self.clip_value).astype(np.float32)

        domain_name = str(
            row[
                "domain_id"
            ]
        )

        domain_id = (
            self.domain_to_id[
                domain_name
            ]
        )

        return ECGItem(
            signals=torch.from_numpy(
                x
            ),
            lead_ids=torch.from_numpy(
                lead_ids
            ),
            targets=torch.from_numpy(
                y
            ),
            domain_id=domain_id,
            lead_group_id=(
                lead_count_group(
                    len(
                        lead_ids
                    )
                )
            ),
            patient_id=str(
                row[
                    "patient_id"
                ]
            ),
        )