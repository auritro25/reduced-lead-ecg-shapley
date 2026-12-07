from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .leads import (
    STANDARD_LEADS,
    LEAD_TO_ID,
    lead_count_group,
    canonicalize_lead_name,
)
from .lead_masks import sample_lead_subset
from .preprocessing import (
    fix_length,
    resample_signal,
    robust_normalize,
)


@dataclass
class ECGItem:
    signals: torch.Tensor
    lead_ids: torch.Tensor
    targets: torch.Tensor
    domain_id: int
    lead_group_id: int
    patient_id: str


def _encode_labels(
    label_string: str,
    label_map: Dict[str, int],
) -> np.ndarray:
    """
    Convert pipe-separated SNOMED labels into a multi-hot vector.
    """

    y = np.zeros(
        len(label_map),
        dtype=np.float32,
    )

    raw = (
        ""
        if pd.isna(label_string)
        else str(label_string).strip()
    )

    if not raw:
        return y

    for label in raw.split("|"):
        label = label.strip()

        if not label:
            continue

        if label not in label_map:
            raise KeyError(
                f"Unknown label '{label}'. "
                "Add it to the label map explicitly."
            )

        y[label_map[label]] = 1.0

    return y


class SyntheticECGDataset(Dataset):
    """
    Synthetic ECG dataset used for pipeline smoke testing.
    """

    def __init__(
        self,
        size: int,
        num_classes: int,
        num_domains: int,
        sampling_rate: int,
        duration_seconds: int,
        min_leads: int = 1,
        max_leads: int = 12,
        seed: int = 42,
    ):
        self.size = size
        self.num_classes = num_classes
        self.num_domains = num_domains

        self.length = (
            sampling_rate
            * duration_seconds
        )

        self.min_leads = min_leads
        self.max_leads = max_leads

        self.rng = np.random.default_rng(
            seed
        )

    def __len__(self) -> int:
        return self.size

    def __getitem__(
        self,
        idx: int,
    ) -> ECGItem:

        k = int(
            self.rng.integers(
                self.min_leads,
                self.max_leads + 1,
            )
        )

        lead_ids = np.sort(
            self.rng.choice(
                12,
                size=k,
                replace=False,
            )
        )

        signals = self.rng.normal(
            0,
            1,
            size=(k, self.length),
        ).astype(np.float32)

        targets = (
            self.rng.random(
                self.num_classes
            )
            > 0.75
        ).astype(np.float32)

        if targets.sum() == 0:
            targets[
                int(
                    self.rng.integers(
                        0,
                        self.num_classes,
                    )
                )
            ] = 1.0

        for c in np.flatnonzero(
            targets
        ):
            signals[
                :,
                (c * 17) % self.length,
            ] += 2.0

        domain_id = int(
            self.rng.integers(
                0,
                self.num_domains,
            )
        )

        return ECGItem(
            signals=torch.from_numpy(
                signals
            ),
            lead_ids=torch.from_numpy(
                lead_ids.astype(
                    np.int64
                )
            ),
            targets=torch.from_numpy(
                targets
            ),
            domain_id=domain_id,
            lead_group_id=lead_count_group(
                k
            ),
            patient_id=f"synthetic_{idx}",
        )


class WFDBECGDataset(Dataset):
    """
    Real ECG dataset loader.

    Supports:
    - Challenge MAT + HEA records
    - PTB-XL WFDB DAT + HEA records
    - canonical 12-lead naming
    - arbitrary missing-lead subsets
    - multi-label diagnosis
    - domain identifiers
    - resampling
    - fixed-duration windows
    """

    def __init__(
        self,
        manifest_path: str,
        label_map_path: str,
        split: str,
        target_fs: int,
        duration_seconds: int,
        random_leads: bool = True,
        min_leads: int = 1,
        max_leads: int = 12,
        domain_to_id: Optional[
            Dict[str, int]
        ] = None,
    ):

        self.manifest = pd.read_csv(
            manifest_path
        )

        required = {
            "record_path",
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
            .reset_index(
                drop=True
            )
        )

        if self.manifest.empty:
            raise ValueError(
                f"No rows found for "
                f"split '{split}'."
            )

        with open(
            label_map_path,
            "r",
            encoding="utf-8",
        ) as f:
            self.label_map: Dict[
                str,
                int,
            ] = json.load(f)

        if (
            sorted(
                self.label_map.values()
            )
            != list(
                range(
                    len(
                        self.label_map
                    )
                )
            )
        ):
            raise ValueError(
                "label_map indices must "
                "be contiguous starting "
                "at 0."
            )

        self.domain_names = sorted(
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
                    self.domain_names
                )
            }

        else:
            self.domain_to_id = dict(
                domain_to_id
            )

            unknown_domains = (
                set(
                    self.domain_names
                )
                - set(
                    self.domain_to_id
                )
            )

            if unknown_domains:
                raise ValueError(
                    "Unknown domains "
                    "not present in global "
                    "domain map: "
                    f"{sorted(unknown_domains)}"
                )

        self.target_fs = int(
            target_fs
        )

        self.duration_seconds = int(
            duration_seconds
        )

        self.target_length = (
            self.target_fs
            * self.duration_seconds
        )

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
            <= 12
        ):
            raise ValueError(
                "min_leads must be "
                "between 1 and 12."
            )

        if not (
            1
            <= self.max_leads
            <= 12
        ):
            raise ValueError(
                "max_leads must be "
                "between 1 and 12."
            )

        if (
            self.min_leads
            > self.max_leads
        ):
            raise ValueError(
                "min_leads cannot be "
                "greater than max_leads."
            )

    def __len__(self) -> int:
        return len(
            self.manifest
        )

    def _read_record(
        self,
        path: str,
    ):
        """
        Read an ECG record.

        Challenge datasets use:
            .mat + .hea

        PTB-XL uses:
            .dat + .hea

        MAT files are loaded directly
        because some Challenge headers
        are not fully compatible with
        Python WFDB parsing.
        """

        record_path = Path(
            path
        )

        hea_path = (
            record_path.with_suffix(
                ".hea"
            )
        )

        mat_path = (
            record_path.with_suffix(
                ".mat"
            )
        )

        dat_path = (
            record_path.with_suffix(
                ".dat"
            )
        )

        if not hea_path.exists():
            raise FileNotFoundError(
                "Header file not found: "
                f"{hea_path}"
            )

        # =================================================
        # CASE 1
        # Challenge MAT + HEA
        # =================================================
        if mat_path.exists():

            try:
                from scipy.io import (
                    loadmat,
                )

            except ImportError as exc:
                raise ImportError(
                    "SciPy is required "
                    "to read Challenge "
                    "MAT ECG files."
                ) from exc

            header_lines = (
                hea_path.read_text(
                    encoding="utf-8",
                    errors="ignore",
                )
                .splitlines()
            )

            if not header_lines:
                raise ValueError(
                    "Empty header file: "
                    f"{hea_path}"
                )

            first_line = (
                header_lines[0]
                .split()
            )

            if len(
                first_line
            ) < 4:
                raise ValueError(
                    "Invalid first "
                    "header line in "
                    f"{hea_path}: "
                    f"{header_lines[0]}"
                )

            try:
                n_leads = int(
                    first_line[1]
                )

                fs = int(
                    round(
                        float(
                            first_line[2]
                        )
                    )
                )

            except ValueError as exc:
                raise ValueError(
                    "Could not parse "
                    "lead count or "
                    "sampling rate from "
                    f"{hea_path}"
                ) from exc

            if (
                len(
                    header_lines
                )
                < 1 + n_leads
            ):
                raise ValueError(
                    "Header contains "
                    "fewer signal lines "
                    "than expected: "
                    f"{hea_path}"
                )

            names = []

            for line in (
                header_lines[
                    1:
                    1 + n_leads
                ]
            ):

                parts = (
                    line.split()
                )

                if not parts:
                    raise ValueError(
                        "Empty signal "
                        "line in header: "
                        f"{hea_path}"
                    )

                lead_name = (
                    parts[-1]
                )

                lead_name = (
                    canonicalize_lead_name(
                        lead_name
                    )
                )

                names.append(
                    lead_name
                )

            mat_data = loadmat(
                mat_path
            )

            if (
                "val"
                not in mat_data
            ):
                raise ValueError(
                    "MAT file does not "
                    "contain variable "
                    f"'val': {mat_path}"
                )

            signal = np.asarray(
                mat_data["val"],
                dtype=np.float32,
            )

            if signal.ndim != 2:
                raise ValueError(
                    "Expected 2-D ECG "
                    "signal, got shape "
                    f"{signal.shape} "
                    f"for {mat_path}"
                )

            if (
                signal.shape[0]
                != n_leads
            ):

                if (
                    signal.shape[1]
                    == n_leads
                ):
                    signal = (
                        signal.T
                    )

                else:
                    raise ValueError(
                        "Signal/header "
                        "lead mismatch for "
                        f"{record_path}. "
                        "Header says "
                        f"{n_leads} leads, "
                        "signal shape is "
                        f"{signal.shape}."
                    )

            if (
                len(names)
                != signal.shape[0]
            ):
                raise ValueError(
                    "Lead-name count "
                    "mismatch for "
                    f"{record_path}: "
                    f"{len(names)} names "
                    "vs "
                    f"{signal.shape[0]} "
                    "channels."
                )

            return (
                signal,
                names,
                fs,
            )

        # =================================================
        # CASE 2
        # Standard WFDB DAT + HEA
        # Mainly PTB-XL
        # =================================================
        elif dat_path.exists():

            try:
                import wfdb

            except ImportError as exc:
                raise ImportError(
                    "WFDB is required "
                    "for DAT ECG files."
                ) from exc

            rec = wfdb.rdrecord(
                str(
                    record_path
                )
            )

            if (
                rec.p_signal
                is None
            ):
                raise ValueError(
                    "No physical signal "
                    "found for "
                    f"{record_path}"
                )

            signal = (
                rec.p_signal.T
                .astype(
                    np.float32,
                    copy=False,
                )
            )

            names = [
                canonicalize_lead_name(
                    name
                )
                for name
                in rec.sig_name
            ]

            fs = int(
                round(
                    float(
                        rec.fs
                    )
                )
            )

            if signal.ndim != 2:
                raise ValueError(
                    "Expected 2-D ECG "
                    "signal, got shape "
                    f"{signal.shape} "
                    f"for {record_path}"
                )

            if (
                signal.shape[0]
                != len(names)
            ):
                raise ValueError(
                    "Signal/header lead "
                    "mismatch for "
                    f"{record_path}: "
                    f"{signal.shape[0]} "
                    "channels vs "
                    f"{len(names)} "
                    "lead names."
                )

            return (
                signal,
                names,
                fs,
            )

        # =================================================
        # CASE 3
        # Unsupported/missing waveform
        # =================================================
        else:

            raise FileNotFoundError(
                "No supported waveform "
                "file found for:\n"
                f"{record_path}\n\n"
                "Expected either:\n"
                f"{mat_path}\n"
                "or\n"
                f"{dat_path}"
            )

    def __getitem__(
        self,
        idx: int,
    ) -> ECGItem:

        row = self.manifest.iloc[
            idx
        ]

        signal, names, fs = (
            self._read_record(
                row[
                    "record_path"
                ]
            )
        )

        name_to_idx = {
            name: i
            for i, name
            in enumerate(
                names
            )
        }

        available = [
            lead
            for lead
            in STANDARD_LEADS
            if lead
            in name_to_idx
        ]

        if not available:
            raise ValueError(
                "Record has none "
                "of the standard "
                "12 leads: "
                f"{row['record_path']}"
            )

        # =================================================
        # Arbitrary lead subset
        # =================================================
        if self.random_leads:

            max_available = min(
                self.max_leads,
                len(
                    available
                ),
            )

            min_available = min(
                self.min_leads,
                max_available,
            )

            desired = (
                sample_lead_subset(
                    min_available,
                    max_available,
                )
            )

            chosen = [
                lead
                for lead
                in desired
                if lead
                in name_to_idx
            ]

            if not chosen:
                chosen = [
                    available[0]
                ]

        else:
            chosen = available

        # =================================================
        # Select channels
        # =================================================
        x = np.stack(
            [
                signal[
                    name_to_idx[
                        lead
                    ]
                ]
                for lead
                in chosen
            ],
            axis=0,
        )

        # =================================================
        # Resampling
        # =================================================
        x = resample_signal(
            x,
            fs,
            self.target_fs,
        )

        # =================================================
        # Fixed duration
        # =================================================
        x = fix_length(
            x,
            self.target_length,
        )

        # =================================================
        # Normalization
        # =================================================
        x = robust_normalize(
            x
        )

        # =================================================
        # Multi-label targets
        # =================================================
        y = _encode_labels(
            row["labels"],
            self.label_map,
        )

        # =================================================
        # Lead IDs
        # =================================================
        lead_ids = np.array(
            [
                LEAD_TO_ID[
                    lead
                ]
                for lead
                in chosen
            ],
            dtype=np.int64,
        )

        # =================================================
        # Domain ID
        # =================================================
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
                x.astype(
                    np.float32,
                    copy=False,
                )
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
                        chosen
                    )
                )
            ),
            patient_id=str(
                row[
                    "patient_id"
                ]
            ),
        )


def collate_variable_leads(
    batch: List[
        ECGItem
    ],
) -> Dict[
    str,
    torch.Tensor
    | List[str],
]:

    if not batch:
        raise ValueError(
            "Cannot collate "
            "an empty batch."
        )

    max_k = max(
        item.signals.shape[0]
        for item
        in batch
    )

    length = (
        batch[0]
        .signals
        .shape[-1]
    )

    num_classes = (
        batch[0]
        .targets
        .shape[-1]
    )

    bsz = len(
        batch
    )

    signals = torch.zeros(
        bsz,
        max_k,
        length,
        dtype=torch.float32,
    )

    lead_ids = torch.zeros(
        bsz,
        max_k,
        dtype=torch.long,
    )

    lead_mask = torch.zeros(
        bsz,
        max_k,
        dtype=torch.bool,
    )

    targets = torch.zeros(
        bsz,
        num_classes,
        dtype=torch.float32,
    )

    domain_ids = torch.zeros(
        bsz,
        dtype=torch.long,
    )

    lead_group_ids = (
        torch.zeros(
            bsz,
            dtype=torch.long,
        )
    )

    patient_ids: List[str] = []

    for i, item in enumerate(
        batch
    ):

        k = (
            item.signals
            .shape[0]
        )

        signals[
            i,
            :k,
        ] = item.signals

        lead_ids[
            i,
            :k,
        ] = item.lead_ids

        lead_mask[
            i,
            :k,
        ] = True

        targets[i] = (
            item.targets
        )

        domain_ids[i] = (
            item.domain_id
        )

        lead_group_ids[i] = (
            item.lead_group_id
        )

        patient_ids.append(
            item.patient_id
        )

    return {
        "signals": signals,
        "lead_ids": lead_ids,
        "lead_mask": lead_mask,
        "targets": targets,
        "domain_ids": domain_ids,
        "lead_group_ids": (
            lead_group_ids
        ),
        "patient_ids": (
            patient_ids
        ),
    }


def assert_no_patient_leakage(
    manifest_path: str,
) -> None:
    """
    Verify that no patient appears
    in more than one split.
    """

    df = pd.read_csv(
        manifest_path
    )

    required = {
        "patient_id",
        "split",
    }

    if not required.issubset(
        df.columns
    ):
        raise ValueError(
            "Manifest must include "
            "patient_id and split."
        )

    counts = (
        df.groupby(
            "patient_id"
        )["split"]
        .nunique()
    )

    leaking = counts[
        counts > 1
    ]

    if len(
        leaking
    ):
        examples = (
            leaking.index[
                :10
            ]
            .tolist()
        )

        raise ValueError(
            "Patient leakage "
            "detected. Example "
            "patient IDs: "
            f"{examples}"
        )