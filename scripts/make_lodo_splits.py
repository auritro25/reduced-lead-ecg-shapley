from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(r"E:\reliable_anylead_ecg")

DATA_DIR = PROJECT_ROOT / "data"

MASTER_MANIFEST = (
    DATA_DIR
    / "master_manifest_26.csv"
)

LABEL_MAP_PATH = (
    DATA_DIR
    / "label_map_scored26.json"
)

OUT_DIR = (
    DATA_DIR
    / "lodo"
)


# ============================================================
# EXPERIMENT SETTINGS
# ============================================================

PRIMARY_DOMAINS = [
    "chapman_shaoxing",
    "cpsc2018",
    "cpsc_extra",
    "georgia",
    "ningbo",
    "ptbxl",
]

SUPPLEMENTARY_DOMAINS = [
    "ptb",
    "incart",
]

VAL_FRACTION = 0.10

RANDOM_SEED = 42


# ============================================================
# UTILITIES
# ============================================================

def load_label_map():
    with open(
        LABEL_MAP_PATH,
        "r",
        encoding="utf-8",
    ) as f:
        label_map = json.load(f)

    label_map = {
        str(k): int(v)
        for k, v
        in label_map.items()
    }

    return label_map


def encode_label_string(
    label_string,
    label_map,
):
    """
    Convert pipe-separated labels into
    a 26-dimensional multi-hot vector.
    """

    y = np.zeros(
        len(label_map),
        dtype=np.int64,
    )

    if pd.isna(label_string):
        return y

    text = str(
        label_string
    ).strip()

    if not text:
        return y

    for code in text.split("|"):
        code = code.strip()

        if not code:
            continue

        if code not in label_map:
            raise KeyError(
                f"Unknown label: {code}"
            )

        y[
            label_map[code]
        ] = 1

    return y


def build_patient_level_table(
    df,
    label_map,
):
    """
    Collapse ECG records to patient level.

    Multiple ECGs belonging to the same patient
    are represented by one patient-level row.

    Patient labels are the union of diagnoses
    observed across that patient's ECGs.
    """

    patient_rows = []

    for patient_id, group in df.groupby(
        "patient_id",
        sort=True,
    ):

        patient_y = np.zeros(
            len(label_map),
            dtype=np.int64,
        )

        for labels in group[
            "labels"
        ]:

            y = encode_label_string(
                labels,
                label_map,
            )

            patient_y = np.maximum(
                patient_y,
                y,
            )

        patient_rows.append(
            {
                "patient_id": str(
                    patient_id
                ),
                "target": patient_y,
            }
        )

    return patient_rows


def stratified_patient_split(
    domain_df,
    label_map,
    random_seed,
):
    """
    Patient-safe multilabel stratified
    train/validation split.
    """

    patient_rows = (
        build_patient_level_table(
            domain_df,
            label_map,
        )
    )

    patient_ids = np.array(
        [
            row["patient_id"]
            for row
            in patient_rows
        ],
        dtype=object,
    )

    y = np.stack(
        [
            row["target"]
            for row
            in patient_rows
        ],
        axis=0,
    )

    if len(
        patient_ids
    ) < 2:
        raise ValueError(
            "Not enough patients "
            "for train/validation split."
        )

    splitter = (
        MultilabelStratifiedShuffleSplit(
            n_splits=1,
            test_size=VAL_FRACTION,
            random_state=random_seed,
        )
    )

    train_idx, val_idx = next(
        splitter.split(
            np.zeros(
                len(
                    patient_ids
                )
            ),
            y,
        )
    )

    train_patients = set(
        patient_ids[
            train_idx
        ]
    )

    val_patients = set(
        patient_ids[
            val_idx
        ]
    )

    overlap = (
        train_patients
        & val_patients
    )

    if overlap:
        raise RuntimeError(
            "Patient leakage inside "
            "train/validation split."
        )

    train_df = (
        domain_df[
            domain_df[
                "patient_id"
            ]
            .astype(str)
            .isin(
                train_patients
            )
        ]
        .copy()
    )

    val_df = (
        domain_df[
            domain_df[
                "patient_id"
            ]
            .astype(str)
            .isin(
                val_patients
            )
        ]
        .copy()
    )

    return (
        train_df,
        val_df,
    )


def check_patient_leakage(
    fold_df,
):
    """
    Ensure one patient never appears
    in more than one split.
    """

    patient_split_counts = (
        fold_df.groupby(
            "patient_id"
        )[
            "split"
        ]
        .nunique()
    )

    leaking = (
        patient_split_counts[
            patient_split_counts
            > 1
        ]
    )

    if len(
        leaking
    ) > 0:

        examples = (
            leaking.index[
                :10
            ]
            .tolist()
        )

        raise RuntimeError(
            "Patient leakage detected. "
            f"Examples: {examples}"
        )


def calculate_class_support(
    fold_df,
    label_map,
):
    """
    Count positive examples for every
    class in train/val/test.
    """

    inverse_map = {
        index: code
        for code, index
        in label_map.items()
    }

    rows = []

    for split_name in [
        "train",
        "val",
        "test",
    ]:

        part = (
            fold_df[
                fold_df[
                    "split"
                ]
                == split_name
            ]
        )

        counts = np.zeros(
            len(label_map),
            dtype=np.int64,
        )

        for labels in part[
            "labels"
        ]:

            counts += (
                encode_label_string(
                    labels,
                    label_map,
                )
            )

        for class_idx in range(
            len(
                label_map
            )
        ):

            rows.append(
                {
                    "split": split_name,
                    "class_index": class_idx,
                    "snomed_code": (
                        inverse_map[
                            class_idx
                        ]
                    ),
                    "positive_records": int(
                        counts[
                            class_idx
                        ]
                    ),
                    "total_records": int(
                        len(
                            part
                        )
                    ),
                }
            )

    return pd.DataFrame(
        rows
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "=" * 72
    )

    print(
        "BUILDING PRIMARY LODO SPLITS"
    )

    print(
        "=" * 72
    )

    if not MASTER_MANIFEST.exists():
        raise FileNotFoundError(
            MASTER_MANIFEST
        )

    if not LABEL_MAP_PATH.exists():
        raise FileNotFoundError(
            LABEL_MAP_PATH
        )

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    label_map = (
        load_label_map()
    )

    print(
        "Classes:",
        len(
            label_map
        ),
    )

    master = pd.read_csv(
        MASTER_MANIFEST,
        dtype=str,
    )

    print(
        "Master records:",
        len(
            master
        ),
    )

    print(
        "Master domains:"
    )

    print(
        master[
            "domain_id"
        ]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print()

    # --------------------------------------------------------
    # Keep only six primary research domains.
    #
    # PTB and INCART remain untouched for later
    # supplementary external robustness testing.
    # --------------------------------------------------------

    primary = (
        master[
            master[
                "domain_id"
            ]
            .isin(
                PRIMARY_DOMAINS
            )
        ]
        .copy()
        .reset_index(
            drop=True
        )
    )

    print(
        "Primary-domain records:",
        len(
            primary
        ),
    )

    print()

    summary_rows = []

    # ========================================================
    # SIX LODO EXPERIMENTS
    # ========================================================

    for fold_index, heldout_domain in enumerate(
        PRIMARY_DOMAINS
    ):

        print(
            "=" * 72
        )

        print(
            f"FOLD {fold_index + 1}"
        )

        print(
            "Held-out domain:",
            heldout_domain,
        )

        print(
            "=" * 72
        )

        # ----------------------------------------------------
        # Entire held-out domain becomes OOD test data.
        # ----------------------------------------------------

        test_df = (
            primary[
                primary[
                    "domain_id"
                ]
                == heldout_domain
            ]
            .copy()
        )

        test_df[
            "split"
        ] = "test"

        # ----------------------------------------------------
        # Remaining 5 domains are split individually into
        # train and validation sets.
        #
        # Splitting each source separately ensures every
        # source remains represented in both train and val.
        # ----------------------------------------------------

        training_domains = [
            domain
            for domain
            in PRIMARY_DOMAINS
            if domain
            != heldout_domain
        ]

        train_parts = []
        val_parts = []

        for domain_index, domain in enumerate(
            training_domains
        ):

            domain_df = (
                primary[
                    primary[
                        "domain_id"
                    ]
                    == domain
                ]
                .copy()
            )

            domain_seed = (
                RANDOM_SEED
                + fold_index
                * 100
                + domain_index
            )

            train_domain_df, val_domain_df = (
                stratified_patient_split(
                    domain_df,
                    label_map,
                    domain_seed,
                )
            )

            train_domain_df[
                "split"
            ] = "train"

            val_domain_df[
                "split"
            ] = "val"

            train_parts.append(
                train_domain_df
            )

            val_parts.append(
                val_domain_df
            )

        train_df = pd.concat(
            train_parts,
            ignore_index=True,
        )

        val_df = pd.concat(
            val_parts,
            ignore_index=True,
        )

        # ----------------------------------------------------
        # Final fold
        # ----------------------------------------------------

        fold_df = pd.concat(
            [
                train_df,
                val_df,
                test_df,
            ],
            ignore_index=True,
        )

        fold_df = (
            fold_df
            .sort_values(
                [
                    "split",
                    "domain_id",
                    "record_id",
                ]
            )
            .reset_index(
                drop=True
            )
        )

        # ----------------------------------------------------
        # Integrity checks
        # ----------------------------------------------------

        check_patient_leakage(
            fold_df
        )

        test_domains = set(
            fold_df.loc[
                fold_df[
                    "split"
                ]
                == "test",
                "domain_id",
            ]
        )

        if test_domains != {
            heldout_domain
        }:
            raise RuntimeError(
                "Test split contains "
                "unexpected domains: "
                f"{test_domains}"
            )

        train_domains_found = set(
            fold_df.loc[
                fold_df[
                    "split"
                ]
                == "train",
                "domain_id",
            ]
        )

        expected_train_domains = set(
            training_domains
        )

        if (
            train_domains_found
            != expected_train_domains
        ):
            raise RuntimeError(
                "Training-domain mismatch."
            )

        # ----------------------------------------------------
        # Save fold manifest
        # ----------------------------------------------------

        fold_name = (
            f"holdout_"
            f"{heldout_domain}"
        )

        fold_path = (
            OUT_DIR
            / f"{fold_name}.csv"
        )

        fold_df.to_csv(
            fold_path,
            index=False,
        )

        # ----------------------------------------------------
        # Save class-support audit
        # ----------------------------------------------------

        support_df = (
            calculate_class_support(
                fold_df,
                label_map,
            )
        )

        support_path = (
            OUT_DIR
            / (
                f"{fold_name}"
                "_class_support.csv"
            )
        )

        support_df.to_csv(
            support_path,
            index=False,
        )

        # ----------------------------------------------------
        # Print fold summary
        # ----------------------------------------------------

        print()

        print(
            "Split counts:"
        )

        print(
            fold_df[
                "split"
            ]
            .value_counts()
            .reindex(
                [
                    "train",
                    "val",
                    "test",
                ]
            )
            .to_string()
        )

        print()

        print(
            "Domain x split:"
        )

        domain_split_table = (
            pd.crosstab(
                fold_df[
                    "domain_id"
                ],
                fold_df[
                    "split"
                ],
            )
            .reindex(
                columns=[
                    "train",
                    "val",
                    "test",
                ],
                fill_value=0,
            )
        )

        print(
            domain_split_table
            .to_string()
        )

        print()

        print(
            "Patient leakage: PASS"
        )

        print(
            "Manifest:",
            fold_path,
        )

        print(
            "Class support:",
            support_path,
        )

        # ----------------------------------------------------
        # Zero-positive diagnostic warnings
        # ----------------------------------------------------

        for split_name in [
            "train",
            "val",
            "test",
        ]:

            zero_support = (
                support_df[
                    (
                        support_df[
                            "split"
                        ]
                        == split_name
                    )
                    &
                    (
                        support_df[
                            "positive_records"
                        ]
                        .astype(int)
                        == 0
                    )
                ]
            )

            print(
                f"{split_name} classes "
                f"with zero positives:",
                len(
                    zero_support
                ),
            )

        print()

        # ----------------------------------------------------
        # Store summary
        # ----------------------------------------------------

        for domain in PRIMARY_DOMAINS:

            for split_name in [
                "train",
                "val",
                "test",
            ]:

                count = int(
                    (
                        (
                            fold_df[
                                "domain_id"
                            ]
                            == domain
                        )
                        &
                        (
                            fold_df[
                                "split"
                            ]
                            == split_name
                        )
                    )
                    .sum()
                )

                summary_rows.append(
                    {
                        "fold": fold_name,
                        "heldout_domain": (
                            heldout_domain
                        ),
                        "domain": domain,
                        "split": split_name,
                        "records": count,
                    }
                )

    # ========================================================
    # SAVE GLOBAL SUMMARY
    # ========================================================

    summary_df = pd.DataFrame(
        summary_rows
    )

    summary_path = (
        OUT_DIR
        / "lodo_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False,
    )

    # ========================================================
    # SAVE SUPPLEMENTARY DOMAIN MANIFEST
    # ========================================================

    supplementary = (
        master[
            master[
                "domain_id"
            ]
            .isin(
                SUPPLEMENTARY_DOMAINS
            )
        ]
        .copy()
        .reset_index(
            drop=True
        )
    )

    supplementary[
        "split"
    ] = "external_test"

    supplementary_path = (
        OUT_DIR
        / "supplementary_ptb_incart.csv"
    )

    supplementary.to_csv(
        supplementary_path,
        index=False,
    )

    print(
        "=" * 72
    )

    print(
        "LODO SPLIT GENERATION COMPLETE"
    )

    print(
        "=" * 72
    )

    print(
        "Primary folds:",
        len(
            PRIMARY_DOMAINS
        ),
    )

    print(
        "Summary:",
        summary_path,
    )

    print(
        "Supplementary external set:",
        supplementary_path,
    )

    print()

    print(
        "PTB and INCART were NOT used "
        "to construct the six main LODO folds."
    )

    print()

    print(
        "NEXT STEP:"
    )

    print(
        "Audit class prevalence and then "
        "train the first AnyLead-ERM fold."
    )


if __name__ == "__main__":
    main()