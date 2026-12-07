from __future__ import annotations

from pathlib import Path

import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(r"E:\reliable_anylead_ecg")

DATA_DIR = PROJECT_ROOT / "data"

LODO_DIR = DATA_DIR / "lodo"

LOOKUP_PATH = (
    DATA_DIR
    / "diagnosis_lookup_scored26.csv"
)

OUTPUT_PATH = (
    LODO_DIR
    / "lodo_class_audit.csv"
)

COMMON_PATH = (
    LODO_DIR
    / "common_evaluable_classes.csv"
)


# ============================================================
# SETTINGS
# ============================================================

FOLDS = [
    "chapman_shaoxing",
    "cpsc2018",
    "cpsc_extra",
    "georgia",
    "ningbo",
    "ptbxl",
]

SUPPORT_THRESHOLDS = [
    1,
    5,
    10,
    20,
]


# ============================================================
# HELPERS
# ============================================================

def load_lookup() -> dict[str, str]:

    if not LOOKUP_PATH.exists():
        raise FileNotFoundError(
            f"Lookup not found: {LOOKUP_PATH}"
        )

    lookup_df = pd.read_csv(
        LOOKUP_PATH,
        dtype=str,
    )

    required = {
        "SNOMEDCTCode",
        "Class",
    }

    missing = (
        required
        - set(
            lookup_df.columns
        )
    )

    if missing:
        raise ValueError(
            "Lookup missing columns: "
            f"{sorted(missing)}"
        )

    return dict(
        zip(
            lookup_df["SNOMEDCTCode"],
            lookup_df["Class"],
        )
    )


def load_all_support_files(
    lookup: dict[str, str],
) -> pd.DataFrame:

    frames = []

    for heldout_domain in FOLDS:

        path = (
            LODO_DIR
            / (
                f"holdout_"
                f"{heldout_domain}"
                f"_class_support.csv"
            )
        )

        if not path.exists():
            raise FileNotFoundError(
                path
            )

        df = pd.read_csv(
            path,
            dtype={
                "snomed_code": str,
            },
        )

        df[
            "heldout_domain"
        ] = heldout_domain

        df[
            "class_name"
        ] = (
            df[
                "snomed_code"
            ]
            .map(
                lookup
            )
            .fillna(
                "UNKNOWN"
            )
        )

        df[
            "positive_records"
        ] = (
            df[
                "positive_records"
            ]
            .astype(int)
        )

        df[
            "total_records"
        ] = (
            df[
                "total_records"
            ]
            .astype(int)
        )

        frames.append(
            df
        )

    return pd.concat(
        frames,
        ignore_index=True,
    )


def print_zero_support(
    audit: pd.DataFrame,
) -> None:

    print()
    print(
        "=" * 78
    )

    print(
        "ZERO-POSITIVE CLASSES"
    )

    print(
        "=" * 78
    )

    for heldout_domain in FOLDS:

        print()
        print(
            f"HOLDOUT: {heldout_domain}"
        )

        fold = audit[
            audit[
                "heldout_domain"
            ]
            == heldout_domain
        ]

        for split_name in [
            "train",
            "val",
            "test",
        ]:

            zero = fold[
                (
                    fold[
                        "split"
                    ]
                    == split_name
                )
                &
                (
                    fold[
                        "positive_records"
                    ]
                    == 0
                )
            ]

            print(
                f"  {split_name.upper()} "
                f"zero-positive classes: "
                f"{len(zero)}"
            )

            if len(
                zero
            ) > 0:

                for row in zero.itertuples():

                    print(
                        "    "
                        f"{row.snomed_code:<12} "
                        f"{row.class_name}"
                    )


def print_low_support(
    audit: pd.DataFrame,
) -> None:

    print()
    print(
        "=" * 78
    )

    print(
        "LOW-SUPPORT TEST CLASSES"
    )

    print(
        "=" * 78
    )

    test = audit[
        audit[
            "split"
        ]
        == "test"
    ]

    for heldout_domain in FOLDS:

        fold = test[
            test[
                "heldout_domain"
            ]
            == heldout_domain
        ]

        print()
        print(
            f"HOLDOUT: {heldout_domain}"
        )

        for threshold in [
            1,
            5,
            10,
            20,
        ]:

            count = int(
                (
                    fold[
                        "positive_records"
                    ]
                    < threshold
                )
                .sum()
            )

            print(
                f"  classes with "
                f"< {threshold} positive "
                f"test records: {count}"
            )


def build_common_table(
    audit: pd.DataFrame,
) -> pd.DataFrame:

    records = []

    classes = (
        audit[
            [
                "class_index",
                "snomed_code",
                "class_name",
            ]
        ]
        .drop_duplicates()
        .sort_values(
            "class_index"
        )
    )

    for row in classes.itertuples():

        code = str(
            row.snomed_code
        )

        class_rows = audit[
            audit[
                "snomed_code"
            ]
            == code
        ]

        result = {
            "class_index": int(
                row.class_index
            ),
            "snomed_code": code,
            "class_name": row.class_name,
        }

        # ----------------------------------------------------
        # Minimum support across all folds
        # ----------------------------------------------------

        for split_name in [
            "train",
            "val",
            "test",
        ]:

            split_rows = class_rows[
                class_rows[
                    "split"
                ]
                == split_name
            ]

            result[
                f"min_{split_name}_positives"
            ] = int(
                split_rows[
                    "positive_records"
                ]
                .min()
            )

        # ----------------------------------------------------
        # Common-support flags
        # ----------------------------------------------------

        for threshold in SUPPORT_THRESHOLDS:

            train_ok = (
                result[
                    "min_train_positives"
                ]
                >= threshold
            )

            test_ok = (
                result[
                    "min_test_positives"
                ]
                >= threshold
            )

            both_ok = (
                train_ok
                and test_ok
            )

            result[
                f"train_all_folds_ge_{threshold}"
            ] = train_ok

            result[
                f"test_all_folds_ge_{threshold}"
            ] = test_ok

            result[
                f"train_test_all_folds_ge_{threshold}"
            ] = both_ok

        records.append(
            result
        )

    return pd.DataFrame(
        records
    )


def print_common_summary(
    common: pd.DataFrame,
) -> None:

    print()
    print(
        "=" * 78
    )

    print(
        "COMMON CROSS-FOLD CLASS SUPPORT"
    )

    print(
        "=" * 78
    )

    print()
    print(
        "Total canonical classes:",
        len(
            common
        ),
    )

    for threshold in SUPPORT_THRESHOLDS:

        train_count = int(
            common[
                f"train_all_folds_ge_{threshold}"
            ]
            .sum()
        )

        test_count = int(
            common[
                f"test_all_folds_ge_{threshold}"
            ]
            .sum()
        )

        both_count = int(
            common[
                f"train_test_all_folds_ge_{threshold}"
            ]
            .sum()
        )

        print()
        print(
            f"Threshold >= {threshold}"
        )

        print(
            "  present in TRAIN "
            "for every fold:",
            train_count,
        )

        print(
            "  present in TEST "
            "for every fold:",
            test_count,
        )

        print(
            "  present in BOTH "
            "train and test "
            "for every fold:",
            both_count,
        )


def print_problematic_classes(
    common: pd.DataFrame,
) -> None:

    print()
    print(
        "=" * 78
    )

    print(
        "CLASSES NOT PRESENT IN EVERY TRAINING FOLD"
    )

    print(
        "=" * 78
    )

    bad_train = common[
        common[
            "min_train_positives"
        ]
        == 0
    ]

    if bad_train.empty:

        print(
            "None"
        )

    else:

        for row in bad_train.itertuples():

            print(
                f"{row.snomed_code:<12} "
                f"{row.class_name:<20} "
                f"minimum train positives = "
                f"{row.min_train_positives}"
            )

    print()
    print(
        "=" * 78
    )

    print(
        "CLASSES NOT PRESENT IN EVERY TEST DOMAIN"
    )

    print(
        "=" * 78
    )

    bad_test = common[
        common[
            "min_test_positives"
        ]
        == 0
    ]

    if bad_test.empty:

        print(
            "None"
        )

    else:

        for row in bad_test.itertuples():

            print(
                f"{row.snomed_code:<12} "
                f"{row.class_name:<20} "
                f"minimum test positives = "
                f"{row.min_test_positives}"
            )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "=" * 78
    )

    print(
        "LODO CLASS SUPPORT AUDIT"
    )

    print(
        "=" * 78
    )

    lookup = (
        load_lookup()
    )

    audit = (
        load_all_support_files(
            lookup
        )
    )

    audit.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print(
        "Audit rows:",
        len(
            audit
        ),
    )

    print(
        "Audit saved to:",
        OUTPUT_PATH,
    )

    print_zero_support(
        audit
    )

    print_low_support(
        audit
    )

    common = (
        build_common_table(
            audit
        )
    )

    common.to_csv(
        COMMON_PATH,
        index=False,
    )

    print_common_summary(
        common
    )

    print_problematic_classes(
        common
    )

    print()
    print(
        "=" * 78
    )

    print(
        "AUDIT COMPLETE"
    )

    print(
        "=" * 78
    )

    print(
        "Common-class table:"
    )

    print(
        COMMON_PATH
    )


if __name__ == "__main__":
    main()