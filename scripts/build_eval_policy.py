from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(
    r"E:\reliable_anylead_ecg"
)

DATA_DIR = PROJECT_ROOT / "data"
LODO_DIR = DATA_DIR / "lodo"

AUDIT_PATH = (
    LODO_DIR
    / "lodo_class_audit.csv"
)

COMMON_PATH = (
    LODO_DIR
    / "common_evaluable_classes.csv"
)

OUTPUT_PATH = (
    LODO_DIR
    / "evaluation_policy.json"
)


FOLDS = [
    "chapman_shaoxing",
    "cpsc2018",
    "cpsc_extra",
    "georgia",
    "ningbo",
    "ptbxl",
]


def main():

    audit = pd.read_csv(
        AUDIT_PATH,
        dtype={
            "snomed_code": str,
        },
    )

    common = pd.read_csv(
        COMMON_PATH,
        dtype={
            "snomed_code": str,
        },
    )

    policy = {
        "description": (
            "Support-aware evaluation policy "
            "for six-domain LODO experiments."
        ),
        "primary_rule": (
            "A class is fold-evaluable only if "
            "it has positive training support "
            "and at least one positive example "
            "in the held-out test domain."
        ),
        "folds": {},
    }

    # =====================================================
    # COMMON CLASS SETS
    # =====================================================

    common_ge1 = (
        common[
            common[
                "train_test_all_folds_ge_1"
            ]
            .astype(str)
            .str.lower()
            .isin(
                ["true", "1"]
            )
        ]
        ["snomed_code"]
        .astype(str)
        .tolist()
    )

    common_ge5 = (
        common[
            common[
                "train_test_all_folds_ge_5"
            ]
            .astype(str)
            .str.lower()
            .isin(
                ["true", "1"]
            )
        ]
        ["snomed_code"]
        .astype(str)
        .tolist()
    )

    common_ge10 = (
        common[
            common[
                "train_test_all_folds_ge_10"
            ]
            .astype(str)
            .str.lower()
            .isin(
                ["true", "1"]
            )
        ]
        ["snomed_code"]
        .astype(str)
        .tolist()
    )

    policy[
        "common_all_folds_ge1"
    ] = common_ge1

    policy[
        "common_all_folds_ge5"
    ] = common_ge5

    policy[
        "common_all_folds_ge10"
    ] = common_ge10

    # =====================================================
    # FOLD-SPECIFIC POLICIES
    # =====================================================

    for heldout_domain in FOLDS:

        fold = audit[
            audit[
                "heldout_domain"
            ]
            == heldout_domain
        ].copy()

        train = (
            fold[
                fold["split"]
                == "train"
            ]
            .set_index(
                "snomed_code"
            )
        )

        test = (
            fold[
                fold["split"]
                == "test"
            ]
            .set_index(
                "snomed_code"
            )
        )

        codes = sorted(
            set(
                train.index
            )
            & set(
                test.index
            )
        )

        evaluable_ge1 = []
        evaluable_ge5 = []
        evaluable_ge10 = []

        excluded_no_train = []
        excluded_no_test = []

        for code in codes:

            train_pos = int(
                train.loc[
                    code,
                    "positive_records"
                ]
            )

            test_pos = int(
                test.loc[
                    code,
                    "positive_records"
                ]
            )

            if train_pos == 0:
                excluded_no_train.append(
                    code
                )

            if test_pos == 0:
                excluded_no_test.append(
                    code
                )

            if (
                train_pos >= 1
                and test_pos >= 1
            ):
                evaluable_ge1.append(
                    code
                )

            if (
                train_pos >= 5
                and test_pos >= 5
            ):
                evaluable_ge5.append(
                    code
                )

            if (
                train_pos >= 10
                and test_pos >= 10
            ):
                evaluable_ge10.append(
                    code
                )

        policy[
            "folds"
        ][heldout_domain] = {
            "evaluable_ge1": (
                evaluable_ge1
            ),
            "evaluable_ge5": (
                evaluable_ge5
            ),
            "evaluable_ge10": (
                evaluable_ge10
            ),
            "excluded_no_train_support": (
                excluded_no_train
            ),
            "excluded_no_test_support": (
                excluded_no_test
            ),
            "n_evaluable_ge1": len(
                evaluable_ge1
            ),
            "n_evaluable_ge5": len(
                evaluable_ge5
            ),
            "n_evaluable_ge10": len(
                evaluable_ge10
            ),
        }

    # =====================================================
    # SAVE
    # =====================================================

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            policy,
            f,
            indent=2,
        )

    # =====================================================
    # PRINT SUMMARY
    # =====================================================

    print(
        "=" * 72
    )

    print(
        "EVALUATION POLICY CREATED"
    )

    print(
        "=" * 72
    )

    print()

    print(
        "Common classes >=1:",
        len(
            common_ge1
        ),
    )

    print(
        common_ge1
    )

    print()

    print(
        "Common classes >=5:",
        len(
            common_ge5
        ),
    )

    print(
        common_ge5
    )

    print()

    print(
        "Common classes >=10:",
        len(
            common_ge10
        ),
    )

    print(
        common_ge10
    )

    print()

    for fold in FOLDS:

        info = policy[
            "folds"
        ][fold]

        print(
            fold
        )

        print(
            "  evaluable >=1:",
            info[
                "n_evaluable_ge1"
            ],
        )

        print(
            "  evaluable >=5:",
            info[
                "n_evaluable_ge5"
            ],
        )

        print(
            "  evaluable >=10:",
            info[
                "n_evaluable_ge10"
            ],
        )

        print(
            "  no train support:",
            info[
                "excluded_no_train_support"
            ],
        )

        print(
            "  no test support:",
            info[
                "excluded_no_test_support"
            ],
        )

        print()

    print(
        "Saved:"
    )

    print(
        OUTPUT_PATH
    )


if __name__ == "__main__":
    main()