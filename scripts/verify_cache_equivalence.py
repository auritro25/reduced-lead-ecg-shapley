from __future__ import annotations

import sys
from pathlib import Path

# ============================================================
# MAKE PROJECT ROOT IMPORTABLE
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(PROJECT_ROOT),
    )

# ============================================================
# NORMAL IMPORTS
# ============================================================

import numpy as np
import pandas as pd

from src.data.cached_dataset import CachedECGDataset
from src.data.dataset import WFDBECGDataset


# ============================================================
# PATHS / SETTINGS
# ============================================================

MANIFEST = (
    PROJECT_ROOT
    / "data"
    / "lodo"
    / "holdout_cpsc_extra.csv"
)

LABEL_MAP = (
    PROJECT_ROOT
    / "data"
    / "label_map_scored26.json"
)

CACHE_DIR = Path(
    r"E:\ECG_Datasets\cache_anylead_250hz_10s"
)

TARGET_FS = 250
DURATION_SECONDS = 10

NUM_SAMPLES_PER_SPLIT = 30
SEED = 42


# ============================================================
# DOMAIN MAP
# ============================================================

def build_domain_map():

    df = pd.read_csv(
        MANIFEST,
        dtype=str,
    )

    domains = sorted(
        df[
            "domain_id"
        ]
        .astype(str)
        .unique()
        .tolist()
    )

    return {
        domain: i
        for i, domain
        in enumerate(domains)
    }


# ============================================================
# DATASETS
# ============================================================

def build_datasets(
    split: str,
    domain_to_id,
):

    raw = WFDBECGDataset(
        manifest_path=str(
            MANIFEST
        ),
        label_map_path=str(
            LABEL_MAP
        ),
        split=split,
        target_fs=TARGET_FS,
        duration_seconds=DURATION_SECONDS,
        random_leads=False,
        min_leads=1,
        max_leads=12,
        domain_to_id=(
            domain_to_id
        ),
    )

    cached = CachedECGDataset(
        manifest_path=str(
            MANIFEST
        ),
        label_map_path=str(
            LABEL_MAP
        ),
        cache_dir=str(
            CACHE_DIR
        ),
        split=split,
        random_leads=False,
        min_leads=1,
        max_leads=12,
        domain_to_id=(
            domain_to_id
        ),
    )

    return (
        raw,
        cached,
    )


# ============================================================
# SAMPLE INDICES
# ============================================================

def choose_indices(
    n: int,
    count: int,
    seed: int,
):

    if n <= count:

        return np.arange(
            n,
            dtype=int,
        )

    rng = np.random.default_rng(
        seed
    )

    random_indices = rng.choice(
        n,
        size=count,
        replace=False,
    )

    required = np.array(
        [
            0,
            n // 2,
            n - 1,
        ],
        dtype=int,
    )

    indices = np.unique(
        np.concatenate(
            [
                required,
                random_indices,
            ]
        )
    )

    return indices


# ============================================================
# VERIFY ONE SPLIT
# ============================================================

def verify_split(
    split: str,
    domain_to_id,
):

    raw, cached = build_datasets(
        split,
        domain_to_id,
    )

    if len(raw) != len(cached):

        raise RuntimeError(
            f"{split}: dataset length mismatch: "
            f"raw={len(raw)}, "
            f"cached={len(cached)}"
        )

    indices = choose_indices(
        len(raw),
        NUM_SAMPLES_PER_SPLIT,
        SEED,
    )

    print()
    print(
        "=" * 72
    )
    print(
        f"SPLIT: {split}"
    )
    print(
        f"Total records: {len(raw)}"
    )
    print(
        f"Testing records: {len(indices)}"
    )
    print(
        "=" * 72
    )

    max_abs_global = 0.0
    mean_abs_values = []

    failures = []

    for position, idx in enumerate(
        indices,
        start=1,
    ):

        idx = int(
            idx
        )

        raw_item = raw[
            idx
        ]

        cached_item = cached[
            idx
        ]

        # ----------------------------------------------------
        # SIGNALS
        # ----------------------------------------------------

        raw_x = (
            raw_item
            .signals
            .detach()
            .cpu()
            .numpy()
            .astype(
                np.float32,
                copy=False,
            )
        )

        cached_x = (
            cached_item
            .signals
            .detach()
            .cpu()
            .numpy()
            .astype(
                np.float32,
                copy=False,
            )
        )

        if (
            raw_x.shape
            != cached_x.shape
        ):

            failures.append(
                {
                    "index": idx,
                    "problem": (
                        "signal_shape"
                    ),
                    "raw": str(
                        raw_x.shape
                    ),
                    "cached": str(
                        cached_x.shape
                    ),
                }
            )

            continue

        difference = np.abs(
            raw_x
            - cached_x
        )

        max_abs = float(
            difference.max()
        )

        mean_abs = float(
            difference.mean()
        )

        max_abs_global = max(
            max_abs_global,
            max_abs,
        )

        mean_abs_values.append(
            mean_abs
        )

        # ----------------------------------------------------
        # TARGETS
        # ----------------------------------------------------

        raw_targets = (
            raw_item
            .targets
            .detach()
            .cpu()
            .numpy()
        )

        cached_targets = (
            cached_item
            .targets
            .detach()
            .cpu()
            .numpy()
        )

        if not np.array_equal(
            raw_targets,
            cached_targets,
        ):

            failures.append(
                {
                    "index": idx,
                    "problem": (
                        "targets"
                    ),
                    "raw": (
                        raw_targets.tolist()
                    ),
                    "cached": (
                        cached_targets.tolist()
                    ),
                }
            )

        # ----------------------------------------------------
        # LEAD IDs
        # ----------------------------------------------------

        raw_leads = (
            raw_item
            .lead_ids
            .detach()
            .cpu()
            .numpy()
        )

        cached_leads = (
            cached_item
            .lead_ids
            .detach()
            .cpu()
            .numpy()
        )

        if not np.array_equal(
            raw_leads,
            cached_leads,
        ):

            failures.append(
                {
                    "index": idx,
                    "problem": (
                        "lead_ids"
                    ),
                    "raw": (
                        raw_leads.tolist()
                    ),
                    "cached": (
                        cached_leads.tolist()
                    ),
                }
            )

        # ----------------------------------------------------
        # DOMAIN
        # ----------------------------------------------------

        if (
            int(
                raw_item.domain_id
            )
            != int(
                cached_item.domain_id
            )
        ):

            failures.append(
                {
                    "index": idx,
                    "problem": (
                        "domain_id"
                    ),
                    "raw": (
                        raw_item.domain_id
                    ),
                    "cached": (
                        cached_item.domain_id
                    ),
                }
            )

        # ----------------------------------------------------
        # PATIENT
        # ----------------------------------------------------

        if (
            str(
                raw_item.patient_id
            )
            != str(
                cached_item.patient_id
            )
        ):

            failures.append(
                {
                    "index": idx,
                    "problem": (
                        "patient_id"
                    ),
                    "raw": str(
                        raw_item.patient_id
                    ),
                    "cached": str(
                        cached_item.patient_id
                    ),
                }
            )

        print(
            f"{position:03d}/"
            f"{len(indices):03d} | "
            f"idx={idx:6d} | "
            f"max_abs="
            f"{max_abs:.12f} | "
            f"mean_abs="
            f"{mean_abs:.12f}"
        )

    # ========================================================
    # SUMMARY
    # ========================================================

    if mean_abs_values:

        mean_abs_global = float(
            np.mean(
                mean_abs_values
            )
        )

    else:

        mean_abs_global = float(
            "nan"
        )

    print()
    print(
        f"{split.upper()} MAX ABS DIFF  = "
        f"{max_abs_global:.12f}"
    )

    print(
        f"{split.upper()} MEAN ABS DIFF = "
        f"{mean_abs_global:.12f}"
    )

    if failures:

        print()
        print(
            f"{split.upper()} "
            f"METADATA FAILURES = "
            f"{len(failures)}"
        )

        for failure in failures[
            :20
        ]:

            print(
                failure
            )

        raise RuntimeError(
            f"{split}: "
            "raw/cache equivalence failed."
        )

    print(
        f"{split.upper()} METADATA = PASS"
    )

    return {
        "max_abs": (
            max_abs_global
        ),
        "mean_abs": (
            mean_abs_global
        ),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "=" * 72
    )
    print(
        "RAW VS PREPROCESSED CACHE VERIFICATION"
    )
    print(
        "=" * 72
    )

    print(
        "PROJECT ROOT:",
        PROJECT_ROOT,
    )

    print(
        "MANIFEST:",
        MANIFEST,
    )

    print(
        "CACHE:",
        CACHE_DIR,
    )

    print()

    # --------------------------------------------------------
    # Path validation
    # --------------------------------------------------------

    if not MANIFEST.exists():

        raise FileNotFoundError(
            f"Manifest not found: "
            f"{MANIFEST}"
        )

    if not LABEL_MAP.exists():

        raise FileNotFoundError(
            f"Label map not found: "
            f"{LABEL_MAP}"
        )

    if not CACHE_DIR.exists():

        raise FileNotFoundError(
            f"Cache directory "
            f"not found: "
            f"{CACHE_DIR}"
        )

    # --------------------------------------------------------
    # Domain mapping
    # --------------------------------------------------------

    domain_to_id = (
        build_domain_map()
    )

    print(
        "DOMAIN MAP:",
        domain_to_id,
    )

    # --------------------------------------------------------
    # Check train / validation / test
    # --------------------------------------------------------

    results = {}

    for split in [
        "train",
        "val",
        "test",
    ]:

        results[
            split
        ] = verify_split(
            split,
            domain_to_id,
        )

    # --------------------------------------------------------
    # Overall result
    # --------------------------------------------------------

    overall_max = max(
        result[
            "max_abs"
        ]
        for result
        in results.values()
    )

    print()
    print(
        "=" * 72
    )

    print(
        "FINAL CACHE VERIFICATION"
    )

    print(
        "=" * 72
    )

    print(
        "TRAIN MAX ABS DIFF = "
        f"{results['train']['max_abs']:.12f}"
    )

    print(
        "VAL MAX ABS DIFF   = "
        f"{results['val']['max_abs']:.12f}"
    )

    print(
        "TEST MAX ABS DIFF  = "
        f"{results['test']['max_abs']:.12f}"
    )

    print()

    print(
        "OVERALL MAX ABS DIFF = "
        f"{overall_max:.12f}"
    )

    print()

    if overall_max <= 1e-6:

        print(
            "CACHE EQUIVALENCE = PASS"
        )

    elif overall_max <= 1e-4:

        print(
            "CACHE EQUIVALENCE = "
            "PASS WITH TINY "
            "NUMERICAL DIFFERENCE"
        )

    else:

        print(
            "CACHE EQUIVALENCE = FAIL"
        )

        raise RuntimeError(
            "Cached ECGs do not "
            "numerically match raw "
            "preprocessing."
        )

    print(
        "=" * 72
    )


if __name__ == "__main__":
    main()