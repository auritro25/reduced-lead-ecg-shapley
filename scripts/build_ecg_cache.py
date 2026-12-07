from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.data.leads import (
    STANDARD_LEADS,
    canonicalize_lead_name,
)
from src.data.preprocessing import (
    fix_length,
    resample_signal,
    robust_normalize,
)


# ============================================================
# DEFAULT SETTINGS
# ============================================================

MASTER_MANIFEST = (
    PROJECT_ROOT
    / "data"
    / "master_manifest_26.csv"
)

DEFAULT_CACHE_DIR = Path(
    r"E:\ECG_Datasets\cache_anylead_250hz_10s"
)

PRIMARY_DOMAINS = [
    "chapman_shaoxing",
    "cpsc2018",
    "cpsc_extra",
    "georgia",
    "ningbo",
    "ptbxl",
]

TARGET_FS = 250
DURATION_SECONDS = 10
TARGET_LENGTH = TARGET_FS * DURATION_SECONDS

CACHE_DTYPE = np.float32


# ============================================================
# WORKER GLOBALS
# ============================================================

_CACHE_SIGNAL = None
_CACHE_STATUS = None
_CACHE_SHAPE = None
_WORKER_ITEMS = 0


def _read_raw_record(
    record_path: str,
):
    """
    Read one 12-lead ECG before preprocessing.
    """

    path = Path(record_path)

    hea_path = path.with_suffix(".hea")
    mat_path = path.with_suffix(".mat")
    dat_path = path.with_suffix(".dat")

    if not hea_path.exists():
        raise FileNotFoundError(
            f"Missing header: {hea_path}"
        )

    # --------------------------------------------------------
    # Challenge MAT format
    # --------------------------------------------------------
    if mat_path.exists():

        from scipy.io import loadmat

        lines = hea_path.read_text(
            encoding="utf-8",
            errors="ignore",
        ).splitlines()

        if not lines:
            raise ValueError(
                f"Empty header: {hea_path}"
            )

        first = lines[0].split()

        if len(first) < 4:
            raise ValueError(
                f"Invalid header line: {lines[0]}"
            )

        n_leads = int(first[1])
        fs = int(
            round(
                float(first[2])
            )
        )

        names = []

        for line in lines[
            1:
            1 + n_leads
        ]:
            parts = line.split()

            if not parts:
                raise ValueError(
                    f"Invalid signal line: {hea_path}"
                )

            names.append(
                canonicalize_lead_name(
                    parts[-1]
                )
            )

        mat = loadmat(
            mat_path
        )

        if "val" not in mat:
            raise ValueError(
                f"'val' missing from {mat_path}"
            )

        signal = np.asarray(
            mat["val"],
            dtype=np.float32,
        )

        if signal.ndim != 2:
            raise ValueError(
                f"Invalid signal shape: {signal.shape}"
            )

        if signal.shape[0] != n_leads:
            if signal.shape[1] == n_leads:
                signal = signal.T
            else:
                raise ValueError(
                    f"Lead mismatch for {record_path}: "
                    f"{signal.shape}"
                )

    # --------------------------------------------------------
    # PTB-XL DAT format
    # --------------------------------------------------------
    elif dat_path.exists():

        import wfdb

        rec = wfdb.rdrecord(
            str(path)
        )

        if rec.p_signal is None:
            raise ValueError(
                f"No physical signal: {path}"
            )

        signal = rec.p_signal.T.astype(
            np.float32,
            copy=False,
        )

        names = [
            canonicalize_lead_name(
                name
            )
            for name in rec.sig_name
        ]

        fs = int(
            round(
                float(rec.fs)
            )
        )

    else:
        raise FileNotFoundError(
            f"No MAT or DAT signal for {record_path}"
        )

    # --------------------------------------------------------
    # Reorder all sources into identical canonical order
    # --------------------------------------------------------
    name_to_idx = {
        name: i
        for i, name
        in enumerate(names)
    }

    missing = [
        lead
        for lead in STANDARD_LEADS
        if lead not in name_to_idx
    ]

    if missing:
        raise ValueError(
            f"{record_path} missing leads: {missing}"
        )

    signal = np.stack(
        [
            signal[
                name_to_idx[lead]
            ]
            for lead in STANDARD_LEADS
        ],
        axis=0,
    )

    return (
        signal,
        fs,
    )


def _preprocess(
    record_path: str,
) -> np.ndarray:
    """
    Reproduce the current training preprocessing exactly:

    raw ECG
        -> resample 250 Hz
        -> fixed 10 seconds
        -> robust normalization
    """

    signal, fs = _read_raw_record(
        record_path
    )

    signal = resample_signal(
        signal,
        fs,
        TARGET_FS,
    )

    signal = fix_length(
        signal,
        TARGET_LENGTH,
    )

    signal = robust_normalize(
        signal
    )

    if signal.shape != (
        12,
        TARGET_LENGTH,
    ):
        raise ValueError(
            f"Unexpected final shape "
            f"{signal.shape} for {record_path}"
        )

    if not np.isfinite(
        signal
    ).all():
        raise ValueError(
            f"NaN/Inf detected in {record_path}"
        )

    return signal.astype(
        CACHE_DTYPE,
        copy=False,
    )


def _worker_init(
    signals_path: str,
    status_path: str,
    shape,
):
    global _CACHE_SIGNAL
    global _CACHE_STATUS
    global _CACHE_SHAPE
    global _WORKER_ITEMS

    _CACHE_SHAPE = tuple(
        shape
    )

    _CACHE_SIGNAL = np.memmap(
        signals_path,
        dtype=CACHE_DTYPE,
        mode="r+",
        shape=_CACHE_SHAPE,
    )

    _CACHE_STATUS = np.memmap(
        status_path,
        dtype=np.uint8,
        mode="r+",
        shape=(
            _CACHE_SHAPE[0],
        ),
    )

    _WORKER_ITEMS = 0


def _process_one(
    task,
):
    """
    Worker writes directly into its own memmap row,
    avoiding transfer of large ECG arrays back to parent.
    """

    global _WORKER_ITEMS

    row_index, record_id, record_path = task

    try:
        if int(
            _CACHE_STATUS[
                row_index
            ]
        ) == 1:
            return (
                row_index,
                record_id,
                None,
                True,
            )

        signal = _preprocess(
            record_path
        )

        _CACHE_SIGNAL[
            row_index
        ] = signal

        _CACHE_STATUS[
            row_index
        ] = 1

        _WORKER_ITEMS += 1

        if (
            _WORKER_ITEMS
            % 100
            == 0
        ):
            _CACHE_SIGNAL.flush()
            _CACHE_STATUS.flush()

        return (
            row_index,
            record_id,
            None,
            False,
        )

    except Exception:
        return (
            row_index,
            record_id,
            traceback.format_exc(),
            False,
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--workers",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--cache-dir",
        default=str(
            DEFAULT_CACHE_DIR
        ),
    )

    args = parser.parse_args()

    cache_dir = Path(
        args.cache_dir
    )

    cache_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "=" * 72
    )
    print(
        "BUILDING PREPROCESSED ECG CACHE"
    )
    print(
        "=" * 72
    )

    print(
        "Manifest:",
        MASTER_MANIFEST,
    )

    print(
        "Cache:",
        cache_dir,
    )

    print(
        "Workers:",
        args.workers,
    )

    print(
        "Target:",
        f"{TARGET_FS} Hz / "
        f"{DURATION_SECONDS} s",
    )

    print()

    master = pd.read_csv(
        MASTER_MANIFEST,
        dtype=str,
    )

    df = (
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

    if (
        df[
            "record_id"
        ]
        .duplicated()
        .any()
    ):
        raise ValueError(
            "Duplicate record IDs "
            "in primary manifest."
        )

    n = len(
        df
    )

    print(
        "Primary records:",
        n,
    )

    expected = 87663

    if n != expected:
        raise ValueError(
            f"Expected {expected} "
            f"primary ECGs, got {n}."
        )

    shape = (
        n,
        12,
        TARGET_LENGTH,
    )

    signals_path = (
        cache_dir
        / "signals_float32.dat"
    )

    status_path = (
        cache_dir
        / "completed_uint8.dat"
    )

    index_path = (
        cache_dir
        / "index.csv"
    )

    metadata_path = (
        cache_dir
        / "metadata.json"
    )

    errors_path = (
        cache_dir
        / "cache_errors.csv"
    )

    # --------------------------------------------------------
    # Stable cache row mapping
    # --------------------------------------------------------
    index_df = df[
        [
            "record_id",
            "record_path",
            "domain_id",
        ]
    ].copy()

    index_df.insert(
        0,
        "cache_row",
        np.arange(
            n,
            dtype=np.int64,
        ),
    )

    index_df.to_csv(
        index_path,
        index=False,
    )

    metadata = {
        "num_records": n,
        "shape": list(
            shape
        ),
        "dtype": "float32",
        "sampling_rate": (
            TARGET_FS
        ),
        "duration_seconds": (
            DURATION_SECONDS
        ),
        "standard_leads": (
            STANDARD_LEADS
        ),
        "primary_domains": (
            PRIMARY_DOMAINS
        ),
        "source_manifest": str(
            MASTER_MANIFEST
        ),
    }

    with open(
        metadata_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            metadata,
            f,
            indent=2,
        )

    # --------------------------------------------------------
    # Create or reopen cache files
    # --------------------------------------------------------
    if not signals_path.exists():
        print(
            "Creating signal cache..."
        )

        signal_mm = np.memmap(
            signals_path,
            dtype=CACHE_DTYPE,
            mode="w+",
            shape=shape,
        )

        signal_mm.flush()

        del signal_mm

    if not status_path.exists():
        status_mm = np.memmap(
            status_path,
            dtype=np.uint8,
            mode="w+",
            shape=(n,),
        )

        status_mm[:] = 0
        status_mm.flush()

        del status_mm

    status_mm = np.memmap(
        status_path,
        dtype=np.uint8,
        mode="r",
        shape=(n,),
    )

    completed_before = int(
        status_mm.sum()
    )

    del status_mm

    print(
        "Already cached:",
        completed_before,
    )

    print(
        "Remaining:",
        n - completed_before,
    )

    tasks = [
        (
            int(row.cache_row),
            str(row.record_id),
            str(row.record_path),
        )
        for row
        in index_df.itertuples(
            index=False
        )
    ]

    start = time.perf_counter()

    errors = []

    with ProcessPoolExecutor(
        max_workers=int(
            args.workers
        ),
        initializer=_worker_init,
        initargs=(
            str(
                signals_path
            ),
            str(
                status_path
            ),
            shape,
        ),
    ) as executor:

        results = executor.map(
            _process_one,
            tasks,
            chunksize=8,
        )

        for (
            row_index,
            record_id,
            error,
            skipped,
        ) in tqdm(
            results,
            total=n,
            desc="Caching ECGs",
        ):
            if error is not None:
                errors.append(
                    {
                        "cache_row": (
                            row_index
                        ),
                        "record_id": (
                            record_id
                        ),
                        "error": error,
                    }
                )

    # --------------------------------------------------------
    # Final flush / validation
    # --------------------------------------------------------
    signal_mm = np.memmap(
        signals_path,
        dtype=CACHE_DTYPE,
        mode="r+",
        shape=shape,
    )

    signal_mm.flush()

    del signal_mm

    status_mm = np.memmap(
        status_path,
        dtype=np.uint8,
        mode="r+",
        shape=(n,),
    )

    status_mm.flush()

    completed = int(
        status_mm.sum()
    )

    del status_mm

    elapsed = (
        time.perf_counter()
        - start
    )

    if errors:
        pd.DataFrame(
            errors
        ).to_csv(
            errors_path,
            index=False,
        )

        print()
        print(
            "CACHE ERRORS:",
            len(
                errors
            ),
        )

        print(
            "See:",
            errors_path,
        )

        raise RuntimeError(
            "Cache build completed "
            "with errors."
        )

    if completed != n:
        raise RuntimeError(
            f"Cache incomplete: "
            f"{completed}/{n}"
        )

    size_gb = (
        signals_path.stat().st_size
        / 1024**3
    )

    print()
    print(
        "=" * 72
    )
    print(
        "CACHE COMPLETE"
    )
    print(
        "=" * 72
    )

    print(
        "Cached records:",
        completed,
    )

    print(
        "Signal cache size:",
        f"{size_gb:.2f} GiB",
    )

    print(
        "Elapsed minutes:",
        f"{elapsed / 60:.1f}",
    )

    print(
        "Signals:",
        signals_path,
    )

    print(
        "Index:",
        index_path,
    )

    print(
        "Metadata:",
        metadata_path,
    )


if __name__ == "__main__":
    main()