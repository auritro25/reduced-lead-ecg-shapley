from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(r"E:\ECG_Datasets")
RAW = ROOT / "raw"
META = ROOT / "physionet2021"
PROJECT_DATA = Path(r"E:\reliable_anylead_ecg\data")

REF_CSV = META / "physionet2021_references.csv"
SCORED_CSV = META / "dx_mapping_scored.csv"
FULL_CODES_CSV = META / "codes_SNOMED_full.csv"

PTBXL_DIR = RAW / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1"
PTBXL_DB = PTBXL_DIR / "ptbxl_database.csv"

DIRECT_DIRS = {
    "E": ("georgia", RAW / "Georgia", 500),
    "A": ("cpsc2018", RAW / "Training_WFDB", 500),
    "Q": ("cpsc_extra", RAW / "Training_2", 500),
    "S": ("ptb", RAW / "Training_PTB", 1000),
    "I": ("incart", RAW / "Training_StPetersburg", 257),
}

EXPECTED_COUNTS = {
    "chapman_shaoxing": 10247,
    "cpsc2018": 6877,
    "cpsc_extra": 3453,
    "georgia": 10344,
    "incart": 74,
    "ningbo": 34905,
    "ptb": 516,
    "ptbxl": 21837,
}


def require(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required file/folder not found: {path}")


def normalize_patient_id(value) -> str:
    if pd.isna(value):
        raise ValueError("PTB-XL patient_id contains a missing value.")
    return f"ptbxl_patient_{int(float(value))}"


def js_domain(record_id: str) -> str:
    num = int(record_id[2:])
    return "chapman_shaoxing" if num < 10647 else "ningbo"


def main() -> None:
    for p in [REF_CSV, SCORED_CSV, FULL_CODES_CSV, PTBXL_DB]:
        require(p)
    for _, folder, _ in DIRECT_DIRS.values():
        require(folder)
    require(RAW / "WFDB_ShaoxingUniv")
    require(PTBXL_DIR)

    PROJECT_DATA.mkdir(parents=True, exist_ok=True)

    refs = pd.read_csv(REF_CSV, sep=";", dtype=str)
    if len(refs) != 88253 or refs["id"].nunique() != 88253:
        raise ValueError(
            f"Expected 88,253 unique references, got rows={len(refs)}, "
            f"unique={refs['id'].nunique()}."
        )

    scored = pd.read_csv(SCORED_CSV, dtype=str)
    if "SNOMEDCTCode" not in scored.columns:
        raise ValueError(f"Unexpected scored mapping columns: {scored.columns.tolist()}")
    scored_codes = scored["SNOMEDCTCode"].astype(str).tolist()
    scored_set = set(scored_codes)

    full_codes = pd.read_csv(FULL_CODES_CSV, dtype={"SNOMED CT Code": str})
    all_codes = full_codes["SNOMED CT Code"].astype(str).tolist()
    all_set = set(all_codes)

    used_codes = set()
    for x in refs["labels"]:
        used_codes.update(str(x).split(","))
    missing = used_codes - all_set
    if missing:
        raise ValueError(f"Reference labels missing from full SNOMED mapping: {sorted(missing)}")

    ptbxl = pd.read_csv(PTBXL_DB)
    ptbxl_by_ecg = ptbxl.set_index(ptbxl["ecg_id"].astype(int), drop=False)

    rows = []
    missing_paths = []

    for rec in refs.itertuples(index=False):
        record_id = str(rec.id)
        labels_all_list = str(rec.labels).split(",")

        if record_id.startswith("HR"):
            ecg_id = int(record_id[2:])
            if ecg_id not in ptbxl_by_ecg.index:
                raise KeyError(f"{record_id} not found in PTB-XL ecg_id.")
            info = ptbxl_by_ecg.loc[ecg_id]
            if isinstance(info, pd.DataFrame):
                raise ValueError(f"Duplicate PTB-XL ecg_id detected: {ecg_id}")
            record_path = PTBXL_DIR / str(info["filename_hr"])
            domain_id = "ptbxl"
            patient_id = normalize_patient_id(info["patient_id"])
            sampling_rate = 500

        elif record_id.startswith("JS"):
            record_path = RAW / "WFDB_ShaoxingUniv" / record_id
            domain_id = js_domain(record_id)
            patient_id = f"{domain_id}_{record_id}"
            sampling_rate = 500

        else:
            prefix = record_id[0]
            if prefix not in DIRECT_DIRS:
                raise ValueError(f"Unknown record prefix for {record_id}")
            domain_id, folder, sampling_rate = DIRECT_DIRS[prefix]
            record_path = folder / record_id
            patient_id = f"{domain_id}_{record_id}"

        hea = record_path.with_suffix(".hea")
        if not hea.exists():
            missing_paths.append(str(hea))

        labels_scored_list = [x for x in labels_all_list if x in scored_set]

        rows.append(
            {
                "record_id": record_id,
                "record_path": record_path.as_posix(),
                "patient_id": patient_id,
                "domain_id": domain_id,
                "sampling_rate": sampling_rate,
                "labels": "|".join(labels_scored_list),
                "labels_scored": "|".join(labels_scored_list),
                "labels_all": "|".join(labels_all_list),
                "n_labels_scored": len(labels_scored_list),
                "n_labels_all": len(labels_all_list),
            }
        )

    if missing_paths:
        print("\nFirst missing waveform headers:")
        for p in missing_paths[:20]:
            print("  ", p)
        raise FileNotFoundError(f"{len(missing_paths)} waveform header files are missing.")

    manifest = pd.DataFrame(rows)

    counts = manifest["domain_id"].value_counts().to_dict()
    for domain, expected in EXPECTED_COUNTS.items():
        actual = int(counts.get(domain, 0))
        if actual != expected:
            raise ValueError(f"{domain}: expected {expected}, got {actual}")

    if len(manifest) != 88253:
        raise ValueError(f"Final manifest has {len(manifest)} rows, expected 88253.")
    if manifest["record_id"].nunique() != 88253:
        raise ValueError("Duplicate record IDs found in final manifest.")

    actual_scored = set()
    for x in manifest["labels"]:
        if x:
            actual_scored.update(x.split("|"))
    if not actual_scored.issubset(scored_set):
        raise ValueError("Default labels contain codes outside the scored mapping.")

    master_path = PROJECT_DATA / "master_manifest.csv"
    manifest.to_csv(master_path, index=False)

    scored_map = {code: i for i, code in enumerate(scored_codes)}
    all_map = {code: i for i, code in enumerate(all_codes)}

    with open(PROJECT_DATA / "label_map_scored.json", "w", encoding="utf-8") as f:
        json.dump(scored_map, f, indent=2)
    with open(PROJECT_DATA / "label_map_all133.json", "w", encoding="utf-8") as f:
        json.dump(all_map, f, indent=2)

    full_codes.to_csv(PROJECT_DATA / "diagnosis_lookup_133.csv", index=False)
    scored.to_csv(PROJECT_DATA / "diagnosis_lookup_scored.csv", index=False)

    print("\nSUCCESS")
    print("Master manifest:", master_path)
    print("Rows:", len(manifest))
    print("Unique record IDs:", manifest["record_id"].nunique())
    print("\nDomain counts:")
    print(manifest["domain_id"].value_counts().sort_index().to_string())
    print("\nDefault label space: official Challenge scored diagnoses")
    print("Scored classes:", len(scored_codes))
    print("Full classes available:", len(all_codes))
    print("Records with >=1 scored label:", int((manifest["n_labels_scored"] > 0).sum()))
    print("Records with zero scored labels:", int((manifest["n_labels_scored"] == 0).sum()))
    print("\nFiles written:")
    for name in [
        "master_manifest.csv",
        "label_map_scored.json",
        "label_map_all133.json",
        "diagnosis_lookup_133.csv",
        "diagnosis_lookup_scored.csv",
    ]:
        print(" ", PROJECT_DATA / name)


if __name__ == "__main__":
    main()
