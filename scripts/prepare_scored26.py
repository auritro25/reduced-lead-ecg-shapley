from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


DATA_DIR = Path(r"E:\reliable_anylead_ecg\data")
IN_MANIFEST = DATA_DIR / "master_manifest.csv"
OUT_MANIFEST = DATA_DIR / "master_manifest_26.csv"
OUT_LABEL_MAP = DATA_DIR / "label_map_scored26.json"
OUT_LOOKUP = DATA_DIR / "diagnosis_lookup_scored26.csv"

# PhysioNet/CinC Challenge 2021 scored-equivalence groups:
# CLBBB~LBBB, CRBBB~RBBB, PAC~SVPB, PVC~VPB.
CANONICAL = {
    "164909002": "733534002",  # LBBB -> CLBBB/LBBB canonical group
    "59118001":  "713427006",  # RBBB -> CRBBB/RBBB canonical group
    "63593006":  "284470004",  # SVPB -> PAC/SVPB canonical group
    "17338001":  "427172004",  # VPB -> PVC/VPB canonical group
}

# Order follows the official 2021 Challenge weights.csv columns after
# collapsing the four equivalent diagnosis pairs.
CLASS_ORDER_26 = [
    "164889003",  # AF
    "164890007",  # AFL
    "6374002",    # BBB
    "426627000",  # Brady
    "733534002",  # CLBBB|LBBB
    "713427006",  # CRBBB|RBBB
    "270492004",  # IAVB
    "713426002",  # IRBBB
    "39732003",   # LAD
    "445118002",  # LAnFB
    "164947007",  # LPR
    "251146004",  # LQRSV
    "111975006",  # LQT
    "698252002",  # NSIVCB
    "426783006",  # NSR
    "284470004",  # PAC|SVPB
    "10370003",   # PR
    "365413008",  # PRWP
    "427172004",  # PVC|VPB
    "164917005",  # QAb
    "47665007",   # RAD
    "427393009",  # SA
    "426177001",  # SB
    "427084000",  # STach
    "164934002",  # TAb
    "59931005",   # TInv
]

GROUP_NAME = {
    "733534002": "CLBBB|LBBB",
    "713427006": "CRBBB|RBBB",
    "284470004": "PAC|SVPB",
    "427172004": "PVC|VPB",
}


def merge_label_string(raw: str) -> str:
    if pd.isna(raw) or not str(raw).strip():
        return ""
    seen = set()
    merged = []
    for code in str(raw).split("|"):
        code = code.strip()
        if not code:
            continue
        code = CANONICAL.get(code, code)
        if code not in seen:
            seen.add(code)
            merged.append(code)
    # Keep deterministic class order.
    present = set(merged)
    return "|".join([c for c in CLASS_ORDER_26 if c in present])


def main() -> None:
    if not IN_MANIFEST.exists():
        raise FileNotFoundError(IN_MANIFEST)

    df = pd.read_csv(IN_MANIFEST, dtype=str)

    required = {"record_id", "labels", "labels_all", "domain_id", "patient_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest missing required columns: {sorted(missing)}")

    # Preserve the original 30 scored-code representation.
    df["labels_scored_raw30"] = df["labels"].fillna("")
    df["labels"] = df["labels_scored_raw30"].map(merge_label_string)
    df["labels_scored26"] = df["labels"]
    df["n_labels_scored26"] = df["labels"].map(
        lambda x: 0 if pd.isna(x) or not str(x).strip() else len(str(x).split("|"))
    )

    observed = set()
    for raw in df["labels"]:
        if pd.isna(raw) or not str(raw).strip():
            continue
        observed.update(str(raw).split("|"))

    unexpected = observed - set(CLASS_ORDER_26)
    if unexpected:
        raise ValueError(f"Unexpected scored labels after merging: {sorted(unexpected)}")

    if len(df) != 88253 or df["record_id"].nunique() != 88253:
        raise ValueError(
            f"Expected 88,253 unique records; rows={len(df)}, "
            f"unique={df['record_id'].nunique()}."
        )

    label_map = {code: i for i, code in enumerate(CLASS_ORDER_26)}
    with open(OUT_LABEL_MAP, "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2)

    # Build a compact lookup from the existing scored diagnosis table where possible.
    lookup30_path = DATA_DIR / "diagnosis_lookup_scored.csv"
    if lookup30_path.exists():
        lookup30 = pd.read_csv(lookup30_path, dtype=str)
        code_col = "SNOMEDCTCode"
        if code_col in lookup30.columns:
            by_code = lookup30.set_index(code_col)
            rows = []
            for code in CLASS_ORDER_26:
                if code in GROUP_NAME:
                    rows.append({
                        "SNOMEDCTCode": code,
                        "Class": GROUP_NAME[code],
                        "canonical_group": "1",
                    })
                elif code in by_code.index:
                    r = by_code.loc[code]
                    rows.append({
                        "SNOMEDCTCode": code,
                        "Class": str(r.get("Abbreviation", r.get("Dx", code))),
                        "canonical_group": "0",
                    })
                else:
                    rows.append({
                        "SNOMEDCTCode": code,
                        "Class": code,
                        "canonical_group": "0",
                    })
            pd.DataFrame(rows).to_csv(OUT_LOOKUP, index=False)

    df.to_csv(OUT_MANIFEST, index=False)

    print("SUCCESS")
    print("Input records:", len(df))
    print("Output manifest:", OUT_MANIFEST)
    print("Label map:", OUT_LABEL_MAP)
    print("Classes:", len(label_map))
    print("Observed canonical classes:", len(observed))
    print("Records with >=1 scored26 label:", int((df["n_labels_scored26"].astype(int) > 0).sum()))
    print("Records with zero scored26 labels:", int((df["n_labels_scored26"].astype(int) == 0).sum()))
    print("\nDomain counts:")
    print(df["domain_id"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
