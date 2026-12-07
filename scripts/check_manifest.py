import argparse
import json
import pandas as pd

from src.data.dataset import assert_no_patient_leakage


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--label-map", required=True)
    args = p.parse_args()

    df = pd.read_csv(args.manifest)
    assert_no_patient_leakage(args.manifest)

    with open(args.label_map, "r", encoding="utf-8") as f:
        label_map = json.load(f)

    unknown = set()
    for raw in df["labels"].fillna(""):
        for label in str(raw).split("|"):
            label = label.strip()
            if label and label not in label_map:
                unknown.add(label)

    if unknown:
        raise SystemExit(f"Unknown labels: {sorted(unknown)}")

    print("Manifest checks passed.")
    print(f"Rows: {len(df)}")
    print(f"Patients: {df['patient_id'].nunique()}")
    print(f"Domains: {sorted(df['domain_id'].astype(str).unique().tolist())}")
    print(df["split"].value_counts())


if __name__ == "__main__":
    main()
