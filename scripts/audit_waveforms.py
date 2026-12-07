from pathlib import Path

import pandas as pd
import wfdb
from scipy.io import loadmat

MANIFEST = Path(r"E:\reliable_anylead_ecg\data\master_manifest.csv")

STANDARD_LEADS = [
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6"
]

df = pd.read_csv(MANIFEST, dtype=str)

print("Manifest rows:", len(df))
print()

for domain, group in df.groupby("domain_id"):

    row = group.iloc[0]
    record_id = row["record_id"]
    record_path = Path(row["record_path"])

    hea_path = record_path.with_suffix(".hea")
    mat_path = record_path.with_suffix(".mat")
    dat_path = record_path.with_suffix(".dat")

    header = hea_path.read_text(
        encoding="utf-8",
        errors="ignore"
    ).splitlines()

    first = header[0].split()

    n_leads = int(first[1])
    fs = float(first[2])

    leads = []
    for line in header[1:1+n_leads]:
        leads.append(line.split()[-1])

    if mat_path.exists():

        data = loadmat(mat_path)

        if "val" not in data:
            raise RuntimeError(
                f"{mat_path} does not contain variable 'val'"
            )

        signal = data["val"]
        storage = "MAT"

    elif dat_path.exists():

        rec = wfdb.rdrecord(str(record_path))

        signal = rec.p_signal.T
        storage = "WFDB DAT"

    else:

        raise FileNotFoundError(
            f"No waveform found for {record_path}"
        )

    print("=" * 65)
    print("DOMAIN:", domain)
    print("RECORD:", record_id)
    print("STORAGE:", storage)
    print("SHAPE:", signal.shape)
    print("FS:", fs)
    print("LEADS:", leads)

    if signal.shape[0] != 12:
        print("WARNING: expected 12 leads")

    missing = set(STANDARD_LEADS) - set(leads)

    if missing:
        print("WARNING: missing standard leads:", missing)
    else:
        print("12-LEAD CHECK: PASS")

print()
print("WAVEFORM AUDIT COMPLETE")
