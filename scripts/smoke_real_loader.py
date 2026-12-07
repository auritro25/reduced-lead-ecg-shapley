from pathlib import Path
import sys

import pandas as pd


# ---------------------------------------------------------
# Add project root to Python import path
# ---------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.data.dataset import WFDBECGDataset


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------
MANIFEST = PROJECT_ROOT / "data" / "master_manifest_26.csv"
LABEL_MAP = PROJECT_ROOT / "data" / "label_map_scored26.json"
SMOKE_MANIFEST = PROJECT_ROOT / "data" / "loader_smoke.csv"


def main():
    # -----------------------------------------------------
    # Load complete manifest
    # -----------------------------------------------------
    df = pd.read_csv(MANIFEST)

    print("Full manifest rows:", len(df))
    print("Domains:", sorted(df["domain_id"].unique().tolist()))
    print()

    # -----------------------------------------------------
    # Select one ECG from each domain
    # -----------------------------------------------------
    smoke = (
        df.groupby(
            "domain_id",
            group_keys=False
        )
        .head(1)
        .copy()
        .reset_index(drop=True)
    )

    smoke["split"] = "train"

    smoke.to_csv(
        SMOKE_MANIFEST,
        index=False
    )

    # -----------------------------------------------------
    # Global domain mapping
    # -----------------------------------------------------
    domains = sorted(
        smoke["domain_id"]
        .astype(str)
        .unique()
        .tolist()
    )

    domain_to_id = {
        domain: idx
        for idx, domain in enumerate(domains)
    }

    print("Domain mapping:")
    for domain, idx in domain_to_id.items():
        print(f"  {idx}: {domain}")

    print()

    # -----------------------------------------------------
    # Build real dataset
    # -----------------------------------------------------
    dataset = WFDBECGDataset(
        manifest_path=str(SMOKE_MANIFEST),
        label_map_path=str(LABEL_MAP),
        split="train",
        target_fs=250,
        duration_seconds=10,
        random_leads=False,
        min_leads=1,
        max_leads=12,
        domain_to_id=domain_to_id,
    )

    print("Smoke-test records:", len(dataset))
    print()

    # -----------------------------------------------------
    # Test one ECG from every domain
    # -----------------------------------------------------
    for i in range(len(dataset)):
        item = dataset[i]
        row = smoke.iloc[i]

        print("=" * 70)
        print("DOMAIN:", row["domain_id"])
        print("RECORD:", row["record_id"])
        print("SIGNAL SHAPE:", tuple(item.signals.shape))
        print("NUMBER OF LEADS:", len(item.lead_ids))
        print("LEAD IDS:", item.lead_ids.tolist())
        print("TARGET SHAPE:", tuple(item.targets.shape))
        print("POSITIVE TARGETS:", int(item.targets.sum().item()))
        print("DOMAIN ID:", item.domain_id)
        print("LEAD GROUP ID:", item.lead_group_id)
        print("PATIENT ID:", item.patient_id)

        # -------------------------------------------------
        # Required checks
        # -------------------------------------------------
        assert item.signals.ndim == 2, (
            f"Signal must be 2-D, got "
            f"{tuple(item.signals.shape)}"
        )

        assert item.signals.shape[0] == 12, (
            f"{row['domain_id']} has "
            f"{item.signals.shape[0]} leads instead of 12."
        )

        assert item.signals.shape[1] == 2500, (
            f"{row['domain_id']} signal length is "
            f"{item.signals.shape[1]}, expected 2500."
        )

        assert len(item.lead_ids) == 12, (
            f"{row['domain_id']} has "
            f"{len(item.lead_ids)} lead IDs instead of 12."
        )

        assert item.targets.shape[0] == 26, (
            f"Target vector has "
            f"{item.targets.shape[0]} classes instead of 26."
        )

        print("STATUS: PASS")

    print()
    print("=" * 70)
    print("REAL LOADER TEST PASSED")
    print("All domains successfully loaded.")
    print("Expected signal format: (12, 2500)")
    print("Expected target format: (26,)")
    print("=" * 70)


if __name__ == "__main__":
    main()