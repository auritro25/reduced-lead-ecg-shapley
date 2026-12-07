import argparse
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--held-out-domain", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    df = pd.read_csv(args.manifest)
    required = {"patient_id", "domain_id"}
    if not required.issubset(df.columns):
        raise ValueError(f"Manifest must contain {sorted(required)}")

    held = df["domain_id"].astype(str) == str(args.held_out_domain)
    source = df.loc[~held].copy()
    target = df.loc[held].copy()

    if target.empty:
        raise ValueError("Held-out domain not found in manifest.")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=args.val_fraction,
        random_state=args.seed,
    )
    train_idx, val_idx = next(
        splitter.split(source, groups=source["patient_id"])
    )

    source.loc[:, "split"] = "train"
    source.iloc[val_idx, source.columns.get_loc("split")] = "val"
    target.loc[:, "split"] = "test"

    out = pd.concat([source, target], ignore_index=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)

    print(f"Wrote {args.output}")
    print(out["split"].value_counts())
    print("Held-out domain:", args.held_out_domain)


if __name__ == "__main__":
    main()
