"""Seed-averaged exhaustive table: mean AUPRC and AUROC over seeds 42, 123 and 2026 for every fold, subset and class.
Input: exhaustive255_3seeds.csv (3 seeds x 6 folds x 255 subsets x 26 classes). Output: ex.csv with seed = 0 (39,780 rows).
Because the Shapley value is linear in v, Shapley values of the averaged game equal the average of the seeds' Shapley values."""
import sys
import pandas as pd

src = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/v8/new/exhaustive255_3seeds.csv"
dst = sys.argv[2] if len(sys.argv) > 2 else "/home/claude/ex3/ex.csv"
E = pd.read_csv(src)
assert sorted(E.seed.unique()) == [42, 123, 2026] and len(E) == 3 * 6 * 255 * 26
keys = ["method", "fold", "mask_id", "lead_names", "lead_count", "class_index", "class_code", "n_records", "positives", "prevalence"]
assert (E.groupby(keys).size() == 3).all(), "every subset and class must appear once per seed with identical test labels"
A = E.groupby(keys, as_index=False)[["auprc", "auroc"]].mean().assign(seed=0)
A = A[["method", "fold", "seed", "mask_id", "lead_names", "lead_count", "class_index", "class_code", "n_records", "positives", "prevalence", "auprc", "auroc"]]
A.to_csv(dst, index=False)
print("seed-averaged rows:", len(A))
