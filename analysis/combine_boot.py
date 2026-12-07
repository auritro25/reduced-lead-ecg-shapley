"""Average the paired bootstrap arrays over seeds 42, 123, 2026 (same resamples) -> /home/claude/ex3/boot_{fold}.npz"""
import numpy as np
for f in ["chapman_shaoxing", "cpsc2018", "cpsc_extra", "georgia", "ningbo", "ptbxl"]:
    Z = [np.load(f"/home/claude/ex/boot_{f}.npz")] + [np.load(f"/home/claude/ex/boot_{f}_s{s}.npz") for s in (123, 2026)]
    for z in Z[1:]:
        assert np.array_equal(z["class_index"], Z[0]["class_index"]) and int(z["npat"]) == int(Z[0]["npat"]) and z["V"].shape == Z[0]["V"].shape
        # prevalence column (subset 0) depends only on the resample, so it must be identical across seeds if resamples are paired
        assert np.allclose(z["V"][:, :, 0], Z[0]["V"][:, :, 0]), f"resamples not paired in {f}"
    V = np.mean([z["V"] for z in Z], 0)
    np.savez_compressed(f"/home/claude/ex3/boot_{f}.npz", V=V, class_index=Z[0]["class_index"], npat=Z[0]["npat"], n=Z[0]["n"])
    print(f, V.shape, "paired OK")
