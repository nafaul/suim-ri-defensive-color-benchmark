"""Reproduce dataset-level, seed-level, and per-image statistical results from CSV logs."""

import os
import numpy as np
import pandas as pd
from scipy.stats import t as t_dist, ttest_rel, wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_CSV = os.path.join(ROOT, "results", "results.csv")
PER_IMAGE_DIR = os.path.join(ROOT, "results", "per_image")
CROSS_EVAL_PER_SEED_CSV = os.path.join(ROOT, "results", "report_assets", "cross_eval_per_seed.csv")


def holm_adjust(pvals):
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        prev = max(prev, val)
        adj[idx] = prev
    return adj


def bootstrap_ci(diff, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def main():
    df = pd.read_csv(RESULTS_CSV).drop_duplicates("tag", keep="last")
    seeds5 = [42, 43, 44, 45, 46]
    core_vars = ["raw", "clahe", "def_a050", "defensive"]

    r5 = df[(df["arch"] == "Unet") & (df["loss"] == "BCE") & (df["variant"].isin(core_vars)) & (df["seed"].isin(seeds5))]
    print("=== 5-Seed Core BCE Summary (Mean +- SD, ddof=1) ===")
    summary = r5.groupby("variant")[["val_IoU", "test_IoU", "test_Dice", "test_Precision", "test_Recall", "test_BF1"]].agg(["mean", "std", "count"])
    print(summary.round(4).to_string())

    print("\n=== Seed-Level Paired Tests vs Raw (n=5 seeds, df=4) ===")
    raw_s = r5[r5["variant"] == "raw"].sort_values("seed")
    for var in ["defensive", "def_a050", "clahe"]:
        sub = r5[r5["variant"] == var].sort_values("seed")
        for metric in ["test_IoU", "test_BF1"]:
            diff = sub[metric].to_numpy() - raw_s[metric].to_numpy()
            t_res = ttest_rel(sub[metric], raw_s[metric])
            w_res = wilcoxon(sub[metric], raw_s[metric])
            se = diff.std(ddof=1) / np.sqrt(len(diff))
            ci_lo, ci_hi = t_dist.interval(0.95, df=len(diff) - 1, loc=diff.mean(), scale=se)
            print(
                f"{var:10s} | {metric:8s} | mean_diff={diff.mean():+.4f} "
                f"(95% CI [{ci_lo:+.4f}, {ci_hi:+.4f}]) | "
                f"t={t_res.statistic:+.4f} (p={t_res.pvalue:.4f}) | exact_W_p={w_res.pvalue:.4f}"
            )

    print("\n=== Per-Image Paired Wilcoxon Tests (5-Seed Averaged Predictions, Holm-Corrected) ===")
    for metric in ["iou", "bf1"]:
        raw_df = pd.concat([pd.read_csv(os.path.join(PER_IMAGE_DIR, f"Unet_raw_BCE_s{s}.csv"))[metric] for s in seeds5], axis=1).mean(axis=1)
        rows = []
        for var in ["defensive", "def_a050", "clahe"]:
            v_df = pd.concat([pd.read_csv(os.path.join(PER_IMAGE_DIR, f"Unet_{var}_BCE_s{s}.csv"))[metric] for s in seeds5], axis=1).mean(axis=1)
            valid = (~raw_df.isna()) & (~v_df.isna())
            diff = (v_df[valid] - raw_df[valid]).to_numpy()
            res = wilcoxon(diff)
            lo, hi = bootstrap_ci(diff)
            rows.append({"metric": metric, "variant": var, "n": int(valid.sum()), "mean_diff": diff.mean(), "ci95_lo": lo, "ci95_hi": hi, "p_raw": res.pvalue})
        out = pd.DataFrame(rows)
        out["p_holm"] = holm_adjust(out["p_raw"].to_numpy())
        print(out.round(4).to_string(index=False))

    if os.path.exists(CROSS_EVAL_PER_SEED_CSV):
        ce = pd.read_csv(CROSS_EVAL_PER_SEED_CSV)
        order = ["raw", "clahe", "grayworld", "defensive"]
        print("\n=== Cross-Variant Transfer Matrix (All Seeds: 5s raw/clahe/defensive, 3s grayworld) ===")
        mat_all = ce.pivot_table(index="latih", columns="uji", values="IoU", aggfunc="mean").loc[order, order]
        print(mat_all.round(4).to_string())
        print("\n=== Cross-Variant Transfer Matrix (Matched 3 Seeds: 42-44) ===")
        mat_3s = ce[ce["seed"].isin([42, 43, 44])].pivot_table(index="latih", columns="uji", values="IoU", aggfunc="mean").loc[order, order]
        print(mat_3s.round(4).to_string())


if __name__ == "__main__":
    main()
