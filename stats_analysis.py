"""
Subject-level statistics (unit of analysis = subject, n = 6) for results/<exp>/metrics.csv.

  python stats_analysis.py --exp sd
  python stats_analysis.py --exp loso

Steps
1. Average over seeds -> one value per (input, model, test subject).
2. Summary per model: mean, SD, bootstrap 95% CI (10,000 resamples over subjects).
3. Friedman test across models (paired by subject) + Kendall's W, followed by the
   Nemenyi post-hoc test (adjusted for all model pairs) and its critical difference.
4. Pairwise mean differences with bootstrap 95% CI and matched-pairs rank-biserial
   correlation; exact Wilcoxon signed-rank p-values, uncorrected and Holm-corrected.
Note: with n = 6 the smallest attainable two-sided Wilcoxon p is 0.031, so Holm-corrected
comparisons cannot reach significance. Read the CIs, and do not interpret
"not significant" as "equivalent".
"""
import argparse
import itertools
import os

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

METRICS = ["r2", "rmse", "cc"]
RNG = np.random.default_rng(2026)


def boot_ci(x, n=10000):
    x = np.asarray(x, float)
    m = RNG.choice(x, (n, len(x)), replace=True).mean(1)
    return np.percentile(m, [2.5, 97.5])


def rank_biserial(d):
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def nemenyi(wide, higher_is_better=True):
    """Mean ranks, critical difference (alpha 0.05) and adjusted p-values for all model pairs."""
    n, k = wide.shape
    ranks = wide.rank(axis=1, ascending=not higher_is_better).mean()
    se = np.sqrt(k * (k + 1) / (6 * n))
    cd = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * se
    rows = [dict(model_a=a, model_b=b, rank_a=ranks[a], rank_b=ranks[b], cd_0_05=cd,
                 p_nemenyi=float(stats.studentized_range.sf(abs(ranks[a] - ranks[b]) / se * np.sqrt(2), k, np.inf)))
            for a, b in itertools.combinations(wide.columns, 2)]
    return rows


def main(exp, res_dir):
    df = pd.read_csv(os.path.join(res_dir, exp, "metrics.csv"))
    per_subj = df.groupby(["input", "model", "test_subject"])[METRICS].mean().reset_index()
    seed_sd = df.groupby(["input", "model", "test_subject"])[METRICS].std().reset_index()
    out = os.path.join(res_dir, exp, "stats")
    os.makedirs(out, exist_ok=True)
    per_subj.to_csv(os.path.join(out, "per_subject.csv"), index=False)
    seed_sd.to_csv(os.path.join(out, "seed_sd.csv"), index=False)

    summ, omni, pairs, nem = [], [], [], []
    for inp, g in per_subj.groupby("input"):
        for met in METRICS:
            wide = g.pivot(index="test_subject", columns="model", values=met).dropna(axis=1)
            for mdl in wide:
                lo, hi = boot_ci(wide[mdl])
                summ.append(dict(input=inp, metric=met, model=mdl, mean=wide[mdl].mean(),
                                 sd=wide[mdl].std(ddof=1), ci_low=lo, ci_high=hi, n=len(wide)))
            if wide.shape[1] >= 3:
                chi2, p = stats.friedmanchisquare(*[wide[c] for c in wide])
                k, n = wide.shape[1], wide.shape[0]
                omni.append(dict(input=inp, metric=met, test="Friedman", chi2=chi2, df=k - 1,
                                 p=p, kendall_w=chi2 / (n * (k - 1)), n_subjects=n, k_models=k))
                nem += [dict(input=inp, metric=met, **r) for r in nemenyi(wide, met != "rmse")]
            rows = []
            for a, b in itertools.combinations(wide.columns, 2):
                d = (wide[a] - wide[b]).to_numpy()
                p = stats.wilcoxon(wide[a], wide[b], method="exact").pvalue if np.any(d != 0) else 1.0
                lo, hi = boot_ci(d)
                rows.append(dict(input=inp, metric=met, model_a=a, model_b=b, mean_diff=d.mean(),
                                 diff_ci_low=lo, diff_ci_high=hi, p=p, r_rb=rank_biserial(d)))
            if rows:
                adj = multipletests([r["p"] for r in rows], method="holm")[1]
                for r, pa in zip(rows, adj):
                    r["p_holm"] = pa
                pairs += rows

    pd.DataFrame(summ).to_csv(os.path.join(out, "summary_ci.csv"), index=False)
    pd.DataFrame(omni).to_csv(os.path.join(out, "friedman.csv"), index=False)
    pd.DataFrame(nem).to_csv(os.path.join(out, "nemenyi.csv"), index=False)
    pd.DataFrame(pairs).to_csv(os.path.join(out, "pairwise_wilcoxon_holm.csv"), index=False)
    print(pd.DataFrame(summ).query("metric == 'r2'").round(3).to_string(index=False))
    print(pd.DataFrame(omni).round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="sd")
    ap.add_argument("--res-dir", default="results")
    a = ap.parse_args()
    main(a.exp, a.res_dir)
