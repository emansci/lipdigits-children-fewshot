"""Statistics for E4: do the labels add anything beyond recentring? (NEW file; nothing in results/ of the paper is touched.)
Reads, for each seed, <root>/results_controls_e4[_seedN]/results_long.csv (lora_norm, bn_norm, written by lipdigits_label_controls_e4.py)
and <root>/results_controls[_seedN]/results_long.csv (lora, bn, support_norm, base, written by lipdigits_label_controls.py), pairs them
by (seed, child, k, draw) and writes <root>/tables_controls/e4_paired.csv.
Conventions as in paper2_controls_stats.py: child score = mean over draws, then over seeds; unit = child (n = 31); percentile bootstrap
(10,000 resamples) of the mean difference; two-sided Wilcoxon signed-rank test; Holm within each family. bn and bn_norm were run on the
first 10 draws only, so every contrast with one of them is computed on those 10 draws for both methods.
Run:  python paper2_e4_stats.py [root]      (needs numpy, pandas, scipy)
"""
import os, sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon
ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
DIRS = {0: ("results_controls", "results_controls_e4"), 1: ("results_controls_seed1", "results_controls_e4_seed1"),
        2: ("results_controls_seed2", "results_controls_e4_seed2")}
if len(sys.argv) > 2: DIRS = {int(a.split("=")[0]): tuple(a.split("=")[1].split(":")) for a in sys.argv[2:]}   # e.g. 0=results_controls_synth:results_controls_e4_synth
D = []
for s, (d1, d4) in DIRS.items():
    p1, p4 = (os.path.join(ROOT, d, "results_long.csv") for d in (d1, d4))
    if not (os.path.exists(p1) and os.path.exists(p4)): print("missing:", p1, "or", p4); continue
    a = pd.read_csv(p1); a = a[(a.cond == "both>both") & a.method.isin(["base", "support_norm", "lora", "bn"])]
    b = pd.read_csv(p4); b = b[b.cond == "both>both"]
    chk = b[b.method.isin(["base", "support_norm"])].merge(a, on=["child", "k", "draw", "method"], suffixes=("_e4", ""))
    print(f"seed {s}: base and support_norm of the two runs, max |difference| = {(chk.acc_e4 - chk.acc).abs().max() * 100:.4f} points (n = {len(chk)})")
    x = pd.concat([a, b[b.method.isin(["lora_norm", "bn_norm"])]]); x["seed"] = s; D.append(x)
D = pd.concat(D); seeds = sorted(D.seed.unique()); print("seeds used:", seeds, "| children:", D.child.nunique())
OUTD = os.path.join(ROOT, "tables_controls"); os.makedirs(OUTD, exist_ok=True)
def score(sub):
    cs = sub.groupby(["seed", "k", "method", "child"]).acc.mean().reset_index()
    return cs.groupby(["k", "method", "child"]).acc.mean().mul(100)
C, C10 = score(D), score(D[D.draw < 10])
cm = D.groupby(["k", "method", "seed", "child"]).acc.mean().groupby(["k", "method", "seed"]).mean().unstack("seed") * 100
T = pd.DataFrame({"mean": cm.mean(axis=1), "sd_over_seeds": cm.std(axis=1, ddof=1) if len(seeds) > 1 else np.nan}).reset_index()
T.to_csv(os.path.join(OUTD, "e4_mean_sd.csv"), index=False); print(T.pivot(index="method", columns="k", values="mean").round(1).to_string())
rng = np.random.default_rng(0)
def comp(label, k, a, b):
    tab = C10 if any("bn" in x for x in (a, b)) else C
    d = (tab.loc[k, a] - tab.loc[k, b]).dropna().values
    try: p = wilcoxon(d).pvalue
    except Exception: p = 1.0
    bs = np.percentile([rng.choice(d, len(d)).mean() for _ in range(10000)], [2.5, 97.5])
    return dict(contrast=label, k=k, diff=d.mean(), lo=bs[0], hi=bs[1], p=p, n=len(d), n_pos=int((d > 0).sum()), n_neg=int((d < 0).sum()))
def holm(p):
    p = np.array(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o): run = max(run, (m - i) * p[j]); adj[j] = min(1, run)
    return adj
K = tuple(k for k in (1, 2, 3) if k in set(D.k))
fam = {"G1 labelled training on top of recentring": [comp(f"{m} - support_norm", k, m, "support_norm") for m in ("lora_norm", "bn_norm") for k in K],
       "G2 recentring added to labelled adaptation": [comp(f"{m}_norm - {m}", k, f"{m}_norm", m) for m in ("lora", "bn") for k in K],
       "G3 reference: labelled adaptation against recentring": [comp(f"{m} - support_norm", k, m, "support_norm") for m in ("lora", "bn") for k in K]}
out = []
for name, L in fam.items():
    df = pd.DataFrame(L); df["family"] = name; df["p_holm"] = holm(df.p.values); out.append(df)
R = pd.concat(out, ignore_index=True)[["family", "contrast", "k", "diff", "lo", "hi", "p", "p_holm", "n", "n_pos", "n_neg"]]
R.to_csv(os.path.join(OUTD, "e4_paired.csv"), index=False)
pd.set_option("display.width", 200); print(R.round(4).to_string())
