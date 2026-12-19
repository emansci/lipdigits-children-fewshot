"""Statistics for the label controls and the same-camera control (NEW file; does not touch results/ of the paper).
Reads  <root>/results_controls/results_long.csv, <root>/results_controls_seed1/..., <root>/results_controls_seed2/...
(written by lipdigits_label_controls.py with SEED_RUN = 0, 1, 2) and writes <root>/tables_controls/*.csv.
Same conventions as paper2_stats_3seeds.py: child score = mean over draws, then over seeds; unit = child (n = 31);
percentile bootstrap (10,000 resamples) of the mean difference; two-sided Wilcoxon signed-rank test; Holm within each family.
Run:  python paper2_controls_stats.py [root]      (needs numpy, pandas, scipy)
"""
import os, sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon
ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
DIRS = {0: "results_controls", 1: "results_controls_seed1", 2: "results_controls_seed2"}
if len(sys.argv) > 2: DIRS = {int(a.split("=")[0]): a.split("=")[1] for a in sys.argv[2:]}   # e.g. 0=results_controls_synth
D = []
for s, d in DIRS.items():
    p = os.path.join(ROOT, d, "results_long.csv")
    if os.path.exists(p): x = pd.read_csv(p); x["seed"] = s; D.append(x)
    else: print("missing:", p)
D = pd.concat(D); seeds = sorted(D.seed.unique()); print("seeds used:", seeds, "| children:", D.child.nunique())
OUTD = os.path.join(ROOT, "tables_controls"); os.makedirs(OUTD, exist_ok=True)
cs = D.groupby(["seed", "cond", "k", "method", "child"]).acc.mean().reset_index()
# ---- table of means (over children) per seed, then mean and SD over seeds
cm = cs.groupby(["cond", "k", "method", "seed"]).acc.mean().unstack("seed") * 100
T = pd.DataFrame({"mean": cm.mean(axis=1), "sd_over_seeds": cm.std(axis=1, ddof=1) if len(seeds) > 1 else np.nan}).reset_index()
T.to_csv(os.path.join(OUTD, "controls_mean_sd.csv"), index=False)
print(T[T.cond == "both>both"].pivot(index="method", columns="k", values="mean").round(1).to_string())
C = cs.groupby(["cond", "k", "method", "child"]).acc.mean().mul(100)          # child score, mean over seeds
rng = np.random.default_rng(0)
# methods that use batch-normalisation parameters (bn, bn_ent) were run on the first 10 draws only (DRAWS_BN = 10): any contrast that
# involves one of them is computed on those 10 draws for both methods, so that the two scores come from the same support clips
cs10 = D[D.draw < 10].groupby(["seed", "cond", "k", "method", "child"]).acc.mean().reset_index()
C10 = cs10.groupby(["cond", "k", "method", "child"]).acc.mean().mul(100)
def get(cond, k, m, tab=None): return (C if tab is None else tab).loc[cond, k, m]
def comp(label, cond, k, a, b, a2=None, b2=None):
    """difference a - b; if a2, b2 given: (a - b) - (a2 - b2), both with the same cond and k"""
    tab = C10 if any(x is not None and "bn" in x for x in (a, b, a2, b2)) else None
    d = get(cond, k, a, tab) - get(cond, k, b, tab)
    if a2 is not None: d = d - (get(cond, k, a2, tab) - get(cond, k, b2, tab))
    d = d.dropna().values
    try: p = wilcoxon(d).pvalue
    except Exception: p = 1.0
    bs = np.percentile([rng.choice(d, len(d)).mean() for _ in range(10000)], [2.5, 97.5])
    return dict(contrast=label, cond=cond, k=k, diff=d.mean(), lo=bs[0], hi=bs[1], p=p, n=len(d), n_pos=int((d > 0).sum()), n_neg=int((d < 0).sum()))
def holm(p):
    p = np.array(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o): run = max(run, (m - i) * p[j]); adj[j] = min(1, run)
    return adj
fam = {}
B = "both>both"; K = tuple(k for k in (1, 2, 3) if k in set(cs.k))      # k values present in the results (all three in the real run)
fam["F1 labels, same algorithm"] = [comp("lora - lora_ent", B, k, "lora", "lora_ent") for k in K] + [comp("bn - bn_ent", B, k, "bn", "bn_ent") for k in K]
fam["F2 no-label methods against base"] = [comp(f"{m} - base", B, k, m, "base") for m in ("support_norm", "lora_ent", "bn_ent") for k in K]
fam["F3 no-label adaptation against recentring"] = [comp(f"{m} - support_norm", B, k, m, "support_norm") for m in ("lora_ent", "bn_ent") for k in K]
fam["F4 balanced against random support"] = ([comp("support_norm_rand - base_r", B, k, "support_norm_rand", "base_r") for k in K] +
        [comp("(support_norm - base) - (support_norm_rand - base_r)", B, k, "support_norm", "base", "support_norm_rand", "base_r") for k in K])
fam["F5 single-camera adaptation against base"] = [comp(f"{m} - base", c, k, m, "base") for c in ("front>front", "side>side", "front>side", "side>front")
                                                    for m in ("proto", "head", "lora") for k in K]
rows = []
for name, L in fam.items():
    df = pd.DataFrame(L); df["family"] = name; df["p_holm"] = holm(df.p.values); rows.append(df)
R = pd.concat(rows, ignore_index=True)[["family", "contrast", "cond", "k", "diff", "lo", "hi", "p", "p_holm", "n", "n_pos", "n_neg"]]
R.to_csv(os.path.join(OUTD, "controls_paired.csv"), index=False)
pd.set_option("display.width", 200); print(R.round(4).to_string())
