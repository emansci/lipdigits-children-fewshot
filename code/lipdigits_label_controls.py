# %% [markdown]
# # Paper 2, label controls and same-camera control (NEW file; the original scripts and results are not modified)
# Purpose: separate the effect of the labels from the effect of the adaptation algorithm, and add the missing
# same-camera control of the cross-camera check. It uses the same data, folds, model, seeds, hyper-parameter grids and
# support draws as `lipdigits_fewshot_seeds.py`.
#
# New methods (all evaluated on the same support and query clips as the original methods):
#   lora_ent        same LoRA parameters, steps and optimiser as `lora`, but trained to minimise the entropy of the
#                   predictions on the support clips (no labels)  -> `lora` minus `lora_ent` = effect of the labels
#   bn_ent          same for the batch-normalisation parameters (Tent-style) -> `bn` minus `bn_ent`
#   support_norm_rand  recentring with the mean of the SAME NUMBER of clips chosen at random from the child's clips (not
#                   balanced by digit, no labels); the query is all other clips; `base_r` is the unadapted model on that query
#   same-camera     conditions front>front and side>side (adapt and test on one camera), same draws as front>side, side>front
# The original methods lora, bn, support_norm and base are run again so that every comparison is paired inside this run,
# and the reproduction of the published values is printed as a check.
#
# Inputs (read only): the data file, and, if present, the checkpoints `ckpt_fold{f}.pt` of the original run
# (folder `results_fewshot` for SEED_RUN = 0, `results_fewshot_seed1`, `results_fewshot_seed2`). Without a checkpoint
# the model of that fold is retrained with the same seed (results then differ slightly from the paper; this is flagged).
# Outputs: a NEW folder `results_controls` (+ `_seed1`, `_seed2`). Run for SEED_RUN = 0, 1, 2, then `paper2_controls_stats.py`.
# Colab: GPU runtime (T4), upload nothing else. `QUICK = True` is a 5-minute smoke test, `SYNTH = True` needs no data.

# %%
QUICK = False          # True: tiny smoke test (2 epochs, 1 fold, 2 draws). False: full experiment.
SYNTH = False          # True: random fake data, only to test the code path (no Drive needed).
SEED_RUN = 0           # which original run to build on: 0, 1 or 2 (seed of the paper). Each writes to its own new folder.

# %%
import os, sys, json, math, time, copy, zipfile, warnings, platform
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, friedmanchisquare, spearmanr
from sklearn.model_selection import StratifiedGroupKFold
warnings.filterwarnings("ignore")

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("torch", torch.__version__, "| device", dev, "| python", platform.python_version())
torch.backends.cudnn.benchmark = True

CFG = dict(
    SEED=SEED_RUN, CROP=56, EPOCHS=40, BS=64, LR=2e-3, WD=0.05, WARM=3, WIDTH=32, D=128, E=128, VAL_FRAC=0.15,
    KS=(1, 2, 3), DRAWS=20, DRAWS_BN=10, XV_DRAWS=10, TUNE_K=2, TUNE_DRAWS=3,
    STEPS=dict(head=30, lora=30, bn=10), LORA_R=4, L2SP=0.1, FOLDS=(0, 1, 2, 3, 4),
)
if QUICK:
    CFG.update(EPOCHS=2, DRAWS=2, DRAWS_BN=1, XV_DRAWS=1, TUNE_DRAWS=1, FOLDS=(0,), KS=(1, 2))
GRID = dict(proto=("tau", [0.5, 1, 2, 4, 8]), head=("lr", [0.003, 0.01, 0.03, 0.1]),
            lora=("lr", [0.001, 0.003, 0.01]), bn=("lr", [0.0003, 0.001, 0.003]),
            lora_ent=("lr", [0.001, 0.003, 0.01]), bn_ent=("lr", [0.0003, 0.001, 0.003]))
METHODS = ["support_norm", "lora", "bn", "lora_ent", "bn_ent"]
print(json.dumps({k: v for k, v in CFG.items()}, default=str))

# %% [markdown]
# ## Stage A: data, folds, audit

# %%
def find_data():
    cands = ["/content/lipdigits_crops_v3.npz", "/content/drive/MyDrive/lipdigits/lipdigits_crops_v3.npz",
             "/content/drive/MyDrive/lipdigits_crops_v3.npz", "lipdigits_crops_v3.npz"]
    for c in cands:
        if os.path.exists(c): return c
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        for c in cands:
            if os.path.exists(c): return c
        from google.colab import files
        print("Not found on Drive; choose lipdigits_crops_v3.npz"); files.upload()
        return "lipdigits_crops_v3.npz"
    except ImportError:
        raise FileNotFoundError("lipdigits_crops_v3.npz not found")

def make_synth(n_children=12, per=60, T=24, S=64, seed=0):
    r = np.random.default_rng(seed); rows = []
    X = np.zeros((n_children * per, 2, T, S, S), np.uint8); ch, dg = [], []
    yy, xx = np.mgrid[:S, :S]
    for c in range(n_children):
        sc = 0.7 + 0.6 * r.random()
        for i in range(per):
            d = i % 10; t = np.linspace(0, 1, T)[:, None, None]
            op = (0.3 + 0.5 * np.abs(np.sin(np.pi * (d + 1) * t / 3))) * sc
            for v in range(2):
                img = np.exp(-(((xx - 32) / 20.) ** 2 + ((yy - 32) / (3 + 14 * op * (1 + 0.1 * v))) ** 2))
                X[c * per + i, v] = np.clip(255 * img + 12 * r.standard_normal((T, S, S)), 0, 255)
            ch.append(f"C{c + 1:02d}"); dg.append(d)
    N = len(dg)
    return dict(X=X, sample_id=np.array([f"{c}_s{i}" for i, c in enumerate(ch)]), child=np.array(ch), digit=np.array(dg),
                batch=np.ones(N, int), fold=-np.ones(N, int), age=np.array([5 + int(c[1:]) % 7 for c in ch], float),
                gender=np.array(["female"] * N))

if SYNTH:
    Z = make_synth(); DRIVE = None
else:
    path = find_data(); print("data:", path); Z = {k: v for k, v in np.load(path, allow_pickle=False).items()}
X, child, digit, age = Z["X"], Z["child"], Z["digit"].astype(int), Z["age"]
N, _, T, S, _ = X.shape
fold = Z["fold"].copy()
if (fold < 0).any():
    for k, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(np.zeros(N), digit, child)):
        fold[te] = k
if SYNTH: fold = np.array([int(c[1:]) % 5 for c in child])
ROOT = "results_fewshot"
try:
    if os.path.exists("/content/drive/MyDrive"): ROOT = "/content/drive/MyDrive/lipdigits"
except Exception: pass
SUF = f"_seed{SEED_RUN}" if SEED_RUN != 0 else ""
ORIG_OUT = (ROOT + "/results_fewshot" if ROOT.endswith("lipdigits") else "results_fewshot") + SUF       # read only
OUT = (ROOT + "/results_controls" if ROOT.endswith("lipdigits") else "results_controls") + SUF           # new folder
if QUICK: OUT += "_quick"
if SYNTH: OUT = "results_controls_synth"; ORIG_OUT = "results_synth_orig"
assert OUT != ORIG_OUT
os.makedirs(OUT, exist_ok=True)
children = sorted(set(child)); print("OUT:", OUT)
print("samples", N, "| children", len(children), "| clip", X.shape[1:], "| folds sizes", np.bincount(fold).tolist())
audit = pd.DataFrame(dict(child=child, digit=digit, fold=fold)).groupby("child").agg(n=("digit", "size"), fold=("fold", "first"),
        digits_present=("digit", "nunique"), min_per_digit=("digit", lambda s: s.value_counts().min()))
print(audit.describe().loc[["min", "mean", "max"]].round(1)); print("children with fewer than 4 samples for some digit:",
      audit.index[audit.min_per_digit < 4].tolist())
assert all(len(set(fold[child == c])) == 1 for c in children), "a child appears in more than one fold"
Xg = torch.from_numpy(X).to(dev)                    # uint8, GPU resident
yg_all = torch.from_numpy(digit).to(dev)

# %% [markdown]
# ## Stage B: model (small 3D-CNN stem + residual blocks + TCN, two cameras, cosine classifier)

# %%
class LoRALinear(nn.Linear):
    def __init__(s, i, o, r=4, alpha=8):
        super().__init__(i, o); s.sc = alpha / r; s.on = False
        s.A = nn.Parameter(torch.randn(r, i) * 0.01); s.B = nn.Parameter(torch.zeros(o, r))
    def forward(s, x):
        y = super().forward(x)
        return y + (x @ s.A.T) @ s.B.T * s.sc if s.on else y
    def lora_reset(s):
        s.A.data.normal_(0, 0.01); s.B.data.zero_()

class Res(nn.Module):
    def __init__(s, i, o, stride):
        super().__init__()
        s.c1 = nn.Conv2d(i, o, 3, stride, 1, bias=False); s.b1 = nn.BatchNorm2d(o)
        s.c2 = nn.Conv2d(o, o, 3, 1, 1, bias=False); s.b2 = nn.BatchNorm2d(o)
        s.sc = None if (i == o and stride == 1) else nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))
    def forward(s, x):
        y = F.relu(s.b1(s.c1(x))); y = s.b2(s.c2(y))
        return F.relu(y + (x if s.sc is None else s.sc(x)))

class ViewEnc(nn.Module):
    def __init__(s, W, D):
        super().__init__()
        s.stem = nn.Sequential(nn.Conv3d(1, W, (3, 5, 5), (1, 2, 2), (1, 2, 2), bias=False), nn.BatchNorm3d(W), nn.ReLU())
        s.res = nn.Sequential(Res(W, W, 1), Res(W, 2 * W, 2), Res(2 * W, 4 * W, 2))
        s.tcn = nn.Sequential(nn.Conv1d(4 * W, D, 5, padding=2, bias=False), nn.BatchNorm1d(D), nn.ReLU(),
                              nn.Conv1d(D, D, 5, padding=2, bias=False), nn.BatchNorm1d(D), nn.ReLU())
    def forward(s, x):                                   # x (B, T, H, W)
        B, Tn = x.shape[:2]
        y = s.stem(x[:, None])                           # (B, W, T, H/2, W/2)
        y = y.transpose(1, 2).reshape(B * Tn, y.shape[1], y.shape[3], y.shape[4])
        y = s.res(y).mean((2, 3)).reshape(B, Tn, -1).transpose(1, 2)
        y = s.tcn(y)
        return torch.cat([y.mean(2), y.amax(2)], 1)      # (B, 2D)

class Net(nn.Module):
    def __init__(s, W=32, D=128, E=128, ncls=10, r=4):
        super().__init__()
        s.enc = nn.ModuleList([ViewEnc(W, D), ViewEnc(W, D)])
        s.fuse = LoRALinear(4 * D, E, r); s.bn = nn.BatchNorm1d(E); s.drop = nn.Dropout(0.3); s.proj = LoRALinear(E, E, r)
        s.W = nn.Parameter(torch.randn(ncls, E) * 0.1); s.scale = 16.0
    def encode(s, x, vm=None):                           # x (B, 2, T, C, C) -> (B, 2, 2D)
        h = torch.stack([s.enc[0](x[:, 0]), s.enc[1](x[:, 1])], 1)
        return h if vm is None else h * vm[:, :, None]
    def embed(s, h):
        z = s.drop(F.relu(s.bn(s.fuse(h.flatten(1)))))
        return z + s.proj(z)
    def logits(s, e, Wc=None):
        Wc = s.W if Wc is None else Wc
        return s.scale * F.normalize(e.float(), dim=1) @ F.normalize(Wc, dim=1).T

def cos_logits(model, e, Wc): return model.logits(e, Wc)
print("parameters: %.2fM" % (sum(p.numel() for n, p in Net(CFG["WIDTH"], CFG["D"], CFG["E"]).named_parameters() if not n.endswith((".A", ".B"))) / 1e6))

# %%
CROP = CFG["CROP"]
def standardize(x):                                      # per clip, per camera
    m = x.mean((2, 3, 4), keepdim=True); s = x.std((2, 3, 4), keepdim=True)
    return (x - m) / (s + 1e-4)

def augment(x):                                          # x (B, 2, T, S, S) in [0,1]
    B, V, Tn, H, W = x.shape; n = B * V
    xv = x.reshape(n, Tn, H, W)
    ang = (torch.rand(n, device=dev) * 2 - 1) * math.radians(8); sc = 1 + (torch.rand(n, device=dev) * 2 - 1) * 0.1
    tx = (torch.rand(n, device=dev) * 2 - 1) * 0.1; ty = (torch.rand(n, device=dev) * 2 - 1) * 0.1
    th = torch.stack([torch.stack([torch.cos(ang) / sc, -torch.sin(ang) / sc, tx], 1),
                      torch.stack([torch.sin(ang) / sc, torch.cos(ang) / sc, ty], 1)], 1)
    xv = F.grid_sample(xv, F.affine_grid(th, xv.shape, align_corners=False), padding_mode="border", align_corners=False)
    x = xv.reshape(B, V, Tn, H, W)
    g = 0.7 + 0.7 * torch.rand(B, V, 1, 1, 1, device=dev)
    x = x.clamp(1e-4, 1) ** g
    s = 1 + (torch.rand(B, 1, device=dev) * 2 - 1) * 0.1; d = (torch.rand(B, 1, device=dev) * 2 - 1) * 2
    idx = ((torch.arange(Tn, device=dev)[None] - (Tn - 1) / 2) * s + (Tn - 1) / 2 + d).round().long().clamp(0, Tn - 1)
    x = x[torch.arange(B, device=dev)[:, None], :, idx].permute(0, 2, 1, 3, 4)
    return x

def prep(idx, train):
    x = Xg[torch.as_tensor(idx, device=dev)].float() / 255.
    if train: x = augment(x)
    o = (S - CROP) // 2
    x = x[..., o:o + CROP, o:o + CROP]
    x = standardize(x)
    return x + 0.05 * torch.randn_like(x) if train else x

def amp(): return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(dev.type == "cuda"))

@torch.no_grad()
def get_h(model, idx, bs=96):
    model.eval(); out = []
    for i in range(0, len(idx), bs):
        with amp(): out.append(model.encode(prep(idx[i:i + bs], False)).float())
    return torch.cat(out)

@torch.no_grad()
def acc_of(model, h, y, vm=None):
    vm = torch.ones(2, device=dev) if vm is None else vm
    e = model.embed(h * vm.view(1, 2, 1)); return (model.logits(e).argmax(1) == y).float().mean().item()

def train_fold(tr_idx, va_idx, seed, log):
    torch.manual_seed(seed); np.random.seed(seed); rng = np.random.default_rng(seed)
    model = Net(CFG["WIDTH"], CFG["D"], CFG["E"], r=CFG["LORA_R"]).to(dev)
    base_params = [p for n, p in model.named_parameters() if not n.endswith((".A", ".B"))]
    opt = torch.optim.AdamW(base_params, lr=CFG["LR"], weight_decay=CFG["WD"])
    spe = len(tr_idx) // CFG["BS"]; total = CFG["EPOCHS"] * spe; warm = CFG["WARM"] * spe
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: (t + 1) / warm if t < warm else 0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))
    best = (-1, 9e9, None); yv = yg_all[torch.as_tensor(va_idx, device=dev)]
    for ep in range(CFG["EPOCHS"]):
        model.train(); perm = rng.permutation(tr_idx); tl = 0
        for i in range(spe):
            b = perm[i * CFG["BS"]:(i + 1) * CFG["BS"]]
            x = prep(b, True); y = yg_all[torch.as_tensor(b, device=dev)]
            r = torch.rand(len(b), device=dev); vm = torch.ones(len(b), 2, device=dev)
            vm[:, 0] = (r >= 0.1).float(); vm[:, 1] = ((r < 0.1) | (r >= 0.2)).float()
            with amp(): e = model.embed(model.encode(x, vm))
            loss = F.cross_entropy(model.logits(e), y, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); tl += loss.item()
        hv = get_h(model, va_idx); model.eval()
        with torch.no_grad():
            a = acc_of(model, hv, yv); vl = F.cross_entropy(model.logits(model.embed(hv)), yv).item()
        if a > best[0] or (a == best[0] and vl < best[1]): best = (a, vl, copy.deepcopy(model.state_dict()))
        if ep % 5 == 0 or ep == CFG["EPOCHS"] - 1: log(f"  epoch {ep + 1:02d}/{CFG['EPOCHS']} train loss {tl / spe:.3f} | val acc {a * 100:.1f} | best {best[0] * 100:.1f}")
    model.load_state_dict(best[2]); model.eval()
    for p in model.parameters(): p.requires_grad_(False)
    return model, best[0]

# %% [markdown]
# ## Stage C: adaptation methods
# All methods see only the *k* labelled support clips per digit of the held-out child and are evaluated on that child's remaining clips.

# %%
class Ctx:
    """Everything about one child under one trained model."""
    def __init__(s, model, idx, mu_train):
        s.model, s.idx, s.mu_train = model, np.asarray(idx), mu_train
        s.y = yg_all[torch.as_tensor(s.idx, device=dev)]
        s.h = get_h(model, s.idx)
        with torch.no_grad(): s.mu_child = model.embed(s.h).mean(0)
        s.W0 = F.normalize(model.W.detach(), dim=1); s._x = None
    @property
    def x(s):
        if s._x is None: s._x = prep(s.idx, False)
        return s._x

def sample_support(y_np, k, rng):
    sup = []
    for d in range(10):
        ii = np.where(y_np == d)[0]
        m = min(k, len(ii) - 1)
        if m > 0: sup += rng.choice(ii, m, replace=False).tolist()
    sup = np.array(sorted(sup)); tst = np.setdiff1d(np.arange(len(y_np)), sup)
    return sup, tst

def ce_cos(model, e, y, W): return F.cross_entropy(model.logits(e, W), y)
def ent_cos(model, e, W):                                # mean entropy of the predictions: no labels needed
    lp = F.log_softmax(model.logits(e, W), dim=1); return -(lp.exp() * lp).sum(1).mean()

def run_methods(ctx, sup, tst, methods, hp, vm_s=None, vm_t=None):
    """Returns {method: predictions on tst}. hp: dict of chosen hyper-parameters."""
    model = ctx.model; model.eval(); one = torch.ones(2, device=dev)
    vm_s = one if vm_s is None else vm_s; vm_t = one if vm_t is None else vm_t
    ts, tt = torch.as_tensor(sup, device=dev), torch.as_tensor(tst, device=dev)
    ys, yt = ctx.y[ts], ctx.y[tt]; W0 = ctx.W0; out = {}
    with torch.no_grad():
        es = model.embed(ctx.h[ts] * vm_s.view(1, 2, 1)); et = model.embed(ctx.h[tt] * vm_t.view(1, 2, 1))
        if "base" in methods: out["base"] = model.logits(et, W0).argmax(1)
        if "unsup_norm" in methods: out["unsup_norm"] = model.logits(et - ctx.mu_child + ctx.mu_train, W0).argmax(1)
        if "support_norm" in methods and len(sup): out["support_norm"] = model.logits(et - es.mean(0) + ctx.mu_train, W0).argmax(1)
        if "proto" in methods and len(sup):
            en = F.normalize(es, dim=1); Wn = W0.clone(); tau = hp.get("proto", 2.0)
            for c in range(10):
                m = ys == c
                if m.any():
                    a = m.sum().item() / (m.sum().item() + tau)
                    Wn[c] = (1 - a) * W0[c] + a * F.normalize(en[m].mean(0), dim=0)
            out["proto"] = model.logits(et, Wn).argmax(1)
    if "head" in methods and len(sup):
        W = W0.clone().requires_grad_(True); opt = torch.optim.Adam([W], lr=hp.get("head", 0.01))
        for _ in range(CFG["STEPS"]["head"]):
            loss = ce_cos(model, es, ys, W) + CFG["L2SP"] * ((F.normalize(W, dim=1) - W0) ** 2).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): out["head"] = model.logits(et, W.detach()).argmax(1)
    if "lora" in methods and len(sup):
        mods = [model.fuse, model.proj]
        for m in mods: m.lora_reset(); m.on = True; m.A.requires_grad_(True); m.B.requires_grad_(True)
        opt = torch.optim.Adam([p for m in mods for p in (m.A, m.B)], lr=hp.get("lora", 0.003))
        hs = ctx.h[ts] * vm_s.view(1, 2, 1)
        for _ in range(CFG["STEPS"]["lora"]):
            loss = ce_cos(model, model.embed(hs), ys, W0); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): out["lora"] = model.logits(model.embed(ctx.h[tt] * vm_t.view(1, 2, 1)), W0).argmax(1)
        for m in mods: m.on = False; m.A.requires_grad_(False); m.B.requires_grad_(False)
    if "bn" in methods and len(sup):
        bns = [m for m in model.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))]
        ps = [p for m in bns for p in (m.weight, m.bias)]; back = [p.detach().clone() for p in ps]
        for p in ps: p.requires_grad_(True)
        opt = torch.optim.Adam(ps, lr=hp.get("bn", 0.001)); xs = ctx.x[ts]
        for _ in range(CFG["STEPS"]["bn"]):
            loss = ce_cos(model, model.embed(model.encode(xs, vm_s.expand(len(xs), 2))), ys, W0); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            xt = ctx.x[tt]; pr = []
            for i in range(0, len(xt), 64): pr.append(model.logits(model.embed(model.encode(xt[i:i + 64], vm_t.expand(len(xt[i:i + 64]), 2))), W0).argmax(1))
            out["bn"] = torch.cat(pr)
            for p, b in zip(ps, back): p.copy_(b)
        for p in ps: p.requires_grad_(False)
    if "lora_ent" in methods and len(sup):
        mods = [model.fuse, model.proj]
        for m in mods: m.lora_reset(); m.on = True; m.A.requires_grad_(True); m.B.requires_grad_(True)
        opt = torch.optim.Adam([p for m in mods for p in (m.A, m.B)], lr=hp.get("lora_ent", 0.003))
        hs = ctx.h[ts] * vm_s.view(1, 2, 1)
        for _ in range(CFG["STEPS"]["lora"]):
            loss = ent_cos(model, model.embed(hs), W0); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): out["lora_ent"] = model.logits(model.embed(ctx.h[tt] * vm_t.view(1, 2, 1)), W0).argmax(1)
        for m in mods: m.on = False; m.A.requires_grad_(False); m.B.requires_grad_(False)
    if "bn_ent" in methods and len(sup):
        bns = [m for m in model.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))]
        ps = [p for m in bns for p in (m.weight, m.bias)]; back = [p.detach().clone() for p in ps]
        for p in ps: p.requires_grad_(True)
        opt = torch.optim.Adam(ps, lr=hp.get("bn_ent", 0.001)); xs = ctx.x[ts]
        for _ in range(CFG["STEPS"]["bn"]):
            loss = ent_cos(model, model.embed(model.encode(xs, vm_s.expand(len(xs), 2))), W0); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            xt = ctx.x[tt]; pr = []
            for i in range(0, len(xt), 64): pr.append(model.logits(model.embed(model.encode(xt[i:i + 64], vm_t.expand(len(xt[i:i + 64]), 2))), W0).argmax(1))
            out["bn_ent"] = torch.cat(pr)
            for p, b in zip(ps, back): p.copy_(b)
        for p in ps: p.requires_grad_(False)
    return out, yt

def tune(val_ctxs, seed, log):
    """Pick one hyper-parameter per method on the validation children (same few-shot protocol, k = TUNE_K)."""
    hp = {"proto": 2.0, "head": 0.01, "lora": 0.003, "bn": 0.001, "lora_ent": 0.003, "bn_ent": 0.001}
    for m, (name, vals) in GRID.items():
        scores = []
        for v in vals:
            h2 = dict(hp); h2[m] = v; accs = []
            for ci, ctx in enumerate(val_ctxs):
                for dr in range(CFG["TUNE_DRAWS"]):
                    rng = np.random.default_rng([seed, 999, ci, dr])
                    sup, tst = sample_support(ctx.y.cpu().numpy(), CFG["TUNE_K"], rng)
                    pr, yt = run_methods(ctx, sup, tst, [m], h2); accs.append((pr[m] == yt).float().mean().item())
            scores.append(np.mean(accs))
        hp[m] = vals[int(np.argmax(scores))]; log(f"  tuned {m} {name}: " + ", ".join(f"{v}:{s * 100:.1f}" for v, s in zip(vals, scores)) + f" -> {hp[m]}")
    return hp


# %%
@torch.no_grad()
def run_recentring_rand(ctx, rand_sup, tst_r, vm=None):
    """support_norm_rand: recentring with the mean of rand_sup (random clips of the child, not balanced by digit, no labels),
    evaluated on all other clips of the child (tst_r); base_r is the unadapted model on the same query clips."""
    model = ctx.model; model.eval(); vm = torch.ones(2, device=dev) if vm is None else vm
    t = lambda a: torch.as_tensor(a, device=dev)
    f = lambda ii: model.embed(ctx.h[t(ii)] * vm.view(1, 2, 1))
    et = f(tst_r); yt = ctx.y[t(tst_r)]; W0 = ctx.W0
    out = {"base_r": model.logits(et, W0).argmax(1),
           "support_norm_rand": model.logits(et - f(rand_sup).mean(0) + ctx.mu_train, W0).argmax(1)}
    return out, yt

def load_or_train(f, tr_idx, va_idx, seed, log):
    ck_new = f"{OUT}/ckpt_fold{f}.pt"; ck_old = f"{ORIG_OUT}/ckpt_fold{f}.pt"
    for ck, src in ((ck_old, "original checkpoint"), (ck_new, "checkpoint of this run")):
        if os.path.exists(ck):
            model = Net(CFG["WIDTH"], CFG["D"], CFG["E"], r=CFG["LORA_R"]).to(dev)
            model.load_state_dict(torch.load(ck, map_location=dev)); model.eval()
            for p in model.parameters(): p.requires_grad_(False)
            log(f"  model loaded from {src}: {ck}"); return model, src
    model, vacc = train_fold(tr_idx, va_idx, seed, log); torch.save(model.state_dict(), ck_new)
    log("  NO original checkpoint found: model retrained with the same seed (not bit-identical to the paper)"); return model, "retrained"

def run_fold(f):
    rows_p = f"{OUT}/rows_fold{f}.csv"
    if os.path.exists(rows_p): print(f"fold {f}: already done, skipping"); return
    logf = open(f"{OUT}/log_fold{f}.txt", "w")
    def log(s): print(s, flush=True); logf.write(s + "\n"); logf.flush()
    t0 = time.time(); seed = CFG["SEED"] * 100 + f
    te_idx = np.where(fold == f)[0]; tr_all = np.where(fold != f)[0]
    tr_children = sorted(set(child[tr_all])); rng = np.random.default_rng(seed)
    n_val = max(3, round(CFG["VAL_FRAC"] * len(tr_children))); val_children = sorted(rng.choice(tr_children, n_val, replace=False).tolist())
    mo = f"{ORIG_OUT}/meta_fold{f}.json"
    if os.path.exists(mo):
        vo = json.load(open(mo))["val_children"]; assert vo == val_children, ("validation children differ from the original run", vo, val_children)
    va_idx = tr_all[np.isin(child[tr_all], val_children)]; tr_idx = tr_all[~np.isin(child[tr_all], val_children)]
    log(f"fold {f}: train {len(tr_idx)} | val {len(va_idx)} ({val_children}) | test {len(te_idx)} ({sorted(set(child[te_idx]))})")
    model, src = load_or_train(f, tr_idx, va_idx, seed, log)
    with torch.no_grad(): mu_train = model.embed(get_h(model, tr_idx)).mean(0)
    val_ctxs = [Ctx(model, np.where(child == c)[0], mu_train) for c in val_children]
    hp = tune(val_ctxs, seed, log); del val_ctxs
    if os.path.exists(mo):
        ho = json.load(open(mo))["hp"]; same = {m: (ho.get(m) == hp.get(m)) for m in ("proto", "head", "lora", "bn")}
        log(f"  tuned hyper-parameters equal to the original run: {same}")
    rows = []
    def add(c, k, dr, meth, pr, yt, n_sup, cond="both>both"):
        rows.append(dict(child=c, fold=f, k=k, draw=dr, method=meth, cond=cond, n_sup=n_sup, n_test=len(yt),
                         acc=(pr == yt).float().mean().item(), age=float(age[child == c][0])))
    for c in sorted(set(child[te_idx])):
        ctx = Ctx(model, np.where(child == c)[0], mu_train); yn = ctx.y.cpu().numpy(); allidx = np.arange(len(yn))
        pr, yt = run_methods(ctx, np.array([], int), allidx, ["base"], hp)
        for m, p in pr.items(): add(c, 0, 0, m, p, yt, 0)
        for k in CFG["KS"]:
            for dr in range(CFG["DRAWS"]):
                sup, tst = sample_support(yn, k, np.random.default_rng([seed, int(c[1:]), k, dr]))   # identical to the original run
                ms = ["base", "support_norm", "lora", "lora_ent"] + (["bn", "bn_ent"] if dr < CFG["DRAWS_BN"] else [])
                pr, yt = run_methods(ctx, sup, tst, ms, hp)
                for m, p in pr.items(): add(c, k, dr, m, p, yt, len(sup))
                # random (unbalanced, unlabelled) support of the same size; query = all other clips of the child
                rr = np.random.default_rng([seed, 777, int(c[1:]), k, dr])
                rand_sup = np.sort(rr.choice(allidx, len(sup), replace=False)); tst_r = np.setdiff1d(allidx, rand_sup)
                pr2, yt2 = run_recentring_rand(ctx, rand_sup, tst_r)
                for m, p in pr2.items(): add(c, k, dr, m, p, yt2, len(rand_sup))
        for cond, (vs, vt) in {"front>side": ([1., 0.], [0., 1.]), "side>front": ([0., 1.], [1., 0.]),
                               "front>front": ([1., 0.], [1., 0.]), "side>side": ([0., 1.], [0., 1.])}.items():
            vs, vt = torch.tensor(vs, device=dev), torch.tensor(vt, device=dev)
            for k in CFG["KS"]:
                for dr in range(CFG["XV_DRAWS"]):
                    sup, tst = sample_support(yn, k, np.random.default_rng([seed, int(c[1:]), k, dr]))
                    pr, yt = run_methods(ctx, sup, tst, ["base", "proto", "head", "lora"], hp, vs, vt)
                    for m, p in pr.items(): add(c, k, dr, m, p, yt, len(sup), cond=cond)
        log(f"  child {c} done ({time.time() - t0:.0f}s)")
        del ctx
    R_ = pd.DataFrame(rows); R_.to_csv(rows_p + ".tmp", index=False); os.replace(rows_p + ".tmp", rows_p)
    json.dump(dict(fold=f, val_children=val_children, hp=hp, model_source=src, minutes=(time.time() - t0) / 60,
                   torch=torch.__version__, device=str(dev)), open(f"{OUT}/meta_fold{f}.json", "w"), indent=1)
    # reproduction check against the original rows (same child, k, draw, method, condition)
    po = f"{ORIG_OUT}/rows_fold{f}.csv"
    if os.path.exists(po):
        O = pd.read_csv(po); key = ["child", "k", "draw", "method", "cond"]
        J = R_.merge(O[key + ["acc"]], on=key, suffixes=("", "_orig"))
        if len(J):
            J["d"] = (J.acc - J.acc_orig).abs()
            log("  reproduction of the original values (mean |difference| in accuracy points, max, n): " +
                "; ".join(f"{m}: {g.d.mean() * 100:.3f}, {g.d.max() * 100:.2f}, {len(g)}" for m, g in J[J.cond == "both>both"].groupby("method")))
    log(f"fold {f} finished in {(time.time() - t0) / 60:.1f} min"); del model; torch.cuda.empty_cache()

for f in CFG["FOLDS"]: run_fold(f)
R = pd.concat([pd.read_csv(f"{OUT}/rows_fold{f}.csv") for f in CFG["FOLDS"] if os.path.exists(f"{OUT}/rows_fold{f}.csv")], ignore_index=True)
R.to_csv(f"{OUT}/results_long.csv", index=False); print("saved", f"{OUT}/results_long.csv", R.shape)
