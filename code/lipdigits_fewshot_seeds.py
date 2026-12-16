# %% [markdown]
# # LipDigits-Children: few-shot adaptation to the individual child speaker
# Paper 2 experiments. Run on a Colab GPU (Runtime > Change runtime type > T4 GPU).
#
# **Before running:** upload `lipdigits_crops_v3.npz` (made on the PC by `pack_dataset.py`) to Google Drive in
# `MyDrive/lipdigits/`, and optionally `per_child_accuracy.csv` from the XGBoost results (paper 1) to the same folder.
# Set `SEED_RUN` (1, 2, 3) for each repeat. Set `QUICK = True` first for a 5-minute smoke test, then `False` for the real run.
# Everything is saved to Drive after each fold, so a disconnect only loses the fold in progress: just run again.

# %%
QUICK = False          # True: tiny smoke test (2 epochs, 1 fold, 2 draws). False: full experiment.
SYNTH = False          # True: random fake data, only to test the code path (no Drive needed).
SEED_RUN = 1           # 0 = the first run (already done). Use 1, 2, 3 for the repeats; each writes to its own folder.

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
            lora=("lr", [0.001, 0.003, 0.01]), bn=("lr", [0.0003, 0.001, 0.003]))
METHODS = ["support_norm", "proto", "head", "lora", "bn"]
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
OUT = "results_fewshot"
try:
    if os.path.exists("/content/drive/MyDrive"): OUT = "/content/drive/MyDrive/lipdigits/results_fewshot"
except Exception: pass
if SEED_RUN != 0: OUT += f"_seed{SEED_RUN}"
if QUICK: OUT += "_quick"
if SYNTH: OUT = "results_synth"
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
    return out, yt

def tune(val_ctxs, seed, log):
    """Pick one hyper-parameter per method on the validation children (same few-shot protocol, k = TUNE_K)."""
    hp = {"proto": 2.0, "head": 0.01, "lora": 0.003, "bn": 0.001}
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

# %% [markdown]
# ## Run: 5 outer folds by child (the same folds as paper 1)

# %%
def run_fold(f):
    rows_p = f"{OUT}/rows_fold{f}.csv"
    if os.path.exists(rows_p): print(f"fold {f}: already done, skipping"); return
    logf = open(f"{OUT}/log_fold{f}.txt", "w")
    def log(s): print(s, flush=True); logf.write(s + "\n"); logf.flush()
    t0 = time.time(); seed = CFG["SEED"] * 100 + f
    te_idx = np.where(fold == f)[0]; tr_all = np.where(fold != f)[0]
    tr_children = sorted(set(child[tr_all])); rng = np.random.default_rng(seed)
    n_val = max(3, round(CFG["VAL_FRAC"] * len(tr_children))); val_children = sorted(rng.choice(tr_children, n_val, replace=False).tolist())
    va_idx = tr_all[np.isin(child[tr_all], val_children)]; tr_idx = tr_all[~np.isin(child[tr_all], val_children)]
    log(f"fold {f}: train {len(tr_idx)} samples ({len(tr_children) - n_val} children) | val {len(va_idx)} ({val_children}) | test {len(te_idx)} ({sorted(set(child[te_idx]))})")
    ck = f"{OUT}/ckpt_fold{f}.pt"
    model, vacc = train_fold(tr_idx, va_idx, seed, log); torch.save(model.state_dict(), ck)
    with torch.no_grad():
        mu_train = model.embed(get_h(model, tr_idx)).mean(0)
    # base accuracy by camera on the held-out children (k = 0, all samples)
    hte = get_h(model, te_idx); yte = yg_all[torch.as_tensor(te_idx, device=dev)]; views = {}
    for name, vm in (("both", [1., 1.]), ("front", [1., 0.]), ("side", [0., 1.])):
        views[name] = acc_of(model, hte, yte, torch.tensor(vm, device=dev))
    log(f"  base accuracy on test children: both {views['both'] * 100:.1f} | front {views['front'] * 100:.1f} | side {views['side'] * 100:.1f} | val {vacc * 100:.1f}")
    val_ctxs = [Ctx(model, np.where(child == c)[0], mu_train) for c in val_children]
    hp = tune(val_ctxs, seed, log); del val_ctxs
    rows, conf = [], {}
    def add(c, k, dr, meth, pr, yt, n_sup, cond="both>both"):
        a = (pr == yt).float().mean().item()
        rows.append(dict(child=c, fold=f, k=k, draw=dr, method=meth, cond=cond, n_sup=n_sup, n_test=len(yt), acc=a, age=float(age[child == c][0])))
        cm = conf.setdefault((cond, meth, k), np.zeros((10, 10), int))
        np.add.at(cm, (yt.cpu().numpy(), pr.cpu().numpy()), 1)
    for c in sorted(set(child[te_idx])):
        ctx = Ctx(model, np.where(child == c)[0], mu_train); yn = ctx.y.cpu().numpy(); allidx = np.arange(len(yn))
        pr, yt = run_methods(ctx, np.array([], int), allidx, ["base", "unsup_norm"], hp)
        for m, p in pr.items(): add(c, 0, 0, m, p, yt, 0)
        for k in CFG["KS"]:
            for dr in range(CFG["DRAWS"]):
                sup, tst = sample_support(yn, k, np.random.default_rng([seed, int(c[1:]), k, dr]))
                ms = ["base", "unsup_norm"] + [m for m in METHODS if m != "bn" or dr < CFG["DRAWS_BN"]]
                pr, yt = run_methods(ctx, sup, tst, ms, hp)
                for m, p in pr.items(): add(c, k, dr, m, p, yt, len(sup))
        # cross-camera adaptation: adapt on one camera only, test on the other
        for cond, (vs, vt) in {"front>side": ([1., 0.], [0., 1.]), "side>front": ([0., 1.], [1., 0.])}.items():
            vs, vt = torch.tensor(vs, device=dev), torch.tensor(vt, device=dev)
            for k in CFG["KS"]:
                for dr in range(CFG["XV_DRAWS"]):
                    sup, tst = sample_support(yn, k, np.random.default_rng([seed, int(c[1:]), k, dr]))
                    pr, yt = run_methods(ctx, sup, tst, ["base", "proto", "head", "lora"], hp, vs, vt)
                    for m, p in pr.items(): add(c, k, dr, m, p, yt, len(sup), cond=cond)
        log(f"  child {c} done ({time.time() - t0:.0f}s)")
        del ctx
    pd.DataFrame(rows).to_csv(rows_p + ".tmp", index=False); os.replace(rows_p + ".tmp", rows_p)
    np.savez(f"{OUT}/conf_fold{f}.npz", **{f"{c}|{m}|{k}": v for (c, m, k), v in conf.items()})
    json.dump(dict(fold=f, val_children=val_children, hp=hp, val_acc=vacc, views=views, minutes=(time.time() - t0) / 60),
              open(f"{OUT}/meta_fold{f}.json", "w"), indent=1)
    log(f"fold {f} finished in {(time.time() - t0) / 60:.1f} min")
    del model; torch.cuda.empty_cache()

for f in CFG["FOLDS"]: run_fold(f)

# %% [markdown]
# ## Stage D: statistics

# %%
R = pd.concat([pd.read_csv(f"{OUT}/rows_fold{f}.csv") for f in CFG["FOLDS"] if os.path.exists(f"{OUT}/rows_fold{f}.csv")], ignore_index=True)
R.to_csv(f"{OUT}/results_long.csv", index=False)
M = R[R.cond == "both>both"]
rng = np.random.default_rng(0)
def boot_ci(v, n=5000):
    v = np.asarray(v, float); bs = rng.choice(v, (n, len(v)), replace=True).mean(1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj

child_acc = M.groupby(["method", "k", "child"]).acc.mean().unstack("child") * 100          # per-child mean over draws
summ, stats = [], {}
for k in sorted(M.k.unique()):
    base = child_acc.loc[("base", k)] if ("base", k) in child_acc.index else None
    ms = [m for m in child_acc.index.get_level_values("method").unique() if (m, k) in child_acc.index]
    pv = {}
    for m in ms:
        v = child_acc.loc[(m, k)].dropna(); lo, hi = boot_ci(v)
        row = dict(method=m, k=k, acc_mean=v.mean(), ci_lo=lo, ci_hi=hi, n_children=len(v))
        if m != "base" and base is not None:
            d = (v - base.loc[v.index]); dl, dh = boot_ci(d)
            row.update(diff_vs_base=d.mean(), diff_lo=dl, diff_hi=dh)
            try: pv[m] = wilcoxon(v, base.loc[v.index]).pvalue
            except ValueError: pv[m] = 1.0
        summ.append(row)
    if pv:
        adj = dict(zip(pv, holm(list(pv.values()))))
        for r in summ:
            if r["k"] == k and r["method"] in pv: r["p_raw"] = pv[r["method"]]; r["p_holm"] = adj[r["method"]]
    cmp_m = [m for m in METHODS if m in ms] + ["base"]
    if len(cmp_m) >= 3 and k > 0:
        A = child_acc.loc[[(m, k) for m in cmp_m]].T.dropna()
        fr = friedmanchisquare(*[A[c] for c in A.columns]); stats[f"friedman_k{k}"] = dict(chi2=float(fr.statistic), p=float(fr.pvalue), methods=cmp_m)
S_ = pd.DataFrame(summ); S_.to_csv(f"{OUT}/summary_by_k.csv", index=False)
pooled = M[(M.k == 0) & (M.method == "base")]; stats["base_pooled_acc_k0"] = float((pooled.acc * pooled.n_test).sum() / pooled.n_test.sum() * 100)
stats["base_child_mean_k0"] = float(pooled.acc.mean() * 100)
stats["base_views_by_fold"] = {f: json.load(open(f"{OUT}/meta_fold{f}.json"))["views"] for f in CFG["FOLDS"] if os.path.exists(f"{OUT}/meta_fold{f}.json")}
stats["hp_by_fold"] = {f: json.load(open(f"{OUT}/meta_fold{f}.json"))["hp"] for f in CFG["FOLDS"] if os.path.exists(f"{OUT}/meta_fold{f}.json")}
pd.set_option("display.width", 200); print(S_.round(3).to_string(index=False))

# paper-1 reference (XGBoost per-child accuracy), if the file is available
ref_path = next((p for p in ["per_child_accuracy.csv", "/content/drive/MyDrive/lipdigits/per_child_accuracy.csv"] if os.path.exists(p)), None)
xg = None
if ref_path:
    xg = pd.read_csv(ref_path, index_col=0)["XGBoost"]
    kmax = max(CFG["KS"]); best = S_[(S_.k == kmax) & (S_.method.isin(METHODS))].sort_values("acc_mean").iloc[-1].method
    v = child_acc.loc[(best, kmax)].dropna(); ref = xg.loc[v.index]
    d = v - ref; lo, hi = boot_ci(d)
    stats["vs_paper1_xgboost"] = dict(best_method=best, k=kmax, deep_mean=float(v.mean()), xgb_mean=float(ref.mean()), diff=float(d.mean()),
                                      ci=[lo, hi], wilcoxon_p=float(wilcoxon(v, ref).pvalue),
                                      note="XGBoost per-child accuracy uses all of a child's clips; the adapted model is scored on the remaining clips.")
    print(stats["vs_paper1_xgboost"])
json.dump(stats, open(f"{OUT}/stats.json", "w"), indent=1, default=float)

# %% [markdown]
# ## Stage E: figures

# %%
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
STYLE = {"base": ("#444444", "o", "-"), "support_norm": ("#8c6bb1", "v", "--"), "proto": ("#1f77b4", "s", "-"), "head": ("#ff7f0e", "^", "-"),
         "lora": ("#2ca02c", "D", "-"), "bn": ("#d62728", "P", "-"), "unsup_norm": ("#999999", "x", ":")}
LAB = {"base": "No adaptation", "support_norm": "Support-mean normalisation", "proto": "Prototype", "head": "Last layer", "lora": "LoRA", "bn": "BatchNorm affine",
       "unsup_norm": "All-clips normalisation (unlabelled)"}
ks = [0] + [k for k in sorted(M.k.unique()) if k > 0]
fig, ax = plt.subplots(figsize=(5.4, 3.8))
for m in ["base", "support_norm", "proto", "head", "lora", "bn"]:
    xs, ys_, lo, hi = [], [], [], []
    for k in ks:
        kk = 0 if m == "base" and k == 0 else k
        sub = S_[(S_.method == m) & (S_.k == kk)]
        if len(sub): xs.append(k); ys_.append(sub.acc_mean.iloc[0]); lo.append(sub.ci_lo.iloc[0]); hi.append(sub.ci_hi.iloc[0])
    if m != "base" and 0 in ks:                                          # all adapted curves start from the k = 0 base accuracy
        b0 = S_[(S_.method == "base") & (S_.k == 0)]
        xs, ys_, lo, hi = [0] + xs, [b0.acc_mean.iloc[0]] + ys_, [b0.ci_lo.iloc[0]] + lo, [b0.ci_hi.iloc[0]] + hi
    c, mk, ls = STYLE[m]; ax.plot(xs, ys_, color=c, marker=mk, ls=ls, label=LAB[m], ms=4.5); ax.fill_between(xs, lo, hi, color=c, alpha=0.10)
u = S_[(S_.method == "unsup_norm") & (S_.k == 0)]
if len(u): ax.axhline(u.acc_mean.iloc[0], color="#999999", ls=":", label=LAB["unsup_norm"])
if xg is not None: ax.axhline(xg.mean(), color="k", ls="-.", lw=0.8, label="Paper 1: XGBoost + per-child z-score")
ax.set_xlabel("Labelled clips per digit from the new child (k)"); ax.set_ylabel("Accuracy on the child's remaining clips (%)")
ax.set_xticks(ks); ax.legend(frameon=False, fontsize=7, loc="lower right"); fig.tight_layout(); fig.savefig(f"{OUT}/fig_learning_curve.png", dpi=300); plt.close()

kmax = max(CFG["KS"]); bestm = S_[(S_.k == kmax) & (S_.method.isin(METHODS))].sort_values("acc_mean").iloc[-1].method
b = child_acc.loc[("base", kmax)]; a = child_acc.loc[(bestm, kmax)].dropna(); b = b.loc[a.index]
fig, ax = plt.subplots(figsize=(4.4, 3.6)); ax.scatter(b, a - b, s=22, color="#1f77b4"); ax.axhline(0, color="k", lw=0.6)
rho = spearmanr(b, a - b); ax.set_xlabel("Baseline accuracy of the child (%)"); ax.set_ylabel(f"Gain with {LAB[bestm].lower()}, k = {kmax} (points)")
ax.set_title(f"Spearman rho = {rho.statistic:.2f}, p = {rho.pvalue:.3f}", fontsize=8); fig.tight_layout(); fig.savefig(f"{OUT}/fig_gain_vs_baseline.png", dpi=300); plt.close()
stats["gain_vs_baseline_spearman"] = dict(method=bestm, k=kmax, rho=float(rho.statistic), p=float(rho.pvalue))

ag = M[(M.k == kmax) & (M.method == bestm)].groupby("child").agg(age=("age", "first")); ag["gain"] = (a - b)
ag["band"] = pd.cut(ag.age, [0, 6, 8, 10, 13], labels=["4-6", "7-8", "9-10", "11-12"])
ag.to_csv(f"{OUT}/gain_by_age.csv"); print(ag.groupby("band").gain.agg(["count", "mean"]).round(2))

conf = {}
for f in CFG["FOLDS"]:
    p = f"{OUT}/conf_fold{f}.npz"
    if os.path.exists(p):
        for key, v in np.load(p).items(): conf[key] = conf.get(key, 0) + v
cb, ca = conf.get(f"both>both|base|{kmax}"), conf.get(f"both>both|{bestm}|{kmax}")
if cb is not None and ca is not None:
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.5))
    for ax, cm, t in zip(axs, (cb, ca), ("No adaptation", LAB[bestm])):
        n = cm / cm.sum(1, keepdims=True); ax.imshow(n, cmap="Blues", vmin=0, vmax=1)
        for i in range(10):
            for j in range(10): ax.text(j, i, f"{n[i, j]:.2f}".lstrip("0") if n[i, j] >= 0.005 else "", ha="center", va="center", fontsize=6, color="white" if n[i, j] > 0.5 else "black")
        ax.set_title(f"{t} (k = {kmax})", fontsize=8); ax.set_xticks(range(10)); ax.set_yticks(range(10)); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_confusion_before_after.png", dpi=300); plt.close()
    pd.DataFrame(dict(digit=range(10), recall_base=np.diag(cb) / cb.sum(1) * 100, recall_adapted=np.diag(ca) / ca.sum(1) * 100)).round(1).to_csv(f"{OUT}/per_digit_recall.csv", index=False)

X_ = R[R.cond != "both>both"].groupby(["cond", "method", "k", "child"]).acc.mean().mul(100).groupby(["cond", "method", "k"]).agg(["mean", "count"]).round(2)
X_.to_csv(f"{OUT}/cross_camera_summary.csv"); print(X_.to_string())

env = dict(torch=torch.__version__, numpy=np.__version__, pandas=pd.__version__, python=platform.python_version(), device=str(dev),
           gpu=(torch.cuda.get_device_name(0) if dev.type == "cuda" else None), cfg=CFG, quick=QUICK, synth=SYNTH)
json.dump(env, open(f"{OUT}/environment.json", "w"), indent=1, default=str)
ZIPN = f"results_fewshot_seed{SEED_RUN}.zip" if SEED_RUN != 0 else "results_fewshot.zip"
with zipfile.ZipFile(ZIPN, "w") as z:
    for fn in sorted(os.listdir(OUT)):
        if not fn.endswith(".pt"): z.write(os.path.join(OUT, fn), fn)
print("saved:", sorted(os.listdir(OUT)))
try:
    from google.colab import files; files.download(ZIPN)
except Exception: pass
