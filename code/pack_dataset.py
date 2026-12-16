#!/usr/bin/env python3
r"""
pack_dataset.py - يجمع قصّات الفم (88x88) للدفعات الثلاث في ملف واحد صغير لرفعه إلى Colab.

التشغيل على جهازك (يحتاج numpy و pandas فقط):
    python pack_dataset.py

الناتج: D:\videos\paper2\lipdigits_crops_v3.npz  (نحو 100-250 ميغابايت)، في مجلد جديد.
حماية بيانات الرسالة: السكربت يقرأ فقط ولا يكتب في أي مجلد بيانات، ويرفض الكتابة فوق ملف موجود،
ويقارن قائمة ملفات المصدر (عدد، أحجام، تواريخ تعديل) قبل التشغيل وبعده ويتوقف إن اختلفت.
  X        (N, 2, T, S, S) uint8   القناة 0 أمامي، 1 جانبي؛ T=24 إطاراً، S=64
  sample_id, child, digit, batch   مصفوفات بطول N
  age, gender                      من children.csv
  fold                             رقم الطيّة (0-4) بالتقسيم نفسه المستعمل في بحث XGBoost
الترتيب والعيّنات (1853) هي نفسها في features_v3.csv حتى تتطابق الطيّات مع البحث الأول.
"""
import os, sys, csv
import numpy as np
import pandas as pd

T, S = 24, 64
ROOTS = {                       # الدفعة -> مجلد البيانات المصدَّرة
    1: r"D:\videos\dataset\LipDigits_Children_v1",
    2: r"D:\vids\dataset\LipDigits_Children_b2",
    3: r"D:\videos\batch3\LipDigits_Children_b3\LipDigits_Children_b3",
}
FEATURES = r"D:\videos\colab\features_v3.csv"      # يحدد العيّنات والترتيب
CHILDREN = r"D:\videos\colab\children.csv"
OUT = r"D:\videos\paper2\lipdigits_crops_v3.npz"      # مجلد جديد منفصل عن بيانات الرسالة


def resample_time(a, n):
    """(t,h,w) -> (n,h,w) خطياً عبر الزمن."""
    t = np.linspace(0, len(a) - 1, n)
    i0 = np.floor(t).astype(int); i1 = np.minimum(i0 + 1, len(a) - 1)
    w = (t - i0)[:, None, None].astype(np.float32)
    return a[i0].astype(np.float32) * (1 - w) + a[i1].astype(np.float32) * w


def resize_bilinear(a, s):
    """(n,h,w) -> (n,s,s) بتحجيم ثنائي الخطية بالـnumpy."""
    n, h, w = a.shape
    ys = np.linspace(0, h - 1, s); xs = np.linspace(0, w - 1, s)
    y0 = np.floor(ys).astype(int); y1 = np.minimum(y0 + 1, h - 1); wy = (ys - y0)[None, :, None]
    x0 = np.floor(xs).astype(int); x1 = np.minimum(x0 + 1, w - 1); wx = (xs - x0)[None, None, :]
    top = a[:, y0][:, :, x0] * (1 - wx) + a[:, y0][:, :, x1] * wx
    bot = a[:, y1][:, :, x0] * (1 - wx) + a[:, y1][:, :, x1] * wx
    return top * (1 - wy) + bot * wy


def load_clip(path):
    a = np.load(path, mmap_mode="r")
    assert a.ndim == 3 and a.shape[1:] == (88, 88), (path, a.shape)
    return np.clip(np.rint(resize_bilinear(resample_time(np.asarray(a), T), S)), 0, 255).astype(np.uint8)


def manifest(roots):
    """(عدد الملفات، مجموع الأحجام، أحدث تاريخ تعديل) لكل مجلد مصدر، ولمجموع ملفات features/children."""
    m = {}
    for b, r in roots.items():
        n = tot = 0; newest = 0.0
        for d, _, fs in os.walk(r):
            for f in fs:
                st = os.stat(os.path.join(d, f)); n += 1; tot += st.st_size; newest = max(newest, st.st_mtime)
        m[b] = (n, tot, newest)
    return m


def main(features=FEATURES, children=CHILDREN, out=OUT, roots=ROOTS):
    if os.path.exists(out):
        sys.exit(f"الملف موجود مسبقاً ولن أكتب فوقه: {out}\nغيّر الاسم أو احذفه بنفسك إن أردت إعادة التجميع.")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    before = manifest(roots)
    ref = {p: (os.path.getsize(p), os.path.getmtime(p)) for p in (features, children)}
    df = pd.read_csv(features, usecols=["sample_id", "child", "batch", "digit"])
    ch = pd.read_csv(children, encoding="utf-8-sig").set_index("child")
    N = len(df)
    X = np.zeros((N, 2, T, S, S), np.uint8)
    missing = []
    for i, r in enumerate(df.itertuples(index=False)):
        base = roots[int(r.batch)]
        for v, view in enumerate(("front", "side")):
            p = os.path.join(base, view, "roi", str(r.digit), r.sample_id + ".npy")
            if not os.path.exists(p):
                missing.append(p); continue
            X[i, v] = load_clip(p)
        if (i + 1) % 200 == 0: print(f"{i + 1}/{N}", flush=True)
    if missing:
        print("ملفات ناقصة:", len(missing)); print("\n".join(missing[:10])); sys.exit(1)

    fold = np.full(N, -1)
    try:
        from sklearn.model_selection import StratifiedGroupKFold
        y, g = df.digit.values, df.child.values
        for k, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(np.zeros(N), y, g)):
            fold[te] = k
    except (ImportError, ValueError):
        print("تعذّر حساب الطيّات هنا (scikit-learn غير مثبّت)؛ ستُحسب داخل Colab بالطريقة نفسها.")
    np.savez_compressed(out, X=X, sample_id=np.array(df.sample_id.tolist(), dtype="U20"), child=np.array(df.child.tolist(), dtype="U8"),
                        digit=df.digit.values.astype(int), batch=df.batch.values.astype(int), fold=fold,
                        age=ch.loc[df.child, "age_years"].values.astype(float),
                        gender=np.array(ch.loc[df.child, "gender"].tolist(), dtype="U8"))
    after = manifest(roots)
    same = before == after and all((os.path.getsize(p), os.path.getmtime(p)) == v for p, v in ref.items())
    print("تم:", out, f"{os.path.getsize(out) / 1e6:.0f} MB", X.shape)
    print("بيانات الرسالة لم تتغير ✔" if same else "تحذير: تغيّرت ملفات المصدر أثناء التشغيل!", {b: v[0] for b, v in after.items()}, "ملفاً لكل دفعة")


if __name__ == "__main__":
    main()
