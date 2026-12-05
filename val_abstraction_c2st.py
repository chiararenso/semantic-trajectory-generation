"""
RQ1 fidelity as a classifier two-sample test (C2ST): can a classifier tell synthetic sequences from real ones?

A classifier is trained to separate synthetic sequences from REAL sequences of held-out individuals, using n-gram
features (n = 1..3) of the common OSM-label sequences. Cross-validated AUC = 0.5 means the classifier cannot tell
them apart; higher means the synthetic data is easier to detect.

A classifier can also separate two real groups of different individuals. The AUC of the synthetic data therefore
must be read against a REAL-VS-REAL FLOOR: the same classifier, same features and same set sizes, separating real
sequences of the training individuals from real sequences of held-out individuals. Only the excess over this floor
measures a defect of the generator.

Setup: same fixed ~328-state abstractions, the same R=20 paired user samples (identical RNG seeding) and the same
order-1 Markov generator (alpha = 0.1) as val_abstraction_ngrams.py. Methods are compared in the common OSM-label
space, so all representations are judged against the same ground truth.

Output: $SEM_OUT/val_abstraction_c2st.csv (per replicate), val_abstraction_c2st_summary.csv, ..._paired.csv.
"""
import os, numpy as np, pandas as pd, geopandas as gpd
from collections import Counter
from sklearn.cluster import KMeans
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from scipy.stats import t as tdist, wilcoxon
import semantic_locations as MS, semantic_markov as SY
from val_abstraction_ngrams import rle, markov_gen   # same helpers as the n-gram analysis

OUT = os.environ["SEM_OUT"]
TARGET, N_SYNTH, R, ALPHA = 328, 200, 20, 0.1
NGRAMS = (1, 2, 3)
TCRIT = float(tdist.ppf(0.975, R - 1))
rng = np.random.default_rng(0)          # identical seed/draw order to val_abstraction_ci.py


def feats(seq):
    d = Counter()
    for n in NGRAMS:
        for i in range(len(seq) - n + 1):
            d["|".join(seq[i:i + n])] += 1
    tot = sum(d.values()) or 1
    out = {k: v / tot for k, v in d.items()}
    out["__len__"] = np.log1p(len(seq))
    return out


def auc(seq_a, seq_b, seed):
    """Cross-validated AUC of two classifiers (logistic regression, random forest), a vs b. Mean over folds."""
    X = DictVectorizer().fit_transform([feats(s) for s in seq_a + seq_b])
    y = np.r_[np.zeros(len(seq_a)), np.ones(len(seq_b))]
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    lr = cross_val_score(LogisticRegression(C=1.0, max_iter=2000), X, y, cv=cv, scoring="roc_auc").mean()
    rf = cross_val_score(RandomForestClassifier(200, min_samples_leaf=2, n_jobs=-1, random_state=seed),
                         X, y, cv=cv, scoring="roc_auc").mean()
    return float(lr), float(rf)


def main():
    print("[load] Paris-581 + build fixed abstractions (~%d states)" % TARGET, flush=True)
    gdf, areas = MS.load()
    sem = MS.semantic_mapping(gdf, areas).sort_values(["tid", "time"]).reset_index(drop=True)
    sem["top1"] = sem["label_tfidf"].apply(lambda x: x[0] if hasattr(x, "__len__") and len(x) else "NA")
    sem["sig2"] = sem["label_tfidf"].apply(lambda x: frozenset(list(x)[:2]) if hasattr(x, "__len__") else frozenset())
    xy = gpd.GeoSeries(sem.geometry, crs="EPSG:4326").to_crs(2154)
    sem["x"] = xy.x.values; sem["y"] = xy.y.values

    raw = SY.build_visits(sem, 2); SY.anonymize_vocabulary(raw, 5)
    fs = Counter(s for v in raw.values() for s, _ in v)
    frequent = [s for s, c in fs.items() if c >= 5 and len(s) > 0]
    jac = lambda a, b: len(a & b) / len(a | b) if (a | b) else 0.0
    remap = {s: (s if s in frequent else max(frequent, key=lambda f: jac(s, f))) for s in fs}
    sem["sem_state"] = sem["sig2"].map(lambda s: remap.get(s, s))
    lo, hi = 0.0015, 0.06
    for _ in range(30):
        g = (lo + hi) / 2
        nv = len(set(zip((sem.lat / g).round().astype(int), (sem.lon / g).round().astype(int))))
        lo, hi = (g, hi) if nv > TARGET else (lo, g)
    g = (lo + hi) / 2
    sem["grid"] = list(zip((sem.lat / g).round().astype(int), (sem.lon / g).round().astype(int)))
    XY = sem[["x", "y"]].to_numpy()
    km = KMeans(n_clusters=TARGET, n_init=3, random_state=0).fit(XY[rng.choice(len(XY), 40000, replace=False)])
    sem["cluster"] = km.predict(XY)

    methods = [("Grid-Markov", "grid"), ("Cluster-Markov", "cluster"),
               ("MAT-Sum-Markov", "sem_state"), ("Top1-Markov", "top1")]
    dom = {col: sem.groupby(col)["top1"].agg(lambda s: s.value_counts().index[0]).to_dict()
           for _, col in methods}
    tids = sem["tid"].unique()
    seqs_by = {col: {} for _, col in methods}; gt_by = {}
    for tid, gtr in sem.groupby("tid", sort=False):
        gt_by[tid] = rle(gtr["top1"].tolist())
        for _, col in methods:
            seqs_by[col][tid] = rle(gtr[col].tolist())

    n_users = int(len(tids) * 0.70)
    print(f"[repeat] R={R}; {n_users} training users per sample, {len(tids) - n_users} held-out users", flush=True)
    rows = []
    for r in range(R):
        sample = rng.choice(tids, n_users, replace=False)        # same draw as val_abstraction_ngrams.py
        grng = np.random.default_rng(100 + r)
        held = np.array([t for t in tids if t not in set(sample)])
        k = len(held)
        srng = np.random.default_rng(9000 + r)
        held_seqs = [gt_by[t] for t in held]
        train_sub = [gt_by[t] for t in srng.choice(sample, k, replace=False)]
        f_lr, f_rf = auc(train_sub, held_seqs, seed=r)           # real-vs-real floor
        rows.append({"rep": r, "method": "real-vs-real floor", "auc_lr": f_lr, "auc_rf": f_rf})
        for name, col in methods:
            real = [seqs_by[col][t] for t in sample]
            synth = markov_gen(real, N_SYNTH, grng, ALPHA)
            synth_lab = [rle([dom[col][s] for s in seq]) for seq in synth]
            synth_lab = [synth_lab[i] for i in srng.choice(len(synth_lab), k, replace=False)]
            a_lr, a_rf = auc(synth_lab, held_seqs, seed=r)
            rows.append({"rep": r, "method": name, "auc_lr": a_lr, "auc_rf": a_rf})
        print(f"  rep {r + 1}/{R}  floor LR {f_lr:.3f} RF {f_rf:.3f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "val_abstraction_c2st.csv"), index=False)

    def mci(a):
        a = np.asarray(a, float)
        return float(a.mean()), float(TCRIT * a.std(ddof=1) / np.sqrt(len(a)))
    srows = []
    for m in ["real-vs-real floor"] + [x[0] for x in methods]:
        sub = df[df.method == m]
        for c in ("auc_lr", "auc_rf"):
            mean, ci = mci(sub[c])
            srows.append({"method": m, "classifier": c[4:], "mean": round(mean, 4), "ci95": round(ci, 4)})
    summ = pd.DataFrame(srows)
    summ.to_csv(os.path.join(OUT, "val_abstraction_c2st_summary.csv"), index=False)
    print("\n=== C2ST AUC (0.5 = indistinguishable); mean +/- 95% CI over R=20 ===")
    print(summ.assign(v=lambda d: d["mean"].map("{:.3f}".format) + "±" + d["ci95"].map("{:.3f}".format))
          .pivot(index="method", columns="classifier", values="v").to_string())

    prows = []
    print("\n=== paired: AUC_baseline - AUC_semantic (positive = semantic harder to detect) ===")
    for c in ("auc_lr", "auc_rf"):
        sem_a = df[df.method == "MAT-Sum-Markov"].sort_values("rep")[c].to_numpy()
        for base in ("Grid-Markov", "Cluster-Markov", "Top1-Markov"):
            b = df[df.method == base].sort_values("rep")[c].to_numpy()
            d = b - sem_a
            wp = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            prows.append({"classifier": c[4:], "baseline": base, "d_mean": round(float(d.mean()), 4),
                          "wilcoxon_p": wp, "semantic_wins_of_20": int((d > 0).sum())})
            print(f"  {c[4:]:2s} {base:15s} d={d.mean():+.4f} p={wp:.2e} wins={(d > 0).sum()}/{R}")
    pd.DataFrame(prows).to_csv(os.path.join(OUT, "val_abstraction_c2st_paired.csv"), index=False)


if __name__ == "__main__":
    main()
