"""Statistics for E1 (offline) and E3 (online) result files.
Writes results/e1_summary.json, results/e3_summary.json, results/stats_tests.json.
- per cell: mean over seeds with 95% percentile bootstrap CI (B=5000, resampling seeds)
- E1 coverage check: mean miss over reps vs alpha, and fraction of reps with miss > alpha (q95 in file)
- paired comparisons over seeds (same seed = same model and split): Wilcoxon signed-rank, Benjamini-Hochberg
  within each stated family, Cliff's delta, and "better in k of n seeds".
usage: python stats.py"""
import json, os, collections
import numpy as np
from scipy.stats import wilcoxon

R = os.path.join(os.path.dirname(__file__), "..", "..", "results")
B = 5000
rng = np.random.default_rng(12345)


def boot(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return [float(x.mean()), float(x.mean()), float(x.mean())]
    m = rng.choice(x, (B, len(x)), replace=True).mean(1)
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def cliff(a, b):
    a, b = np.asarray(a), np.asarray(b)
    gt = (a[:, None] > b[None, :]).sum(); lt = (a[:, None] < b[None, :]).sum()
    return float((gt - lt) / (len(a) * len(b)))


def bh(p):
    p = np.asarray(p, float); n = len(p)
    o = np.argsort(p); q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1).tolist()


def paired(a, b, lower_better=True):
    """a = proposed, b = baseline, values per seed (aligned)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    try:
        p = float(wilcoxon(a, b).pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        p = 1.0
    better = int((d < 0).sum() if lower_better else (d > 0).sum())
    return {"mean_diff": float(d.mean()), "p": p, "cliff": cliff(a, b), "better_k": better, "n": int(len(d))}


tests = []

# ---------------- E1 ----------------
e1p = os.path.join(R, "e1_offline_v2.jsonl")
e1 = {}
if os.path.exists(e1p):
    rows = [json.loads(l) for l in open(e1p)]
    cell = collections.defaultdict(dict)  # (sc,kind,unit,method,alpha) -> seed -> row
    for r in rows:
        cell[(r["sc"], r["kind"], r["unit"], r["method"], r["alpha"])][r["seed"]] = r
    for k, sd in cell.items():
        rs = list(sd.values())
        e = {"sc": k[0], "kind": k[1], "unit": k[2], "method": k[3], "alpha": k[4], "n_seeds": len(rs)}
        for f in ("miss", "exact_miss", "size", "qsize", "loss_db"):
            if f in rs[0] and isinstance(rs[0][f], dict) and "mean" in rs[0][f]:
                e[f] = boot([r[f]["mean"] for r in rs])
        if k[4] is not None and "q95" in rs[0]["miss"]:
            e["miss_q95_mean"] = float(np.mean([r["miss"]["q95"] for r in rs]))
            e["valid"] = bool(e["miss"][0] <= k[4] + 0.005)  # mean marginal coverage holds (tolerance 0.5 pt)
        e["top1good"] = boot([r["top1good_eval"] for r in rs])
        e1["|".join(map(str, k))] = e
    # family F1: conformal LAC (quantised) vs the smallest fixed top-K that reaches the same coverage on average
    groups = collections.defaultdict(dict)
    for k, sd in cell.items():
        groups[(k[0], k[1], k[2] if k[4] is not None else None)][(k[3], k[4])] = sd
    fam = []
    for (sc, kind, unit), mm in groups.items():
        if unit is None:
            continue
        fixed = {m: sd for (m, a), sd in groups[(sc, kind, None)].items() if m.startswith("top") and a is None} \
            if (sc, kind, None) in groups else {}
        for alpha in (0.05, 0.1):
            if ("lac_q", alpha) not in mm:
                continue
            prop = mm[("lac_q", alpha)]
            # smallest fixed K whose mean miss <= alpha
            cand = sorted(((int(m[3:]), sd) for m, sd in fixed.items()), key=lambda t: t[0])
            base = next(((K, sd) for K, sd in cand if np.mean([r["miss"]["mean"] for r in sd.values()]) <= alpha), None)
            if base is None:
                continue
            seeds = sorted(set(prop) & set(base[1]))
            # *_q methods store the quantised size in "size"
            t = paired([prop[s]["size"]["mean"] for s in seeds], [base[1][s]["size"]["mean"] for s in seeds])
            t.update(family="E1_size_lacq_vs_fixedK", sc=sc, kind=kind, unit=unit, alpha=alpha, baseline=f"top{base[0]}")
            fam.append(t)
    for t, q in zip(fam, bh([t["p"] for t in fam])):
        t["p_bh"] = q
    tests += fam

# ---------------- E3 ----------------
e3p = os.path.join(R, "e3_online_v2.jsonl")
e3 = {}
if os.path.exists(e3p):
    rows = [json.loads(l) for l in open(e3p)]
    per = collections.defaultdict(lambda: collections.defaultdict(list))  # (setting,policy) -> seed -> reps
    for r in rows:
        per[(r["setting"], r["policy"])][r["seed"]].append(r)
    agg = {}
    for k, sd in per.items():
        seedmean = {s: {f: float(np.mean([x[f] for x in v])) for f in
                        ("miss", "overhead_steps", "size", "loss_db", "loss_p95", "roll_miss_max", "audit_frac")}
                    for s, v in sd.items()}
        agg[k] = seedmean
        e = {"setting": k[0], "policy": k[1], "n_seeds": len(seedmean)}
        for f in ("miss", "overhead_steps", "size", "loss_db", "loss_p95", "roll_miss_max", "audit_frac"):
            e[f] = boot([v[f] for v in seedmean.values()])
        e["valid"] = bool(e["miss"][0] <= 0.10 + 0.005)
        e3["|".join(k)] = e
    # family F2: closed-loop static vs teacher-forced static (miss), and closed-loop vs oracle ACI (overhead)
    fam = []
    settings = sorted(set(k[0] for k in agg))
    for st in settings:
        for prop, base, f in (("static_cl", "static", "miss"), ("static_cl", "aci_oracle", "overhead_steps"),
                              ("static_cl", "top2", "overhead_steps"), ("audit_q0.05", "static", "miss")):
            if (st, prop) in agg and (st, base) in agg:
                A, Bm = agg[(st, prop)], agg[(st, base)]
                seeds = sorted(set(A) & set(Bm))
                if len(seeds) < 2:
                    continue
                t = paired([A[s][f] for s in seeds], [Bm[s][f] for s in seeds])
                t.update(family="E3_online", setting=st, proposed=prop, baseline=base, metric=f)
                fam.append(t)
    for t, q in zip(fam, bh([t["p"] for t in fam])):
        t["p_bh"] = q
    tests += fam

json.dump(e1, open(os.path.join(R, "e1_summary.json"), "w"), indent=1)
json.dump(e3, open(os.path.join(R, "e3_summary.json"), "w"), indent=1)
json.dump(tests, open(os.path.join(R, "stats_tests.json"), "w"), indent=1)
print(f"E1 cells {len(e1)}  E3 cells {len(e3)}  tests {len(tests)}")
