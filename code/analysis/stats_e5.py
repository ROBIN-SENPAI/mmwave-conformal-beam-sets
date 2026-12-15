"""Paired statistics for E5 (hybrid) over seeds. Proposed: hyb_aud_q0.05 (and hyb_h2).
Per setting: seed means (over audit reps) of miss and overhead; bootstrap CI (B=5000) over seeds;
paired Wilcoxon signed-rank (two-sided) vs each baseline on |miss - alpha|-free metrics:
  - miss (lower is better) and overhead (lower is better), Holm/BH within family; Cliff's delta; k of n seeds.
Writes results/e5_summary.json and results/e5_tests.json."""
import json, os, collections
import numpy as np
from scipy.stats import wilcoxon

R = os.path.join(os.path.dirname(__file__), "..", "..", "results")
rng = np.random.default_rng(5)
ALPHA = 0.10
rows = []
for f in ("e5_hybrid.jsonl", "e5_hybrid_shift.jsonl"):
    rows += [json.loads(l) for l in open(os.path.join(R, f))]
per = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows:
    per[(r["setting"], r["policy"])][r["seed"]].append(r)
F = ("miss", "served_miss", "overhead_steps", "loss_db", "loss_p95", "roll_miss_max", "size")


def seedmeans(k):
    return {s: {f: float(np.mean([x[f] for x in v])) for f in F} for s, v in per[k].items()}


def boot(x):
    x = np.asarray(x, float)
    m = rng.choice(x, (5000, len(x))).mean(1)
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def cliff(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(((a[:, None] > b[None]).sum() - (a[:, None] < b[None]).sum()) / (len(a) * len(b)))


def bh(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p); q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1).tolist()


settings = sorted(set(k[0] for k in per))
policies = sorted(set(k[1] for k in per))
summ = {}
for s in settings:
    for p in policies:
        sm = seedmeans((s, p))
        e = {"setting": s, "policy": p, "n_seeds": len(sm)}
        for f in F:
            e[f] = boot([v[f] for v in sm.values()])
        e["miss_worst_seed"] = float(max(v["miss"] for v in sm.values()))
        e["meets_alpha"] = bool(e["miss"][0] <= ALPHA + 0.005)
        summ[f"{s}|{p}"] = e
tests = []
for prop in ("hyb_aud_q0.05", "hyb_h2"):
    fam = []
    for s in settings:
        A = seedmeans((s, prop))
        for base in ("static_cl", "top2", "local_pm2", "etp_static", "audit_q0.05_sq"):
            B = seedmeans((s, base))
            seeds = sorted(set(A) & set(B))
            for f in ("miss", "overhead_steps"):
                a = np.array([A[x][f] for x in seeds]); b = np.array([B[x][f] for x in seeds])
                d = a - b
                p = float(wilcoxon(a, b).pvalue) if np.any(d != 0) else 1.0
                fam.append({"proposed": prop, "baseline": base, "setting": s, "metric": f, "n": len(seeds),
                            "mean_diff": float(d.mean()), "p": p, "cliff": cliff(a, b), "better_k": int((d < 0).sum())})
    for t, q in zip(fam, bh([t["p"] for t in fam])):
        t["p_bh"] = q
    tests += fam
json.dump(summ, open(os.path.join(R, "e5_summary.json"), "w"), indent=1)
json.dump(tests, open(os.path.join(R, "e5_tests.json"), "w"), indent=1)
print(len(summ), "cells", len(tests), "tests")
