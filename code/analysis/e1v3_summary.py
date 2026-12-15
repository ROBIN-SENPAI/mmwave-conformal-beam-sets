"""Summary of E1 v3 (stricter targets: delta 0.5/1 dB, alpha 0.01/0.02/0.05; 7 scenarios, 3 inputs, 10 seeds).
For each (delta, sc, kind, unit, alpha): mean over seeds (bootstrap CI over seeds) of miss and set size for the
conformal methods, the smallest fixed top-K whose mean miss <= alpha ("oracle K": chosen on test, so optimistic),
and whether the conformal method's mean miss <= alpha (+0.002 tolerance). Writes results/e1v3_summary.json."""
import json, os, collections
import numpy as np

R = os.path.join(os.path.dirname(__file__), "..", "..", "results")
rng = np.random.default_rng(1)


def boot(x, B=5000):
    x = np.asarray(x, float)
    m = rng.choice(x, (B, len(x))).mean(1)
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


out = []
for d in ("0.5", "1.0"):
    rows = [json.loads(l) for l in open(os.path.join(R, f"e1_offline_v3_d{d}.jsonl"))]
    cell = collections.defaultdict(list)
    for r in rows:
        cell[(r["sc"], r["kind"], r["unit"], r["method"], r["alpha"])].append(r)
    keys = sorted(set((k[0], k[1]) for k in cell))
    for sc, kind in keys:
        fixed = {int(k[3][3:]): v for k, v in cell.items() if k[0] == sc and k[1] == kind and k[4] is None and k[3].startswith("top")}
        units = sorted(set(k[2] for k in cell if k[0] == sc and k[1] == kind and k[4] is not None))
        for unit in units:
            for alpha in (0.01, 0.02, 0.05):
                e = {"delta_db": float(d), "sc": sc, "kind": kind, "unit": unit, "alpha": alpha}
                okK = [K for K, v in sorted(fixed.items()) if np.mean([x["miss"]["mean"] for x in v]) <= alpha]
                e["oracle_fixed_K"] = okK[0] if okK else None
                e["top1good"] = float(np.mean([x["top1good_eval"] for x in fixed[1]]))
                for m in ("lac_q", "aps_q", "raps_q", "cal_topK_q", "lac", "topp_nominal_q"):
                    v = cell.get((sc, kind, unit, m, alpha))
                    if not v:
                        continue
                    e[m] = {"miss": boot([x["miss"]["mean"] for x in v]), "size": boot([x["size"]["mean"] for x in v]),
                            "miss_q95": float(np.mean([x["miss"]["q95"] for x in v])), "n_seeds": len(v)}
                    e[m]["valid"] = bool(e[m]["miss"][0] <= alpha + 0.002)
                out.append(e)
json.dump(out, open(os.path.join(R, "e1v3_summary.json"), "w"), indent=1)
print(len(out), "cells")
