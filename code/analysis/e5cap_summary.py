"""Summary of E5-cap (audited hybrid q=0.05 with radius cap 32 vs 64). Writes results/e5cap_summary.json."""
import json, os, collections
import numpy as np

R = os.path.join(os.path.dirname(__file__), "..", "..", "results")
rows = []
for f in ("e5_cap.jsonl", "e5_cap_b.jsonl"):
    p = os.path.join(R, f)
    if os.path.exists(p):
        rows += [json.loads(l) for l in open(p)]
by = collections.defaultdict(list)
for r in rows:
    by[(r["setting"], int(r["cap"]))].append(r)
out = {"settings": {}, "n_rows": len(rows)}
for (st, cap), v in sorted(by.items()):
    seeds = sorted(set(r["seed"] for r in v))
    per_seed = [np.mean([r["miss"] for r in v if r["seed"] == s]) for s in seeds]
    out["settings"][f"{st}|{cap}"] = {
        "n_seeds": len(seeds), "miss": float(np.mean(per_seed)), "miss_worst_seed": float(np.max(per_seed)),
        "overhead": float(np.mean([r["overhead_steps"] for r in v])), "h_max": float(max(r["h_max"] for r in v)),
        "clip_top": int(sum(r["clip_top"] for r in v)), "n_runs": len(v)}
caps = {c: [k for k in out["settings"] if k.endswith(f"|{c}")] for c in (32, 64)}
for c, ks in caps.items():
    out[f"cap{c}_h_max"] = max(out["settings"][k]["h_max"] for k in ks) if ks else None
    out[f"cap{c}_clips"] = sum(out["settings"][k]["clip_top"] for k in ks) if ks else None
json.dump(out, open(os.path.join(R, "e5cap_summary.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "settings"}))
for k, v in out["settings"].items():
    print(k, f"miss {v['miss']:.3f} worst {v['miss_worst_seed']:.3f} ovh {v['overhead']:.2f} hmax {v['h_max']:.1f} clips {v['clip_top']} seeds {v['n_seeds']}")
