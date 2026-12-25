"""Summary of E6 (every fixed window radius 1..6, with and without the calibrated model set, no audits).
Writes results/e6_summary.json."""
import collections, json, os
import numpy as np

R = os.path.join(os.path.dirname(__file__), "..", "..", "results")
by = collections.defaultdict(list)
for f in ("e6_radius_a.jsonl", "e6_radius_b.jsonl"):
    with open(os.path.join(R, f)) as fh:
        for line in fh:
            r = json.loads(line)
            by[(r["setting"], r["policy"])].append(r)
out = {f"{st}|{pol}": {"n_seeds": len(v), "miss": float(np.mean([r["miss"] for r in v])),
                       "overhead": float(np.mean([r["overhead_steps"] for r in v]))}
       for (st, pol), v in sorted(by.items())}
with open(os.path.join(R, "e6_summary.json"), "w") as fh:
    json.dump(out, fh, indent=1)
print(len(out), "cells written")
