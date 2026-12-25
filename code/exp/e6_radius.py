"""E6 (2026-12-23, revision): every fixed radius r=1..6, with the calibrated model set (hybrid, no audits)
and without it (pure local window). Same models, splits and seeds as E5.
usage: python e6_radius.py <out.jsonl> <setting> [n_seeds]"""
import json, os, sys, time
import numpy as np
import e3_online as E

out, setting, nseed = sys.argv[1], sys.argv[2], int(sys.argv[3])
done = set()
if os.path.exists(out):
    for line in open(out):
        r = json.loads(line)
        done.add((r["setting"], r["seed"]))

for seed in range(nseed):
    if (setting, seed) in done:
        continue
    t0 = time.time()
    C = E.setup(setting, seed)
    rows = []
    for h in range(1, 7):
        for name, pol in [(f"hyb_h{h}", {"kind": "hybrid", "lam0": C["lam_cl"], "h0": float(h)}),
                          (f"local_pm{h}", {"kind": "local", "h": h})]:
            r = E.run_stream(C["net"], C["Dt"], C["te_idx"], pol, np.random.default_rng(0), C["trans"])
            rows.append(dict(C["base"], setting=setting, seed=seed, policy=name, **r))
    with open(out, "a") as fo:
        for r in rows:
            fo.write(json.dumps(r) + "\n")
    print(setting, "seed", seed, "done", f"{time.time()-t0:.0f}s", flush=True)
print("E6_DONE", setting, flush=True)
