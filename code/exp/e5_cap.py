"""E5-cap: audited hybrid q=0.05 with the radius cap raised to 64
(window can cover the whole codebook, so the assumption of Proposition 1 holds) versus the original cap 32,
same splits/seeds/eta tuning as E5. Records the largest radius reached and how often the cap clipped an update.
usage: python e5_cap.py <out.jsonl> <setting> [n_seeds] [n_reps]"""
import json, os, sys, time
import numpy as np
import e3_online as E

ALPHA = E.ALPHA
out, setting = sys.argv[1], sys.argv[2]
NSEED = int(sys.argv[3]) if len(sys.argv) > 3 else 10
NREP = int(sys.argv[4]) if len(sys.argv) > 4 else 10
ETA_H = [0.05, 0.1, 0.2, 0.5]
Q = 0.05
done = set()
if os.path.exists(out):
    for l in open(out):
        r = json.loads(l); done.add((r["setting"], r["seed"]))
for seed in range(NSEED):
    if (setting, seed) in done:
        continue
    t0 = time.time()
    C = E.setup(setting, seed)
    D, Dt, net, trans, te_idx, base = C["D"], C["Dt"], C["net"], C["trans"], C["te_idx"], C["base"]
    va = C["va_idx"]; va = va[np.lexsort((D["t"][va], D["seq"][va]))]
    rows = []
    for cap in (32.0, 64.0):
        best = None
        for eh in ETA_H:
            r = E.run_stream(net, D, va, {"kind": "hybrid", "lam0": C["lam_cl"], "h0": 1.0, "q": Q, "eta_h": eh, "cap": cap},
                             np.random.default_rng(7), trans)
            key = (r["miss"] > ALPHA + 0.02, r["overhead_steps"] if r["miss"] <= ALPHA + 0.02 else r["miss"])
            if best is None or key < best[0]:
                best = (key, eh)
        for rep in range(NREP):
            pol = {"kind": "hybrid", "lam0": C["lam_cl"], "h0": 1.0, "q": Q, "eta_h": best[1], "cap": cap}
            r = E.run_stream(net, Dt, te_idx, pol, np.random.default_rng(100 + rep), trans)
            rows.append(dict(base, policy=f"hyb_aud_q{Q}_cap{int(cap)}", eta_h_sel=best[1], cap=cap, rep=rep, **r))
    with open(out, "a") as fo:
        for r in rows:
            fo.write(json.dumps(r) + "\n")
    c32 = [r for r in rows if r["cap"] == 32.0]; c64 = [r for r in rows if r["cap"] == 64.0]
    print(f"{setting} seed{seed} cap32 miss {np.mean([r['miss'] for r in c32]):.3f} ovh {np.mean([r['overhead_steps'] for r in c32]):.2f} hmax {max(r['h_max'] for r in c32):.1f} clips {sum(r['clip_top'] for r in c32)} | "
          f"cap64 miss {np.mean([r['miss'] for r in c64]):.3f} ovh {np.mean([r['overhead_steps'] for r in c64]):.2f} hmax {max(r['h_max'] for r in c64):.1f} | {time.time()-t0:.0f}s", flush=True)
print("E5CAP_DONE", flush=True)
