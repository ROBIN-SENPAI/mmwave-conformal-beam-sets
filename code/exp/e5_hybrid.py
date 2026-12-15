"""E5 hybrid tracking (added 2026-12-10 AFTER seeing E3 v2, disclosed in the paper): the swept set is the
closed-loop-calibrated conformal model set UNION a local window of radius h_t around the previous served beam.
- hyb_h{1,2}: fixed radius, no audits
- hyb_aud_q{q}: radius adapted by audited IPW ACI (full sweep with probability q; h += eta_h*(A*err/q - alpha)),
  h_0 = 1, eta_h chosen per q on the VALIDATION passes of the training scenario (closed loop)
Paired baselines recomputed in the same run (same model and split): static_cl, top2, local_pm2, etp_static,
audit_q0.05_sq. Same splits/seeds as E3 (setup() from e3_online.py).
usage: python e5_hybrid.py <out.jsonl> <setting> [n_seeds] [n_reps]"""
import json, os, sys, time
import numpy as np
import e3_online as E
from common import NB

ALPHA = E.ALPHA
out, setting = sys.argv[1], sys.argv[2]
NSEED = int(sys.argv[3]) if len(sys.argv) > 3 else 10
NREP = int(sys.argv[4]) if len(sys.argv) > 4 else 20
QS = [0.02, 0.05, 0.10]
ETA_H = [0.05, 0.1, 0.2, 0.5]

done = set()
if os.path.exists(out):
    for l in open(out):
        r = json.loads(l)
        done.add((r["setting"], r["seed"]))

for seed in range(NSEED):
    if (setting, seed) in done:
        continue
    t0 = time.time()
    C = E.setup(setting, seed)
    D, Dt, net, trans, te_idx, base = C["D"], C["Dt"], C["net"], C["trans"], C["te_idx"], C["base"]
    lam_cl, best_eta, etp = C["lam_cl"], C["best_eta"], C["etp"]
    va = C["va_idx"]; va = va[np.lexsort((D["t"][va], D["seq"][va]))]
    tuned = {}
    for q in QS:
        best = None
        for eh in ETA_H:
            r = E.run_stream(net, D, va, {"kind": "hybrid", "lam0": lam_cl, "h0": 1.0, "q": q, "eta_h": eh},
                             np.random.default_rng(7), trans)
            key = (r["miss"] > ALPHA + 0.02, r["overhead_steps"] if r["miss"] <= ALPHA + 0.02 else r["miss"])
            if best is None or key < best[0]:
                best = (key, eh)
        tuned[q] = best[1]
    base = dict(base, eta_h=tuned)
    rows = []
    pols = [("static_cl", {"kind": "static", "lam0": lam_cl}),
            ("top2", {"kind": "topK", "K": 2}),
            ("local_pm2", {"kind": "local", "h": 2}),
            ("etp_static", {"kind": "etp", "gamma": etp[0], "thr": etp[1]}),
            ("hyb_h1", {"kind": "hybrid", "lam0": lam_cl, "h0": 1.0}),
            ("hyb_h2", {"kind": "hybrid", "lam0": lam_cl, "h0": 2.0})]
    for name, pol in pols:
        r = E.run_stream(net, Dt, te_idx, pol, np.random.default_rng(0), trans)
        rows.append(dict(base, policy=name, rep=0, **r))
    for rep in range(NREP):
        rng = np.random.default_rng(100 + rep)
        r = E.run_stream(net, Dt, te_idx, {"kind": "aci_audit", "eta": best_eta * np.sqrt(0.05), "q": 0.05,
                                           "lam0": C["lam_static"]}, rng, trans)
        rows.append(dict(base, policy="audit_q0.05_sq", rep=rep, **r))
        for q in QS:
            r = E.run_stream(net, Dt, te_idx, {"kind": "hybrid", "lam0": lam_cl, "h0": 1.0, "q": q, "eta_h": tuned[q]},
                             np.random.default_rng(100 + rep), trans)
            rows.append(dict(base, policy=f"hyb_aud_q{q}", rep=rep, **r))
    with open(out, "a") as fo:
        for r in rows:
            fo.write(json.dumps(r) + "\n")
    st = {r["policy"]: r for r in rows if r["rep"] == 0}
    print(f"{setting} seed{seed} | static_cl {st['static_cl']['miss']:.3f}/{st['static_cl']['overhead_steps']:.2f} | "
          f"local2 {st['local_pm2']['miss']:.3f}/{st['local_pm2']['overhead_steps']:.2f} | "
          f"hyb_h1 {st['hyb_h1']['miss']:.3f}/{st['hyb_h1']['overhead_steps']:.2f} | "
          f"hyb_aud0.05 {st['hyb_aud_q0.05']['miss']:.3f}/{st['hyb_aud_q0.05']['overhead_steps']:.2f} | {time.time()-t0:.0f}s", flush=True)
print("E5_DONE", flush=True)
