"""Per-step trace for the time-series figure: one seed of a shift setting, policies static_cl, top2, local_pm2,
hyb_aud_q0.05 (eta_h tuned on source validation exactly as in e5_hybrid.py). Writes results/trace_<setting>.json.
usage: python trace_shift.py <setting> [seed]"""
import json, sys
import numpy as np
import e3_online as E
import os
DCN_ROOT = os.environ.get("DCN_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))

setting = sys.argv[1]
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
C = E.setup(setting, seed)
D, Dt, net, trans, te = C["D"], C["Dt"], C["net"], C["trans"], C["te_idx"]
va = C["va_idx"]; va = va[np.lexsort((D["t"][va], D["seq"][va]))]
best = None
for eh in [0.05, 0.1, 0.2, 0.5]:
    r = E.run_stream(net, D, va, {"kind": "hybrid", "lam0": C["lam_cl"], "h0": 1.0, "q": 0.05, "eta_h": eh}, np.random.default_rng(7), trans)
    key = (r["miss"] > E.ALPHA + 0.02, r["overhead_steps"] if r["miss"] <= E.ALPHA + 0.02 else r["miss"])
    if best is None or key < best[0]:
        best = (key, eh)
pols = {"static_cl": {"kind": "static", "lam0": C["lam_cl"]}, "top2": {"kind": "topK", "K": 2},
        "local_pm2": {"kind": "local", "h": 2},
        "hyb_aud_q0.05": {"kind": "hybrid", "lam0": C["lam_cl"], "h0": 1.0, "q": 0.05, "eta_h": best[1]}}
out = {"setting": setting, "seed": seed, "eta_h": best[1], "t": Dt["t"][te].tolist(), "seq": Dt["seq"][te].tolist()}
for name, pol in pols.items():
    pol["trace"] = []
    r = E.run_stream(net, Dt, te, pol, np.random.default_rng(100), trans)
    out[name] = {"summary": r, "trace": pol["trace"]}
json.dump(out, open(rf"{DCN_ROOT}\results\trace_{setting.replace(':', '_').replace('->', '_')}.json", "w"))
print({k: round(out[k]["summary"]["miss"], 3) for k in pols})
