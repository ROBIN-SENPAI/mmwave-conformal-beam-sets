"""E1/E2 offline conformal beam sets (BM-Case1 and position-aided), real DeepSense 6G data.
One JSON line per (scenario, feature kind, training seed, unit, method, alpha); resumable.
usage: python e1_offline.py <out.jsonl> <scenarios comma> [n_seeds] [n_reps]"""
import json, os, sys, time
import numpy as np
from common import *

out, scs = sys.argv[1], [int(s) for s in sys.argv[2].split(",")]
NSEED = int(sys.argv[3]) if len(sys.argv) > 3 else 5
NREP = int(sys.argv[4]) if len(sys.argv) > 4 else 200
ALPHAS = [float(x) for x in os.environ.get('ALPHAS', '0.05,0.10').split(',')]
KINDS = ["B8", "B16", "POS"]

done = set()
if os.path.exists(out):
    for l in open(out):
        r = json.loads(l)
        done.add((r["sc"], r["kind"], r["seed"]))


def summarise(vals):
    a = np.array(vals)
    return {"mean": float(a.mean()), "sd": float(a.std()), "q05": float(np.quantile(a, .05)), "q95": float(np.quantile(a, .95))}


for sc in scs:
    D = load(sc)
    for kind in KINDS:
        X = features(D, kind)
        nB = len(SETB[int(kind[1:])]) if kind.startswith("B") else 0
        for seed in range(NSEED):
            if (sc, kind, seed) in done:
                continue
            t0 = time.time()
            tr, va, ev = pass_split(D["seq"], seed)
            p, T, ep = fit_predict(X[tr], D["best"][tr], X[va], D["best"][va], X, seed)
            ev_ix = np.where(ev)[0]
            base = {"delta_db": DELTA_DB, "alphas": ALPHAS, "sc": sc, "kind": kind, "seed": seed, "setB": nB, "T": T, "epochs": ep,
                    "n_train": int(tr.sum()), "n_val": int(va.sum()), "n_eval": int(ev.sum()),
                    "n_eval_passes": int(len(np.unique(D["seq"][ev]))),
                    "top1_eval": float((p[ev_ix].argmax(1) == D["best"][ev_ix]).mean()),
                    "top1good_eval": float(D["good"][ev_ix, p[ev_ix].argmax(1)].mean())}
            # fixed Top-K and hierarchical baselines on all eval samples (no calibration needed)
            rows = []
            for K in [1, 2, 3, 4, 6, 8, 16]:
                m, ex, kk, lo, l95 = evaluate(p, D, ev_ix, np.full(len(ev_ix), K))
                rows.append(dict(base, unit="none", method=f"top{K}", alpha=None, miss={"mean": m}, exact_miss={"mean": ex},
                                 size={"mean": kk}, qsize={"mean": float(quantise(np.array([K]))[0])}, loss_db={"mean": lo, "p95": l95}))
            if nB:
                # hierarchical: wide Set B already measured; refine the 2*h+1 narrow beams around the best Set B beam
                idx = SETB[nB]
                bb = idx[D["PdB"][ev_ix][:, idx].argmax(1)]
                for h in [2, 4]:
                    cand = np.clip(bb[:, None] + np.arange(-h, h + 1)[None], 0, NB - 1)
                    gsw = np.take_along_axis(D["good"][ev_ix], cand, 1).any(1)
                    pw = np.take_along_axis(D["PdB"][ev_ix], cand, 1).max(1)
                    rows.append(dict(base, unit="none", method=f"hier_pm{h}", alpha=None, miss={"mean": float(1 - gsw.mean())},
                                     size={"mean": 2 * h + 1}, qsize={"mean": float(2 * h + 1)},
                                     loss_db={"mean": float(np.mean(D["PdB"][ev_ix].max(1) - pw))}))
            units = ["block"] + (["pass"] if base["n_eval_passes"] >= 20 else [])
            for unit in units:
                for alpha in ALPHAS:
                    rng = np.random.default_rng(1000 + seed)
                    acc = {}
                    for rep in range(NREP):
                        # blocks of 40 samples with a 10-sample guard (~1.4-4 s) between cal and test
                        cal, te = cal_test_blocks(D["seq"], ev, rng, size=40, guard=10, unit=unit)
                        pc, gc = p[cal], D["good"][cal]
                        onehot = np.zeros_like(gc)
                        onehot[np.arange(len(cal)), D["best"][cal]] = True
                        cfgs = {
                            "cal_topK": ("rank", qhat(rank_score(pc, gc), alpha)),
                            "lac": ("lac", qhat(lac_score(pc, gc), alpha)),
                            "aps": ("aps", qhat(aps_score(pc, gc), alpha)),
                            "raps": ("raps", qhat(raps_score(pc, gc), alpha)),
                            "lac_exact": ("lac", qhat(lac_score(pc, onehot), alpha)),
                            "topp_nominal": ("topp", 1 - alpha),
                        }
                        for name, (meth, thr) in cfgs.items():
                            if not np.isfinite(thr):
                                k = np.full(len(te), NB)
                            else:
                                k = set_sizes(p[te], meth, thr)
                            for q in (False, True):
                                kk = quantise(k) if q else np.maximum(k, 1)
                                m, ex, ms, lo, l95 = evaluate(p, D, te, kk)
                                key = name + ("_q" if q else "")
                                a = acc.setdefault(key, {"miss": [], "exact_miss": [], "size": [], "loss": [], "l95": [], "empty": []})
                                a["miss"].append(m); a["exact_miss"].append(ex); a["size"].append(ms)
                                a["loss"].append(lo); a["l95"].append(l95); a["empty"].append(float(np.mean(k == 0)))
                    for key, a in acc.items():
                        rows.append(dict(base, unit=unit, method=key, alpha=alpha, n_rep=NREP,
                                         miss=summarise(a["miss"]), exact_miss=summarise(a["exact_miss"]),
                                         size=summarise(a["size"]), loss_db={"mean": float(np.mean(a["loss"])), "p95": float(np.mean(a["l95"]))},
                                         empty_frac=float(np.mean(a["empty"]))))
            with open(out, "a") as fo:
                for r in rows:
                    fo.write(json.dumps(r) + "\n")
            print(f"sc{sc} {kind} seed{seed}: top1={base['top1_eval']:.3f} top1good={base['top1good_eval']:.3f} T={T:.2f} ep={ep} {time.time()-t0:.0f}s", flush=True)
print("E1_DONE", flush=True)
