"""E3/E4 online beam tracking with conformal candidate sets under CENSORED feedback (real DeepSense data).
At each step the BS sweeps the set S_t = {b : 1 - p_t(b) <= lam_t} (at least one beam), keeps the best observed
beam, and only learns whether S_t contained a good beam (within 1 dB of the true best) when it runs a full audit
sweep (probability q). Threshold update (audited ACI): lam <- lam + eta * (A_t * err_t / q - alpha).
Compared with: static split-conformal threshold, oracle-feedback ACI (infeasible: needs every step's error),
fixed Top-K, previous-beam +/- h local sweep, and a transition-aware static score (SCP-ETP-like, Zarei & Kang 2026).
Each pass starts with a full sweep (initial access). One JSON line per configuration; resumable.
usage: python e3_online.py <out.jsonl> <setting> [n_seeds] [n_audit_reps]
  setting: "within:<sc>" or "shift:<train_sc>-><test_sc>" (same site, e.g. 32->33 day->night)"""
import json, os, sys, time
import numpy as np
from common import *

ALPHA = 0.10
QS = [0.02, 0.05, 0.10, 0.20]
ETAS = [0.002, 0.005, 0.01, 0.02, 0.05]



def temporal_X(D, prev):
    ang = prev / (NB - 1) * np.pi
    f = [features(D, "POS"), np.stack([np.sin(ang), np.cos(ang), prev / (NB - 1)], 1)]
    if "speed_kmph" in D:
        f.append(D["speed_kmph"][:, None])
    X = np.concatenate(f, 1)
    assert np.all(np.isfinite(X)), "non-finite model input"
    return X


def prev_true(D):
    pv = np.roll(D["best"], 1)
    first = np.r_[True, D["seq"][1:] != D["seq"][:-1]]
    pv[first] = D["best"][first]  # pass start: full initial sweep gives the true beam
    return pv, first


def _train_net(Xtr, ytr, Xva, yva, seed):
    import torch, torch.nn as nn
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    f = lambda X: torch.tensor((X - mu) / sd, dtype=torch.float32)
    xt, yt, xv, yv = f(Xtr), torch.tensor(ytr), f(Xva), torch.tensor(yva)
    m = MLP(Xtr.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=3e-3, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss()
    best, state, bad = 1e9, None, 0
    for ep in range(300):
        m.train()
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), 256):
            j = perm[i:i + 256]
            opt.zero_grad(); ce(m(xt[j]), yt[j]).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            v = ce(m(xv), yv).item()
        if v < best - 1e-4:
            best, bad, state = v, 0, {k: t.clone() for k, t in m.state_dict().items()}
        else:
            bad += 1
            if bad >= 25:
                break
    m.load_state_dict(state); m.eval()
    with torch.no_grad():
        lv = m(xv)
        Ts = np.linspace(0.3, 5, 95)
        T = float(Ts[int(np.argmin([ce(lv / t, yv).item() for t in Ts]))])

    def net(X):
        with torch.no_grad():
            return torch.softmax(m(f(X)) / T, 1).numpy()
    return net


def batch_proba(net, D, idx, prev):
    sub = {k: (v[idx] if (hasattr(v, "shape") and v.ndim >= 1 and len(v) == len(D["best"])) else v) for k, v in D.items()}
    return net(temporal_X(sub, prev))


def run_stream(net, D, idx, policy, rng, trans=None):
    """simulate one deployment over the passes in idx (time-ordered). returns per-step err, overhead, loss."""
    err, ovh, loss, sizes, audits, srv = [], [], [], [], 0, []
    lam = policy.get("lam0", 0.0)
    hloc = policy.get("h0", 0.0)  # hybrid: local radius (beams), adapted by audited ACI
    hs = []
    prev = None
    for k, i in enumerate(idx):
        start = k == 0 or D["seq"][i] != D["seq"][idx[k - 1]]
        if start:  # initial access: exhaustive sweep, no decision error counted
            prev = int(D["best"][i]); ovh.append(NB); err.append(0.0); loss.append(0.0); sizes.append(NB); srv.append(0.0)
            continue
        kind = policy["kind"]
        good, pdb = D["good"][i], D["PdB"][i]
        if kind == "local":
            h = policy["h"]
            S = np.zeros(NB, bool); S[max(0, prev - h):min(NB, prev + h + 1)] = True
        else:
            p = batch_proba(net, D, np.array([i]), np.array([prev]))[0]
            o = np.argsort(-p)
            if kind == "topK":
                S = np.zeros(NB, bool); S[o[:policy["K"]]] = True
            elif kind == "etp":
                cs = np.empty(NB); cs[o] = np.cumsum(p[o])
                s = cs + policy["gamma"] * (-np.log(trans[prev] + 1e-6))
                S = s <= policy["thr"]
                if not S.any():
                    S[np.argmin(s)] = True
            elif kind == "hybrid":  # conformal model set UNION local window around the previous beam (radius h_t)
                S = (1 - p) <= policy["lam0"]
                S[o[0]] = True
                hr = int(round(min(max(hloc, 0.0), policy.get("cap", NB / 2))))
                S[max(0, prev - hr):min(NB, prev + hr + 1)] = True
            else:  # threshold sets (static / aci_oracle / aci_audit)
                S = (1 - p) <= lam
                if not S.any():
                    S[o[0]] = True
                if policy.get("quant"):
                    kq = quantise(np.array([S.sum()]))[0]
                    S = np.zeros(NB, bool); S[o[:kq]] = True
        e = float(not (good & S).any())
        audit = kind in ("aci_audit", "hybrid") and policy.get("q", 0) > 0 and rng.random() < policy["q"]
        sel = int(np.argmax(np.where(S, pdb, -np.inf)))
        if audit:
            audits += 1
            sel = int(D["best"][i])
            ovh.append(NB)
        else:
            ovh.append(int(S.sum()))
        if policy.get("trace") is not None:
            policy["trace"].append((int(i), e, int(ovh[-1]), float(hloc)))
        srv.append(0.0 if audit else e)  # served-beam miss: an audit sweep finds the true best beam
        loss.append(float(pdb.max() - pdb[sel])); err.append(e); sizes.append(int(S.sum()))
        if policy.get("record") and kind not in ("local", "topK", "etp"):
            policy["scores"].append(float(np.where(good, 1 - p, np.inf).min()))
        prev = sel
        if kind == "aci_oracle":
            lam += policy["eta"] * (e - ALPHA)
        elif kind == "aci_audit":
            lam += policy["eta"] * ((e / policy["q"] if audit else 0.0) - ALPHA)
        elif kind == "hybrid":
            if policy.get("q", 0) > 0:  # audited IPW ACI on the local radius
                _new = hloc + policy["eta_h"] * ((e / policy["q"] if audit else 0.0) - ALPHA)
                if _new > policy.get("cap", NB / 2):
                    policy["clip_top"] = policy.get("clip_top", 0) + 1
                hloc = min(max(_new, 0.0), policy.get("cap", NB / 2))
            hs.append(hloc)
    err, ovh, loss = np.array(err), np.array(ovh), np.array(loss)
    st = ~np.r_[True, D["seq"][idx][1:] != D["seq"][idx][:-1]]
    w = 200
    e2 = err[st]
    roll = np.convolve(e2, np.ones(w) / w, "valid") if len(e2) > w else np.array([e2.mean()])
    return {"miss": float(e2.mean()), "served_miss": float(np.array(srv)[st].mean()), "overhead": float(ovh.mean()), "overhead_steps": float(ovh[st].mean()),
            "size": float(np.mean(np.array(sizes)[st])), "loss_db": float(loss[st].mean()),
            "loss_p95": float(np.percentile(loss[st], 95)), "roll_miss_max": float(roll.max()),
            "audit_frac": audits / max(1, st.sum()), "h_mean": float(np.mean(hs)) if hs else None, "h_max": float(np.max(hs)) if hs else None, "clip_top": int(policy.get("clip_top", 0)), "n_steps": int(st.sum())}


def static_threshold(net, D, idx, alpha):
    """split-conformal threshold on teacher-forced calibration stream (prev = true previous best)."""
    pv, first = prev_true(D)
    keep = idx[~first[idx]]
    p = batch_proba(net, D, keep, pv[keep])
    return qhat(lac_score(p, D["good"][keep]), alpha)


def closed_loop_threshold(net, D, idx, alpha, lam0, iters=6):
    """fixed-point calibration on closed-loop rollouts of the calibration passes (labels known offline):
    roll out with lam, collect the scores met along the self-generated trajectory, set lam = conformal quantile."""
    # The fixed point is bistable (small lam -> error cascades -> large scores), so instead search a grid of lam
    # for the smallest value whose closed-loop calibration miss rate, with the (n+1) finite-sample correction over
    # steps, is <= alpha (closed-loop empirical risk control; heuristic because steps within a pass are dependent).
    idx = idx[np.lexsort((D["t"][idx], D["seq"][idx]))]
    hist = []
    chosen = 1.0
    for lam in np.r_[np.linspace(0.5, 0.95, 19), 0.97, 0.99, 1.0][::-1]:
        r = run_stream(net, D, idx, {"kind": "static", "lam0": lam}, np.random.default_rng(0))
        n = r["n_steps"]
        adj = (n * r["miss"] + 1) / (n + 1)
        hist.append([float(lam), r["miss"], r["size"]])
        if adj <= alpha:
            chosen = float(lam)
        else:
            break  # fixed-sequence: stop at the first failure going from large to small sets
    return chosen, hist


def transition_matrix(D, mask):
    T = np.ones((NB, NB)) * 1e-3
    pv, first = prev_true(D)
    ix = np.where(mask & ~first)[0]
    np.add.at(T, (pv[ix], D["best"][ix]), 1)
    return T / T.sum(1, keepdims=True)


def setup(setting, seed):
    """train the model and calibrate every policy for one (setting, seed); returns a context dict."""
    typ, spec = setting.split(":")
    if typ == "within":
        sc = int(spec)
        D = load(sc); Dt = D
        rng0 = np.random.default_rng(seed)
        ps = np.unique(D["seq"]); rng0.shuffle(ps)
        n = len(ps); ntr = max(1, round(.5 * n)); nva = max(1, round(.1 * n)); nca = max(1, round(.15 * n))
        tr = np.isin(D["seq"], ps[:ntr]); va = np.isin(D["seq"], ps[ntr:ntr + nva])
        ca = np.isin(D["seq"], ps[ntr + nva:ntr + nva + nca]); te_mask = np.isin(D["seq"], ps[ntr + nva + nca:])
    else:
        a, b = [int(x) for x in spec.split("->")]
        D = load(a); Dt = load(b)
        rng0 = np.random.default_rng(seed)
        ps = np.unique(D["seq"]); rng0.shuffle(ps)
        n = len(ps); ntr = max(1, round(.6 * n)); nva = max(1, round(.15 * n))
        tr = np.isin(D["seq"], ps[:ntr]); va = np.isin(D["seq"], ps[ntr:ntr + nva]); ca = np.isin(D["seq"], ps[ntr + nva:])
        te_mask = np.ones(len(Dt["best"]), bool)
    pvD, _ = prev_true(D)
    net = _train_net(temporal_X(D, pvD)[tr], D["best"][tr], temporal_X(D, pvD)[va], D["best"][va], seed)
    trans = transition_matrix(D, tr)
    ca_idx = np.where(ca)[0]
    lam_static = static_threshold(net, D, ca_idx, ALPHA)
    lam_cl, cl_hist = closed_loop_threshold(net, D, ca_idx, ALPHA, lam_static)
    # eta chosen on the validation passes of the training scenario (oracle-feedback ACI, closest to target, then smallest size)
    va_idx = np.where(va)[0]
    best_eta, best_key = ETAS[0], None
    for eta in ETAS:
        r = run_stream(net, D, va_idx, {"kind": "aci_oracle", "eta": eta, "lam0": lam_static}, np.random.default_rng(0))
        key = (abs(r["miss"] - ALPHA) > 0.02, r["size"])
        if best_key is None or key < best_key:
            best_eta, best_key = eta, key
    # Transition-aware APS (SCP-ETP-like). For each gamma, the threshold is the split-conformal
    # quantile on teacher-forced calibration passes (as in SCP-ETP) -> etp_static; and a closed-loop-calibrated
    # threshold (fixed sequence over quantile levels on calibration passes) -> etp_cl. gamma is chosen on the
    # VALIDATION passes in closed loop (smallest overhead with val miss <= alpha + 0.02, else smallest miss).
    pvc, firstc = prev_true(D)
    kc = ca_idx[~firstc[ca_idx]]
    pc = batch_proba(net, D, kc, pvc[kc])
    o = np.argsort(-pc, 1)
    cs = np.empty_like(pc); np.put_along_axis(cs, o, np.cumsum(np.take_along_axis(pc, o, 1), 1), 1)
    ca_sorted = ca_idx[np.lexsort((D["t"][ca_idx], D["seq"][ca_idx]))]
    va_sorted = va_idx[np.lexsort((D["t"][va_idx], D["seq"][va_idx]))]
    cand_tf, cand_cl = [], []
    for g in [0.0, 0.02, 0.05, 0.1, 0.2]:
        s = cs + g * (-np.log(trans[pvc[kc]] + 1e-6))
        sc_ = np.where(D["good"][kc], s, np.inf).min(1)
        thr_tf = qhat(sc_, ALPHA)
        thr_cl = None
        for lev in [0.999, 0.995, 0.99, 0.98, 0.97, 0.95, 0.93, 0.9, 0.85, 0.8]:
            thr = float(np.quantile(sc_[np.isfinite(sc_)], lev))
            r = run_stream(net, D, ca_sorted, {"kind": "etp", "gamma": g, "thr": thr}, np.random.default_rng(0), trans)
            if (r["n_steps"] * r["miss"] + 1) / (r["n_steps"] + 1) <= ALPHA:
                thr_cl = thr
            else:
                break
        if thr_cl is None:
            thr_cl = float(sc_[np.isfinite(sc_)].max())
        for thr, lst in ((thr_tf, cand_tf), (thr_cl, cand_cl)):
            rv = run_stream(net, D, va_sorted, {"kind": "etp", "gamma": g, "thr": thr}, np.random.default_rng(0), trans)
            lst.append((rv["miss"] > ALPHA + 0.02, rv["overhead_steps"] if rv["miss"] <= ALPHA + 0.02 else rv["miss"], g, thr))
    etp = min(cand_tf)[2:]
    etp_cl = min(cand_cl)[2:]
    te_idx = np.where(te_mask)[0]
    te_idx = te_idx[np.lexsort((Dt["t"][te_idx], Dt["seq"][te_idx]))]
    base = {"setting": setting, "seed": seed, "alpha": ALPHA, "eta": best_eta, "lam_static": float(lam_static),
            "lam_closed_loop": float(lam_cl), "cl_hist": cl_hist,
            "etp_gamma": etp[0], "etp_cl_gamma": etp_cl[0], "n_test_steps": int(len(te_idx)),
            "n_passes": {"train": int(len(np.unique(D["seq"][tr]))), "val": int(len(np.unique(D["seq"][va]))),
                         "cal": int(len(np.unique(D["seq"][ca]))), "test": int(len(np.unique(Dt["seq"][te_mask])))}}
    return dict(D=D, Dt=Dt, net=net, trans=trans, tr=tr, va=va, ca=ca, ca_idx=ca_idx, va_idx=va_idx, te_idx=te_idx,
                lam_static=lam_static, lam_cl=lam_cl, best_eta=best_eta, etp=etp, etp_cl=etp_cl, base=base)


def main():
    global NREP
    out, setting = sys.argv[1], sys.argv[2]
    NSEED = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    NREP = int(sys.argv[4]) if len(sys.argv) > 4 else 20
    done = set()
    if os.path.exists(out):
        for l in open(out):
            r = json.loads(l)
            done.add((r["setting"], r["seed"]))
    for seed in range(NSEED):
        if (setting, seed) in done:
            continue
        t0 = time.time()
        C = setup(setting, seed)
        D, Dt, net, trans, te_idx = C["D"], C["Dt"], C["net"], C["trans"], C["te_idx"]
        lam_static, lam_cl, best_eta, etp, etp_cl, base = (C[k] for k in ("lam_static", "lam_cl", "best_eta", "etp", "etp_cl", "base"))
        rows = []
        pols = [("static", {"kind": "static", "lam0": lam_static}),
                ("static_q", {"kind": "static", "lam0": lam_static, "quant": True}),
                ("static_cl", {"kind": "static", "lam0": lam_cl}),
                ("static_cl_q", {"kind": "static", "lam0": lam_cl, "quant": True}),
                ("aci_oracle", {"kind": "aci_oracle", "eta": best_eta, "lam0": lam_static}),
                ("etp_static", {"kind": "etp", "gamma": etp[0], "thr": etp[1]}),
                ("etp_cl", {"kind": "etp", "gamma": etp_cl[0], "thr": etp_cl[1]})]
        pols += [(f"top{K}", {"kind": "topK", "K": K}) for K in [1, 2, 4, 8]]
        pols += [(f"local_pm{h}", {"kind": "local", "h": h}) for h in [1, 2, 4]]
        for name, pol in pols:
            r = run_stream(net, Dt, te_idx, pol, np.random.default_rng(0), trans)
            rows.append(dict(base, policy=name, rep=0, **r))
        # audited IPW ACI: step eta*q (update variance matched to oracle ACI) and eta*sqrt(q) (faster, noisier);
        # each started from the teacher-forced (lam_static) and from the closed-loop threshold (lam_cl)
        variants = [(q, "q", False, lam_static, "") for q in QS] + [(q, "sq", False, lam_static, "_sq") for q in QS] \
            + [(q, "q", False, lam_cl, "_cl") for q in QS] + [(0.05, "q", True, lam_static, "_quant")]
        for q, sc_eta, quant, l0, tag in variants:
            step = best_eta * (q if sc_eta == "q" else np.sqrt(q))
            for rep in range(NREP):
                pol = {"kind": "aci_audit", "eta": step, "q": q, "lam0": l0, "quant": quant}
                r = run_stream(net, Dt, te_idx, pol, np.random.default_rng(100 + rep), trans)
                rows.append(dict(base, policy=f"audit_q{q}{tag}", rep=rep, **r))
        with open(out, "a") as fo:
            for r in rows:
                fo.write(json.dumps(r) + "\n")
        st = {r["policy"]: r for r in rows if r["rep"] == 0}
        print(f"{setting} seed{seed} eta={best_eta} static miss={st['static']['miss']:.3f} size={st['static']['size']:.2f} | "
              f"oracle miss={st['aci_oracle']['miss']:.3f} | audit0.05 miss={st['audit_q0.05']['miss']:.3f} ovh={st['audit_q0.05']['overhead_steps']:.2f} | "
              f"top1 miss={st['top1']['miss']:.3f} | {time.time()-t0:.0f}s", flush=True)
    print("E3_DONE", flush=True)


if __name__ == "__main__":
    main()
