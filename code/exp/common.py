"""Shared code: data loading, features, pass/block splits, base beam predictors, conformal set builders.
All power values are relative (linear) units from the DeepSense 60 GHz phased array (64-beam codebook)."""
import numpy as np
import os
import torch, torch.nn as nn
import os
DCN_ROOT = os.environ.get("DCN_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
torch.set_num_threads(int(os.environ.get('NT', '4')))

ROOT = DCN_ROOT + r""
NB = 64
DELTA_DB = float(os.environ.get('DELTA_DB', '1.0'))  # a beam is "good" if within DELTA_DB of the best beam (TR 38.843-style KPI)


# ---------------------------------------------------------------- data
def load(sc):
    d = np.load(f"{ROOT}\\data\\proc\\sc{sc}.npz")
    D = {k: d[k] for k in d.files}
    PdB = 10 * np.log10(D["P"])
    D["PdB"] = PdB
    D["best"] = PdB.argmax(1)
    D["good"] = PdB >= PdB.max(1, keepdims=True) - DELTA_DB  # (N,64) bool
    D["pom"] = PdB.max(1) - np.median(PdB, 1)  # peak over median (dB): SNR proxy
    # local east/north metres of UE relative to BS
    lat0, lon0 = D["bs"]
    R = 6371000.0
    dn = np.radians(D["ue"][:, 0] - lat0) * R
    de = np.radians(D["ue"][:, 1] - lon0) * R * np.cos(np.radians(lat0))
    D["en"] = np.stack([de, dn], 1)
    # passes are defined by time gaps, not by the dataset's "seq" column (in sc23 several
    # seq values are 0.25-2 s apart, i.e. one flight split into several seqs; seq sizes 1..1464)
    D["seq_orig"] = D["seq"]
    assert np.all(np.diff(D["t"]) >= 0), "time stamps must be sorted"
    D["seq"] = np.cumsum(np.r_[True, np.diff(D["t"]) > PASS_GAP_S])
    # drop features that are not finite everywhere (speed_kmph is missing in every pass of sc32/33/34)
    for k in ("speed_kmph", "height"):
        if k in D and not np.all(np.isfinite(D[k])):
            del D[k]
    return D


PASS_GAP_S = 5.0


SETB = {8: np.arange(4, 64, 8), 16: np.arange(2, 64, 4)}


def features(D, kind):
    if kind.startswith("B"):  # BM-Case1: measured Set B powers -> predict Set A best
        idx = SETB[int(kind[1:])]
        x = D["PdB"][:, idx]
        return np.concatenate([x - x.max(1, keepdims=True), x.max(1, keepdims=True) - np.median(x, 1, keepdims=True)], 1)
    if kind == "POS":  # position-aided (site-specific)
        de, dn = D["en"][:, 0], D["en"][:, 1]
        r = np.hypot(de, dn)
        th = np.arctan2(dn, de)
        f = [de, dn, r, np.sin(th), np.cos(th)]
        if "height" in D:
            h = D["height"]
            f += [h, np.arctan2(h, r + 1e-6)]
        return np.stack(f, 1)
    raise ValueError(kind)


# ---------------------------------------------------------------- splits
def blocks_of(seq, size=20):
    """block id per sample: consecutive chunks of `size` samples inside each pass."""
    bid = np.zeros(len(seq), int)
    nxt = 0
    for s in np.unique(seq):
        ix = np.where(seq == s)[0]
        b = np.arange(len(ix)) // size
        bid[ix] = b + nxt
        nxt += b.max() + 1
    return bid


def pass_split(seq, seed, f_train=0.55, f_val=0.12):
    """passes -> train / val / eval (cal+test drawn later from eval passes)."""
    rng = np.random.default_rng(seed)
    ps = np.unique(seq)
    rng.shuffle(ps)
    n = len(ps)
    ntr = max(1, int(round(f_train * n)))
    nva = max(1, int(round(f_val * n)))
    tr, va, ev = ps[:ntr], ps[ntr:ntr + nva], ps[ntr + nva:]
    return np.isin(seq, tr), np.isin(seq, va), np.isin(seq, ev)


def cal_test_blocks(seq, ev_mask, rng, size=20, guard=3, unit="block"):
    """random 50/50 split of eval units into calibration and test; `guard` samples at each block edge dropped."""
    ix = np.where(ev_mask)[0]
    if unit == "pass":
        u = seq[ix]
        keep = np.ones(len(ix), bool)
    else:
        b = blocks_of(seq[ix], size)
        pos = np.zeros(len(ix), int)
        for v in np.unique(b):
            w = np.where(b == v)[0]
            pos[w] = np.arange(len(w))
            lens = len(w)
            pos[w] = np.minimum(pos[w], lens - 1 - np.arange(len(w)))
        keep = pos >= guard
        u = b
    units = np.unique(u)
    pick = rng.permutation(units)[: len(units) // 2]
    is_cal = np.isin(u, pick)
    return ix[keep & is_cal], ix[keep & ~is_cal]


# ---------------------------------------------------------------- base model
class MLP(nn.Module):
    def __init__(self, d, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, NB))

    def forward(self, x):
        return self.net(x)


def fit_predict(Xtr, ytr, Xva, yva, Xall, seed, epochs=300, lr=3e-3, wd=1e-4):
    """train MLP with early stopping on val NLL, temperature-scale on val; return probs for Xall and T."""
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    f = lambda X: torch.tensor((X - mu) / sd, dtype=torch.float32)
    xt, yt, xv, yv = f(Xtr), torch.tensor(ytr), f(Xva), torch.tensor(yva)
    m = MLP(Xtr.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
    best, best_state, bad = 1e9, None, 0
    ce = nn.CrossEntropyLoss()
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), 256):
            j = perm[i:i + 256]
            opt.zero_grad()
            ce(m(xt[j]), yt[j]).backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            v = ce(m(xv), yv).item()
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in m.state_dict().items()}
        else:
            bad += 1
            if bad >= 25:
                break
    m.load_state_dict(best_state)
    m.eval()
    with torch.no_grad():
        lv = m(xv)
        Ts = np.linspace(0.3, 5, 95)
        nll = [ce(lv / T, yv).item() for T in Ts]
        T = float(Ts[int(np.argmin(nll))])
        p = torch.softmax(m(f(Xall)) / T, 1).numpy()
    return p, T, ep


# ---------------------------------------------------------------- conformal scores ("any good beam" label)
def order_of(p):
    return np.argsort(-p, 1)


def rank_score(p, good):
    """rank (1-based) of the highest-ranked good beam: TopK set of size >= score covers."""
    o = order_of(p)
    g = np.take_along_axis(good, o, 1)
    return g.argmax(1) + 1


def lac_score(p, good):
    return np.where(good, 1 - p, np.inf).min(1)


def aps_score(p, good):
    o = order_of(p)
    cs = np.cumsum(np.take_along_axis(p, o, 1), 1)
    g = np.take_along_axis(good, o, 1)
    return np.where(g, cs, np.inf).min(1)


def raps_score(p, good, lam=0.01, kreg=2):
    o = order_of(p)
    ps = np.take_along_axis(p, o, 1)
    cs = np.cumsum(ps, 1) + lam * np.maximum(np.arange(1, NB + 1) - kreg, 0)[None]
    g = np.take_along_axis(good, o, 1)
    return np.where(g, cs, np.inf).min(1)


def qhat(scores, alpha):
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return np.inf
    return np.sort(scores)[k - 1]


def set_sizes(p, method, thr, lam=0.01, kreg=2):
    """size of the conformal set (all methods produce top-ranked sets, so the set is TopK with K=size)."""
    o = order_of(p)
    ps = np.take_along_axis(p, o, 1)
    if method == "rank":
        k = np.full(len(p), thr)
    elif method == "lac":
        k = (1 - ps <= thr + 1e-12).sum(1)
    elif method == "aps":
        cs = np.cumsum(ps, 1)
        k = (cs <= thr + 1e-12).sum(1)  # consistent with aps_score: covered iff a good beam has cs <= thr
    elif method == "raps":
        cs = np.cumsum(ps, 1) + lam * np.maximum(np.arange(1, NB + 1) - kreg, 0)[None]
        k = (cs <= thr + 1e-12).sum(1)
    elif method == "topp":  # cumulative probability threshold (Hiam et al. 2026), smallest set with mass >= thr
        cs = np.cumsum(ps, 1)
        k = (cs < thr).sum(1) + 1
    else:
        raise ValueError(method)
    return np.clip(np.asarray(k, int), 0, NB)


QK = np.array([1, 2, 4, 8, 16, 32, 64])


def quantise(k):
    """round set size up to a configurable CSI-RS resource-set size (superset -> coverage preserved)."""
    k = np.maximum(k, 1)
    return QK[np.searchsorted(QK, k)]


def evaluate(p, D, idx, k):
    """miss (no beam within DELTA_DB in the top-k set), exact miss, power loss of best swept beam (dB)."""
    o = order_of(p[idx])
    k = np.maximum(np.asarray(k), 1)
    mask = np.arange(NB)[None] < k[:, None]
    g = np.take_along_axis(D["good"][idx], o, 1)
    pw = np.take_along_axis(D["PdB"][idx], o, 1)
    best_in = np.where(mask, pw, -np.inf).max(1)
    loss = D["PdB"][idx].max(1) - best_in
    miss = ~(g & mask).any(1)
    ex = np.take_along_axis((np.arange(NB)[None] == D["best"][idx][:, None]), o, 1)
    exact_miss = ~(ex & mask).any(1)
    return miss.mean(), exact_miss.mean(), float(np.mean(k)), float(np.mean(loss)), float(np.percentile(loss, 95))
