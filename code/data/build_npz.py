"""Compile one DeepSense scenario into data/proc/scN.npz:
P (N,64) received power (linear, relative units), beam (N,) ground-truth index 0..63 (argmax of P, checked
against the csv label), seq (N,) pass id, t (N,) time in s within the day, ue (N,2) lat/lon,
bs (2,) lat/lon, extra fields (scenario 23: altitude, speed, height, distance).
usage: python build_npz.py <scenario> [<scenario> ...]
"""
import ast, glob, json, os, sys
import numpy as np
import pandas as pd
import os
DCN_ROOT = os.environ.get("DCN_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))

RAW = DCN_ROOT + r"\data\raw"
OUT = DCN_ROOT + r"\data\proc"


def read_vec(path):
    return np.loadtxt(path, dtype=float).ravel()


def parse_t(s):
    # "['16-58-42-142']" -> seconds of day; "['22-11-14-250']" -> 22:11:14.250
    v = ast.literal_eval(s)[0] if isinstance(s, str) and s.startswith("[") else s
    v = str(v)
    if ":" in v:  # "01:22:30-405771" (microseconds)
        hms, us = v.split("-")
        h, m, sec = [float(x) for x in hms.split(":")]
        return h * 3600 + m * 60 + sec + float(us) / 1e6
    h, m, sec, ms = [float(x) for x in v.split("-")]
    return h * 3600 + m * 60 + sec + ms / 1000.0


def build(sc):
    csvs = [c for c in glob.glob(os.path.join(RAW, f"scenario{sc}", "**", "*.csv"), recursive=True)]
    csvs = [c for c in csvs if os.path.basename(c).lower().startswith("scenario")]
    assert len(csvs) == 1, csvs
    csv = csvs[0]
    base = os.path.dirname(csv)
    df = pd.read_csv(csv)
    df.columns = [c.strip() for c in df.columns]
    pcol = [c for c in df.columns if "pwr" in c][0]
    P = np.stack([read_vec(os.path.join(base, p)) for p in df[pcol]])
    assert P.shape[1] == 64, P.shape
    good = np.isfinite(P).all(1) & (P > 0).all(1)
    n_dropped = int((~good).sum())
    df = df.loc[good].reset_index(drop=True)
    P = P[good]
    bcol = "unit1_beam_index" if "unit1_beam_index" in df.columns else "unit1_beam"
    beam_csv = df[bcol].to_numpy().astype(int)
    beam = P.argmax(1)
    # csv labels may be 1-based
    off = int(np.round(np.median(beam_csv - beam)))
    agree = float(np.mean(beam_csv - off == beam))
    ue_col = "unit2_loc_cal" if "unit2_loc_cal" in df.columns else "unit2_loc"
    def loc(p):
        f = os.path.join(base, p)
        return read_vec(f)[:2] if os.path.exists(f) else np.array([np.nan, np.nan])
    ue = np.stack([loc(p) for p in df[ue_col]])
    bs = read_vec(os.path.join(base, df["unit1_loc"].iloc[0]))[:2]
    tcol = "time_stamp[UTC]" if "time_stamp[UTC]" in df.columns else "time_stamp"
    t = np.array([parse_t(s) for s in df[tcol]])
    seq = df["seq_index"].to_numpy().astype(int)
    extra = {}
    for c in ["unit2_altitude", "unit2_speed", "unit2_height", "unit2_distance"]:
        if c in df.columns and df[c].dtype == object:
            extra[c.replace("unit2_", "")] = np.array([read_vec(os.path.join(base, p))[0] for p in df[c]])
    if "unit2_spd_over_grnd_kmph" in df.columns:
        extra["speed_kmph"] = df["unit2_spd_over_grnd_kmph"].to_numpy(float)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, f"sc{sc}.npz"), P=P, beam=beam, beam_csv=beam_csv, seq=seq, t=t,
                        ue=ue, bs=bs, **extra)
    info = {"scenario": sc, "N": int(len(df)), "n_dropped_nan_or_nonpositive": n_dropped, "n_seq": int(len(np.unique(seq))),
            "label_offset": off, "label_agreement": agree,
            "ue_nan_frac": float(np.isnan(ue).any(1).mean()), "ue_col": ue_col,
            "extra": list(extra)}
    print(json.dumps(info), flush=True)
    return info


if __name__ == "__main__":
    res = [build(int(s)) for s in sys.argv[1:]]
    path = os.path.join(OUT, "build_log.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update({str(r["scenario"]): r for r in res})
    json.dump(old, open(path, "w"), indent=1)
