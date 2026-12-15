import numpy as np, json, sys
out={}
for sc in sys.argv[1:]:
    d=np.load(f"data/proc/sc{sc}.npz"); P=d["P"]; b=d["beam"]; s=d["seq"]
    Ps=np.sort(P,1)[:,::-1]
    gap=10*np.log10(Ps[:,0]/Ps[:,1]); snr=10*np.log10(Ps[:,0]/np.median(P,1))
    lens=np.bincount(np.unique(s,return_inverse=True)[1])
    # how many beams within 1 dB of best
    w1=(10*np.log10(P/Ps[:,[0]])>=-1).sum(1)
    db=np.abs(np.diff(b))[np.diff(s)==0]
    dt=np.diff(d["t"])[np.diff(s)==0]
    out[sc]=dict(N=int(len(b)),passes=int(len(lens)),pass_len_med=float(np.median(lens)),pass_len_min=int(lens.min()),pass_len_max=int(lens.max()),
      beams_used=int(len(np.unique(b))),gap_db_med=float(np.median(gap)),peak_over_median_db_med=float(np.median(snr)),
      peak_over_median_db_p10=float(np.percentile(snr,10)),n_within_1db_med=float(np.median(w1)),n_within_1db_mean=float(w1.mean()),
      beam_change_frac=float((db>0).mean()),beam_jump_p95=float(np.percentile(db,95)),dt_med=float(np.median(dt)))
    print(sc,json.dumps(out[sc]))
json.dump(out,open("results/data_profile.json","w"),indent=1)
