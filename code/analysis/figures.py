"""All result figures for paper 15 (DCN). Times New Roman, >= 7 pt at inserted width (single column 3.5 in,
double column 7.16 in), Okabe-Ito palette, PNG 600 dpi + LZW TIFF 600 dpi. Output: <DCN_ROOT>\\figures\\.
Every number comes from the result files; nothing is typed by hand."""
import json, os, sys, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from PIL import Image
import os
DCN_ROOT = os.environ.get("DCN_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))

W = DCN_ROOT + r""
R = os.path.join(W, "results")
OUT = os.path.join(W, "figures")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(W, "code", "exp"))

plt.rcParams.update({"pdf.fonttype": 42, "font.family": "Times New Roman", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
                     "lines.linewidth": 1.0, "mathtext.fontset": "stix", "savefig.dpi": 600})
OI = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
SC_ORDER = [8, 9, 23, 31, 32, 33, 34]
SC_LABEL = {8: "S8", 9: "S9", 23: "S23 (UAV)", 31: "S31", 32: "S32 (day)", 33: "S33 (night)", 34: "S34"}
SET_LABEL = {"within:8": "S8", "within:23": "S23", "within:32": "S32", "within:33": "S33", "within:34": "S34",
             "shift:32->33": "S32→S33", "shift:33->32": "S33→S32", "shift:32->34": "S32→S34"}
POL = {  # short names used in text, legends and tables
    "static": ("Split CP (open-loop cal.)", OI[0], "s"),
    "static_cl": ("Split CP (closed-loop cal.)", OI[5], "o"),
    "aci_oracle": ("ACI, full feedback (oracle)", OI[7], "P"),
    "top2": ("Top-2", OI[1], "^"),
    "local_pm2": ("Local ±2", OI[2], "v"),
    "etp_static": ("SCP-ETP-like", OI[0], "x"),
    "audit_q0.05_sq": ("Audited ACI (model only)", OI[7], "D"),
    "hyb_h2": ("Hybrid, fixed radius 2", OI[3], "*"),
    "hyb_aud_q0.05": ("Hybrid, audited (proposed)", OI[6], "*"),
}


def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p + ".png", dpi=600, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(p + ".pdf", bbox_inches="tight", pad_inches=0.02)  # vector copy for submission (fonts embedded, Type 42)
    fig.savefig(p + ".tmp.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
    Image.open(p + ".tmp.png").convert("RGB").save(p + ".tif", compression="tiff_lzw", dpi=(600, 600))
    os.replace(p + ".tmp.png", p + ".png")
    plt.close(fig)
    print("saved", name)


# ------------------------------------------------------------- Fig. 2 data profile
def fig_profile():
    from common import load
    rows = {}
    for sc in SC_ORDER:
        D = load(sc)
        rows[sc] = {"n_good": D["good"].sum(1), "pom": D["pom"],
                    "gap": np.sort(D["PdB"], 1)[:, -1] - np.sort(D["PdB"], 1)[:, -2],
                    "N": int(len(D["best"])), "passes": int(len(np.unique(D["seq"])))}
    json.dump({str(k): {"N": v["N"], "passes": v["passes"], "n_good_med": float(np.median(v["n_good"])),
                        "pom_med": float(np.median(v["pom"])), "gap_med": float(np.median(v["gap"]))}
               for k, v in rows.items()}, open(os.path.join(R, "data_profile_v2.json"), "w"), indent=1)
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.0))
    pos = np.arange(len(SC_ORDER))
    for j, (key, lab) in enumerate([("n_good", "Beams within 1 dB of best"), ("pom", "Peak-over-median power (dB)")]):
        bp = ax[j].boxplot([rows[s][key] for s in SC_ORDER], positions=pos, widths=0.55, showfliers=False,
                           patch_artist=True, medianprops=dict(color=OI[6], lw=1.0))
        for b in bp["boxes"]:
            b.set(facecolor="#dddddd", lw=0.6)
        ax[j].set_xticks(pos, [SC_LABEL[s] for s in SC_ORDER], rotation=30, ha="right")
        ax[j].set_ylabel(lab)
        ax[j].text(-0.02, 1.04, "(a)" if j == 0 else "(b)", transform=ax[j].transAxes, fontweight="bold", ha="right")
    ax[0].set_yscale("log", base=2); ax[0].set_yticks([1, 2, 4, 8, 16, 32, 64], [1, 2, 4, 8, 16, 32, 64])
    fig.tight_layout()
    save(fig, "fig2_data_profile")


# ------------------------------------------------------------- Fig. 3 E1 validity and Fig. 4 efficiency
def fig_e1():
    S = json.load(open(os.path.join(R, "e1v3_summary.json")))
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.3), sharey=True)
    meths = (("cal_topK_q", "o", OI[5], "Calibrated top-K"), ("lac_q", "s", OI[1], "LAC"), ("aps_q", "^", OI[3], "APS"))
    jit = np.random.default_rng(0)
    for j, d in enumerate((1.0, 0.5)):
        for g, alpha in enumerate((0.01, 0.02, 0.05)):
            for k, (m, mk, c, lab) in enumerate(meths):
                ys = [e[m]["miss"][0] / alpha for e in S if e["delta_db"] == d and e["alpha"] == alpha and m in e]
                xs = g + (k - 1) * 0.25 + jit.uniform(-0.06, 0.06, len(ys))
                ax[j].scatter(xs, ys, s=8, marker=mk, facecolor="none", edgecolor=c, lw=0.6,
                              label=lab if g == 0 else None, clip_on=False)
        ax[j].axhline(1.0, color=OI[6], lw=0.8, ls="--")
        ax[j].set_xticks([0, 1, 2], ["α = 0.01", "α = 0.02", "α = 0.05"])
        ax[j].set_title(f"Good beam: within {d:g} dB of the best")
        ax[j].set_ylim(0, 3.1)
        ax[j].text(-0.1, 1.03, "(a)" if j == 0 else "(b)", transform=ax[j].transAxes, fontweight="bold")
    ax[0].set_ylabel("Test miss rate / α")
    ax[1].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, "fig3_offline_validity")

    # efficiency: calibrated K vs oracle fixed K at alpha 0.05, delta 0.5, block unit
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.0), sharey=True)
    for j, kind in enumerate(("B8", "B16", "POS")):
        cells = {e["sc"]: e for e in S if e["delta_db"] == 0.5 and e["alpha"] == 0.05 and e["kind"] == kind and e["unit"] == "block"}
        x = np.arange(len(SC_ORDER))
        ok = [cells[s]["oracle_fixed_K"] or 64 for s in SC_ORDER]
        ck = [cells[s]["cal_topK_q"]["size"] for s in SC_ORDER]
        lq = [cells[s]["lac_q"]["size"] for s in SC_ORDER]
        ax[j].bar(x - 0.27, ok, 0.27, color="#bbbbbb", label="Best fixed K (chosen on test)")
        ax[j].bar(x, [c[0] for c in ck], 0.27, color=OI[5], label="Calibrated top-K",
                  yerr=[[c[0] - c[1] for c in ck], [c[2] - c[0] for c in ck]], error_kw=dict(lw=0.5, capsize=1))
        ax[j].bar(x + 0.27, [c[0] for c in lq], 0.27, color=OI[1], label="LAC")
        ax[j].set_xticks(x, [SC_LABEL[s].split()[0] for s in SC_ORDER], rotation=0)
        ax[j].set_yscale("log", base=2); ax[j].set_yticks([1, 2, 4, 8, 16], [1, 2, 4, 8, 16])
        ax[j].set_title({"B8": "Set B = 8 beams", "B16": "Set B = 16 beams", "POS": "Position only"}[kind])
        ax[j].text(-0.1, 1.04, "(" + "abc"[j] + ")", transform=ax[j].transAxes, fontweight="bold")
    ax[0].set_ylabel("Beams swept (Set A of 64)")
    ax[0].legend(frameon=False, loc="upper left", fontsize=6.5)
    fig.tight_layout()
    save(fig, "fig4_offline_efficiency")


# ------------------------------------------------------------- Fig. 5 closed-loop failure (E3 v2)
def fig_closed_loop():
    e3 = json.load(open(os.path.join(R, "e3_summary.json")))
    sets = ["within:8", "within:23", "within:32", "within:33", "within:34"]
    pols = ["static", "static_cl", "aci_oracle", "top2"]
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    x = np.arange(len(sets)); w = 0.2
    for k, p in enumerate(pols):
        v = [e3[f"{s}|{p}"]["miss"] for s in sets]
        ax.bar(x + (k - 1.5) * w, [a[0] for a in v], w, color=POL[p][1], label=POL[p][0],
               yerr=[[a[0] - a[1] for a in v], [a[2] - a[0] for a in v]], error_kw=dict(lw=0.5, capsize=1))
    ax.axhline(0.10, color=OI[6], lw=0.8, ls="--")
    ax.text(-0.45, 0.105, "α = 0.10", ha="left", va="bottom", color=OI[6], fontsize=7)
    ax.set_xticks(x, [SET_LABEL[s] for s in sets]); ax.set_ylabel("Miss rate during tracking")
    ax.legend(frameon=False, fontsize=6.5, loc="upper right", ncol=1)
    ax.set_ylim(0, 0.42)
    fig.tight_layout()
    save(fig, "fig5_closed_loop")


# ------------------------------------------------------------- Fig. 6 main trade-off (E5)
def fig_tradeoff():
    S = json.load(open(os.path.join(R, "e5_summary.json")))
    pols = ["static_cl", "top2", "local_pm2", "etp_static", "audit_q0.05_sq", "hyb_h2", "hyb_aud_q0.05"]
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.6), sharey=False)
    for j, (title, sets) in enumerate((("Same site and conditions", [s for s in SET_LABEL if s.startswith("within")]),
                                       ("Day/night and cross-site shift", [s for s in SET_LABEL if s.startswith("shift")]))):
        for p in pols:
            xs = [S[f"{s}|{p}"]["overhead_steps"][0] for s in sets]
            ys = [S[f"{s}|{p}"]["miss"][0] for s in sets]
            lab, c, mk = POL[p]
            ax[j].scatter(xs, ys, s=22 if mk == "*" else 12, marker=mk, color=c, label=lab, lw=0.8, clip_on=False,
                          zorder=3 if p.startswith("hyb") else 2)
        ax[j].axhline(0.10, color=OI[6], lw=0.8, ls="--")
        ax[j].set_xscale("log"); ax[j].set_xticks([1, 2, 4, 8, 16, 32, 64], [1, 2, 4, 8, 16, 32, 64])
        ax[j].set_xlim(0.9, 64); ax[j].set_xlabel("Beams swept per step (mean)")
        ax[j].set_ylabel("Miss rate"); ax[j].set_title(title)
        ax[j].text(-0.12, 1.03, "(a)" if j == 0 else "(b)", transform=ax[j].transAxes, fontweight="bold")
    ax[0].set_ylim(0, 0.4); ax[1].set_ylim(0, 1.0)
    h, l = ax[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig6_tradeoff")


# ------------------------------------------------------------- Fig. 7 audit-rate sensitivity (E5)
def fig_audit_rate():
    S = json.load(open(os.path.join(R, "e5_summary.json")))
    qs = [0.02, 0.05, 0.1]
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.0))
    for regime, ls, sets in (("same site", "-", [s for s in SET_LABEL if s.startswith("within")]),
                             ("shift", "--", [s for s in SET_LABEL if s.startswith("shift")])):
        m = [np.mean([S[f"{s}|hyb_aud_q{q}"]["miss"][0] for s in sets]) for q in qs]
        w = [max(S[f"{s}|hyb_aud_q{q}"]["miss_worst_seed"] for s in sets) for q in qs]
        o = [np.mean([S[f"{s}|hyb_aud_q{q}"]["overhead_steps"][0] for s in sets]) for q in qs]
        ax[0].plot(qs, m, ls, marker="o", ms=3, color=OI[6], label=f"Mean, {regime}")
        ax[0].plot(qs, w, ls, marker="^", ms=3, color=OI[0], label=f"Worst seed, {regime}")
        ax[1].plot(qs, o, ls, marker="o", ms=3, color=OI[5], label=regime)
    ax[0].axhline(0.10, color="0.5", lw=0.7, ls=":")
    for a, lab in ((ax[0], "Miss rate"), (ax[1], "Beams swept per step")):
        a.set_xscale("log"); a.set_xticks(qs, ["0.02", "0.05", "0.10"]); a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); a.set_xlabel("Audit probability q"); a.set_ylabel(lab)
    ax[0].legend(frameon=False, fontsize=6.5); ax[1].legend(frameon=False)
    for j in range(2):
        ax[j].text(-0.12, 1.03, "(" + "ab"[j] + ")", transform=ax[j].transAxes, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig7_audit_rate")


# ------------------------------------------------------------- Fig. 8 time trace under shift
def fig_trace():
    T = json.load(open(os.path.join(R, "trace_shift_32_33.json")))
    fig, ax = plt.subplots(2, 1, figsize=(3.5, 3.0), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    win = 100
    for p in ("static_cl", "top2", "local_pm2", "hyb_aud_q0.05"):
        tr = np.array(T[p]["trace"])
        e = tr[:, 1]
        roll = np.convolve(e, np.ones(win) / win, "valid")
        ax[0].plot(np.arange(len(roll)) + win, roll, color=POL[p][1], label=POL[p][0], lw=0.8)
    ax[0].axhline(0.10, color=OI[6], lw=0.7, ls="--")
    ax[0].set_ylabel(f"Rolling miss ({win} steps)"); ax[0].legend(frameon=False, fontsize=6.5, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    tr = np.array(T["hyb_aud_q0.05"]["trace"])
    ax[1].plot(np.arange(len(tr)), tr[:, 3], color=OI[6], lw=0.8)
    ax[1].set_ylabel("Local radius $h_t$"); ax[1].set_xlabel("Tracking step (night test passes, S33)")
    ax[0].text(-0.16, 1.18, "(a)", transform=ax[0].transAxes, fontweight="bold")
    ax[1].text(-0.16, 1.02, "(b)", transform=ax[1].transAxes, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig8_trace")


if __name__ == "__main__":
    which = sys.argv[1:] or ["profile", "e1", "closed", "trade", "audit", "trace"]
    for w in which:
        {"profile": fig_profile, "e1": fig_e1, "closed": fig_closed_loop, "trade": fig_tradeoff,
         "audit": fig_audit_rate, "trace": fig_trace}[w]()
