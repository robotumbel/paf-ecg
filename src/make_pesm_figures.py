"""
make_pesm_figures.py  (CPU)

Figures of the PESM manuscript. No titles inside the figures and panel letters in
lower case, as the journal asks.

  Fig1 study design            Fig3 pooling rules, patient-clustered differences
  Fig2 beat window             Fig5 Grad-CAM faithfulness and occlusion
  Fig4 beats per patient (needs results/attention_external/scaling.csv)
Output: ../../paper/pesm_submission/figures/
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = "../../paper/pesm_submission/figures/"
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 600})
BLUE, ORANGE, GREY, GREEN = "#0072B2", "#D55E00", "#6b6b6b", "#009E73"


def save(fig, name):
    fig.savefig(OUT + name + ".png", bbox_inches="tight")
    plt.close(fig)


def letter(ax, s):
    ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=11, ha="right")


def fig1():
    fig, ax = plt.subplots(figsize=(7.0, 3.7))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 54)
    ax.axis("off")

    def box(x, y, w, h, t, c="#eef3f8", bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1",
                                    fc=c, ec="#444444", lw=0.8))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8,
                fontweight="bold" if bold else "normal", linespacing=1.3)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#444444"))

    box(0, 37, 23, 15, "PTB-XL\n9262 patients\nabout 10 beats each")
    box(0, 4, 23, 15, "PTB Diagnostic\n197 patients\nabout 228 beats each")
    box(28, 37, 24, 15, "Train on beats,\npatient-disjoint splits\n(random and official)")
    box(28, 4, 24, 15, "Apply unchanged\n(no retraining)")
    box(57, 14, 17, 28, "Pool beats\ninto one decision\n\nsingle beat\nmajority vote\nmean posterior\nattention", "#fdf0e4")
    for y, t in ((43, "Q1  Which pooling rule?"), (31.7, "Q2  How many beats?"),
                 (20.3, "Q3  Does it transfer?"), (9, "Q4  Detector or network?"),):
        box(79, y - 4.6, 21, 9.2, t.replace("  ", "\n", 1), "#e9f5ef")
        arrow(74.3, 28 + (y - 26) * 0.55, 78.6, y)
    arrow(23.3, 44.5, 27.6, 44.5)
    arrow(23.3, 11.5, 27.6, 11.5)
    arrow(40, 36.6, 40, 19.6)
    arrow(52.3, 43, 56.6, 37)
    arrow(52.3, 12, 56.6, 18)
    save(fig, "Fig1")


def fig2():
    X = np.load("data_fusion_fix/all_X.npy", mmap_mode="r")
    y = np.load("data_fusion_fix/all_y.npy")
    x = np.asarray(X[np.where(y == 4)[0][3], :, 1])
    t = np.linspace(-0.7, 1.1, 700)
    fig, ax = plt.subplots(figsize=(5.2, 2.4))
    for a, b, c, n in ((-0.06, 0.06, "#f6c7a8", "QRS"), (0.06, 0.16, "#cfe3f2", "ST"),
                       (0.16, 0.40, "#d3ead9", "T"), ):
        ax.axvspan(a, b, color=c, lw=0)
        ax.text((a + b) / 2, 1.05, n, ha="center", fontsize=8)
    ax.text(-0.38, 1.05, "PR and baseline", ha="center", fontsize=8)
    ax.text(0.75, 1.05, "late interval", ha="center", fontsize=8)
    ax.plot(t, x, color="k", lw=1)
    ax.set_xlabel("Time from R-peak (s)")
    ax.set_ylabel("Normalised amplitude")
    ax.set_xlim(-0.7, 1.1)
    save(fig, "Fig2")


def beats_curve():
    p = "results/attention_external/scaling.csv"
    if not os.path.exists(p):
        return print("Fig4 waits for", p)
    d = pd.read_csv(p)
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9))
    for a, db, l in zip(ax, ("PTB Diagnostic", "PTB-XL"), "ab"):
        for rule, c, m, n in (("mean", BLUE, "o", "Mean posterior"),
                              ("attention", ORANGE, "s", "Attention")):
            q = d[(d.database == db) & (d.rule == rule)]
            if db == "PTB-XL":
                q = q[q.k <= 13]              # ten-second records hold about ten beats
            g = q.groupby("k").macro_f1.agg(["mean", "std", "count"])
            se = (g["std"] / np.sqrt(g["count"])).fillna(0)
            a.fill_between(g.index, g["mean"] - se, g["mean"] + se, color=c, alpha=0.18, lw=0)
            a.plot(g.index, g["mean"], m + "-", color=c, ms=4, lw=1.2, label=n)
        a.set_xscale("log")
        ks = [1, 2, 5, 13, 35, 100, 200] if db != "PTB-XL" else [1, 2, 3, 5, 8, 13]
        a.set_xticks(ks, [str(k) for k in ks])
        a.minorticks_off()
        a.set_xlabel("Beats used per patient (at most)")
        letter(a, l)
    ax[0].set_ylabel("Macro-F1")
    ax[1].set_ylabel("Macro-F1")
    ax[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    save(fig, "Fig4")


def rule_differences():
    d = pd.read_csv("results/revision/clustered_tests.csv").set_index("comparison")
    names = {"CNN_(ours)": "Reference CNN", "CNN-LSTM": "CNN-LSTM", "ResNet1D": "ResNet1D",
             "Transformer": "Transformer", "InceptionTime": "InceptionTime", "xresnet1d50": "xresnet1d50"}
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1, 1, 1]})
    for a, o, l, xl in ((ax[0], "single", "a", "Mean posterior minus\nsingle beat (points)"),
                        (ax[1], "vote", "b", "Mean posterior minus\nmajority vote (points)")):
        for i, m in enumerate(names):
            r = d.loc["random splits | {} | mean vs {}".format(m, o)] * 100
            a.plot([r.lo, r.hi], [i, i], color=BLUE, lw=1.4)
            a.plot(r["diff"], i, "o", color=BLUE, ms=4)
        a.set_yticks(range(6), list(names.values()) if l == "a" else [""] * 6)
        a.set_xlabel(xl)
        letter(a, l)
    rows = [("random splits | CNN | attention vs ", "random splits"),
            ("official folds | CNN | attention vs ", "official folds")]
    ylab = []
    for i, (pre, s) in enumerate(rows):
        for j, (o, n) in enumerate((("single", "single beat"), ("vote", "vote"), ("paf", "mean"))):
            r, yy = d.loc[pre + o] * 100, i * 3.5 + j
            ax[2].plot([r.lo, r.hi], [yy, yy], color=ORANGE, lw=1.4)
            ax[2].plot(r["diff"], yy, "s", color=ORANGE, ms=4)
            ylab.append((yy, "vs {}, {}".format(n, s.split()[0])))
    ax[2].set_yticks([v for v, _ in ylab], [n for _, n in ylab])
    ax[2].set_xlabel("Attention minus\nother rule (points)")
    letter(ax[2], "c")
    for a in ax:
        a.axvline(0, color=GREY, lw=0.8, ls="--")
        a.invert_yaxis()
    fig.tight_layout()
    save(fig, "Fig3")


def fig5():
    c = pd.read_csv("results/xai_faithfulness/deletion_curves.csv")
    o = pd.read_csv("results/xai_faithfulness/occlusion.csv")
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.5))
    for a, k, l in zip(ax, ("MI", "NORM"), "ab"):
        q = c[c.cls == k]
        a.plot(100 * q.frac, q.drop_gradcam, "o-", color=ORANGE, ms=3, lw=1.2, label="Grad-CAM order")
        a.plot(100 * q.frac, q.drop_random, "s--", color=GREY, ms=3, lw=1.2, label="random order")
        a.set_xlabel("Samples removed (%)")
        a.set_ylabel("Drop in P({})".format(k))
        a.set_ylim(-0.005, 0.18)
        letter(a, l)
    ax[0].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 1.22))
    x = np.arange(5)
    for s, k, col in ((-0.2, "MI", ORANGE), (0.2, "NORM", BLUE)):
        ax[2].bar(x + s, o[o.cls == k].occlusion_drop, 0.4, color=col, label=k)
    ax[2].axhline(0, color="k", lw=0.6)
    ax[2].set_xticks(x, ["PR", "QRS", "ST", "T", "late"])
    ax[2].set_ylabel("Drop when interval\nis occluded")
    ax[2].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 1.22))
    letter(ax[2], "c")
    fig.tight_layout()
    save(fig, "Fig5")


if __name__ == "__main__":
    for f in (fig1, fig2, rule_differences, beats_curve, fig5):
        f()
