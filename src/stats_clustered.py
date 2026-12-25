"""
stats_clustered.py  (CPU)

Patient-clustered paired tests between two pooling rules. Pooling discordant
patients over seeds, as in stats_paf_bench.py, counts a patient once per seed in
which that patient is tested, and those decisions are not independent. Here each
patient contributes one value, the mean over seeds of (rule A correct minus rule
B correct), and is resampled or sign-flipped as a unit.

  sign-flip test : two-sided p for zero mean difference, 20000 permutations
  bootstrap      : 95% CI of the accuracy difference, 10000 patient resamples

Output: results/revision/clustered_tests.csv
"""

import os
import numpy as np
import pandas as pd

B = "results/"
MODELS = ["CNN_(ours)", "CNN-LSTM", "ResNet1D", "Transformer", "InceptionTime", "xresnet1d50"]


def long_table(pairs):
    """Rows (patient, difference) from (file A, key A, file B, key B) tuples."""
    out = []
    for fa, ka, fb, kb in pairs:
        a, b = np.load(fa), np.load(fb)
        da = pd.DataFrame({"p": a["patients"], "y": a["y_true"], "a": a[ka]}).set_index("p")
        db = pd.DataFrame({"p": b["patients"], "yb": b["y_true"], "b": b[kb]}).set_index("p")
        d = da.join(db, how="inner")
        assert len(d) == len(da) == len(db) and (d.y == d.yb).all()
        for k in "ab":
            if d[k].dtype.kind == "f":
                d[k] = (d[k] >= 0.5).astype(int)
        out.append(((d.a == d.y).astype(int) - (d.b == d.y).astype(int)).rename("d"))
    return pd.concat(out)


def test(pairs, rng):
    s = long_table(pairs)
    g = s.groupby(level=0).agg(["sum", "count"])
    tot, n = g["sum"].to_numpy(float), g["count"].to_numpy(float)
    obs = tot.sum() / n.sum()
    nz = tot[tot != 0]
    flips = (rng.integers(0, 2, (20000, len(nz))) * 2 - 1) @ nz
    p = (1 + np.sum(np.abs(flips) >= abs(nz.sum()) - 1e-9)) / 20001
    w = rng.multinomial(len(tot), np.full(len(tot), 1 / len(tot)), 10000)
    boot = (w @ tot) / (w @ n)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(diff=obs, lo=lo, hi=hi, p=p, patients=len(g), decisions=len(s))


def main():
    rng, rows = np.random.default_rng(0), []

    def add(name, pairs):
        rows.append(dict(comparison=name, **test(pairs, rng)))

    r = B + "paf_bench_fix/preds/"
    for m in MODELS:
        f = [r + "{}_seed{}.npz".format(m, s) for s in range(45, 50)]
        for other in ("single", "vote"):
            add("random splits | {} | mean vs {}".format(m, other),
                [(x, "pred_paf", x, "pred_" + other) for x in f])
    c = r + "CNN_(ours)_seed{}.npz"
    for other in ("paf", "vote", "single"):
        add("random splits | CNN | attention vs " + other,
            [(B + "attention_pool/preds/attention_seed{}.npz".format(s), "pred",
              c.format(s), "pred_" + other) for s in range(45, 50)])
        add("official folds | CNN | attention vs " + other,
            [(B + "attention_official/preds/attention_seed{}.npz".format(s), "pred",
              B + "paf_official/preds/CNN_(ours)_seed{}.npz".format(s), "pred_" + other)
             for s in (45, 46, 47)])
    o = [B + "paf_official/preds/CNN_(ours)_seed{}.npz".format(s) for s in (45, 46, 47)]
    add("official folds | CNN | mean vs single", [(x, "pred_paf", x, "pred_single") for x in o])
    add("territory | CNN | attention vs mean",
        [(B + "territory/preds/attention_seed{}.npz".format(s), "pred",
          B + "territory/preds/mean_seed{}.npz".format(s), "pred") for s in range(45, 50)])
    e = B + "attention_external/preds/{}_seed{}.npz"
    done = [s for s in range(45, 50) if os.path.exists(e.format("PTB_Diagnostic", s))]
    for db in ("PTB-XL", "PTB_Diagnostic"):
        if done:
            add("external runs, {} seeds | {} | attention vs mean".format(len(done), db),
                [(e.format(db, s), "attention", e.format(db, s), "mean") for s in done])

    df = pd.DataFrame(rows)
    df.to_csv(B + "revision/clustered_tests.csv", index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
