"""
eval_attention_external.py  (GPU / WSL)

External validation of learned attention pooling against mean-posterior pooling.
Earlier runs tested only the mean posterior on PTB Diagnostic. Here both rules
are trained on the same random patient-disjoint PTB-XL splits and applied
unchanged to PTB Diagnostic, so the comparison is paired on both databases.

Per seed:
  1. attention model and beat-level CNN are trained on PTB-XL (same splits, class
     weights and stopping rule as train_attention_pool.py / train_paf_bench.py)
     and saved, so nothing has to be retrained for later analyses;
  2. both are scored on the internal test patients and on PTB Diagnostic, first
     with no adaptation, then with only the decision threshold refitted on the
     calibration patients of eval_external.py;
  3. both rules are recomputed with each patient restricted to k random beats.

FORCE_CPU=1 hides the GPU from TensorFlow, so the script can run beside a GPU
job, at about six minutes per attention epoch.
Finished seeds are kept in runs.csv and skipped when the script is run again.

Outputs (results/attention_external/): runs.csv, scaling.csv, preds/, models/,
summary.txt
Usage:  .\\run_attention_external.ps1  (PowerShell), or from WSL
        ./run_gpu.sh eval_attention_external.py
"""

import os
import gc
import time
import numpy as np
import pandas as pd

import tensorflow as tf
if os.environ.get("FORCE_CPU") == "1":
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(int(os.environ.get("CPU_THREADS", "14")))
    tf.config.threading.set_inter_op_parallelism_threads(2)
import keras
from keras.callbacks import BackupAndRestore, EarlyStopping
from keras.optimizers import Adam
from scipy import stats
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight

import train_attention_pool as att
from models_zoo import build_cnn_ours
from train_paf_bench import NORM_LABEL, binary_metrics, make_dataset, make_splits
from eval_external import best_threshold

SMOKE = os.environ.get("SMOKE") == "1"
PTBXL, PTBDB = "data_fusion_fix", "data_ptbdb"
OUT = "results/attention_external" + ("_smoke" if SMOKE else "")
SEEDS = [int(s) for s in os.environ.get("PAF_SEEDS", "45,46,47,48,49").split(",")]
EPOCHS = 1 if SMOKE else 50
K_VALUES = [1, 2, 3, 5, 8, 13, 20, 35, 60, 100, 200]
N_REPEATS = 2 if SMOKE else 20
CALIB_SEED, CALIB_FRACTION = 45, 0.30        # as in eval_external.py


def fit(model, train, val, tag):
    """Train with the stopping rule of the original scripts, resumable per epoch."""
    path = "{}/models/{}.keras".format(OUT, tag)
    if os.path.exists(path):
        return keras.models.load_model(path, safe_mode=False)
    model.compile(loss="categorical_crossentropy", optimizer=Adam(1e-3),
                  metrics=["accuracy"])
    t0 = time.time()
    model.fit(train, validation_data=val, epochs=EPOCHS, verbose=2, callbacks=[
        BackupAndRestore("{}/backup_{}".format(OUT, tag)),
        EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)])
    model.save(path)
    print("{} trained in {:.0f} min".format(tag, (time.time() - t0) / 60), flush=True)
    return model


def attention_parts(model, X, idx):
    """Per-beat embedding and attention logit, so that any bag size can be pooled."""
    td = [l.layer for l in model.layers if isinstance(l, keras.layers.TimeDistributed)]
    enc, v, u, a = td
    x = keras.Input(shape=X.shape[1:])
    h = enc(x)
    parts = keras.Model(x, [h, a(keras.layers.Multiply()([v(h), u(h)]))])
    H, E = [], []
    for i in range(0, len(idx), 256):
        hb, eb = parts.predict_on_batch(np.asarray(X[idx[i:i + 256]], dtype=np.float32))
        H.append(hb)
        E.append(eb[:, 0])
    w, b = model.layers[-1].get_weights()
    return np.concatenate(H), np.concatenate(E), w, b


def pool_attention(parts, rows):
    H, E, w, b = parts
    e = np.exp(E[rows] - E[rows].max())
    logits = (e / e.sum()) @ H[rows] @ w + b
    p = np.exp(logits - logits.max())
    return p / p.sum()


def cnn_proba(model, X, idx):
    return np.concatenate([model.predict_on_batch(
        np.asarray(X[idx[i:i + 256]], dtype=np.float32)) for i in range(0, len(idx), 256)])


def patient_scores(rule, data, bags, k, rng, draws=1):
    """Patient posterior using at most k beats per patient, averaged over draws."""
    out = np.zeros((len(bags), 2))
    for _ in range(draws):
        for i, rows in enumerate(bags):
            take = rows if k is None or len(rows) <= k else rng.choice(rows, k, replace=False)
            out[i] += (pool_attention(data, take) if rule == "attention"
                       else data[take].mean(axis=0))
    return out / draws


def main():
    for d in ("preds", "models"):
        os.makedirs("{}/{}".format(OUT, d), exist_ok=True)
    X = np.load(PTBXL + "/all_X.npy", mmap_mode="r")
    y = (np.load(PTBXL + "/all_y.npy") != NORM_LABEL).astype(int)
    g = np.load(PTBXL + "/all_groups.npy")
    Xe = np.load(PTBDB + "/all_X.npy", mmap_mode="r")
    ye, ge = np.load(PTBDB + "/all_y.npy"), np.load(PTBDB + "/all_groups.npy")
    cal, _ = next(GroupShuffleSplit(n_splits=1, test_size=1 - CALIB_FRACTION,
                                    random_state=CALIB_SEED).split(Xe, ye, ge))
    calib = set(ge[cal])
    if not SMOKE:
        X = np.load(PTBXL + "/all_X.npy")

    runs, scaling = [], []
    if os.path.exists(OUT + "/runs.csv"):
        runs = pd.read_csv(OUT + "/runs.csv").to_dict("records")
        scaling = pd.read_csv(OUT + "/scaling.csv").to_dict("records")
    done = {r["seed"] for r in runs}

    for seed in SEEDS:
        if seed in done:
            continue
        print("\n=== seed {} ===".format(seed), flush=True)
        tr, va, te = make_splits(y, g, seed)
        if SMOKE:
            keep = lambda i, n: i[np.isin(g[i], np.random.default_rng(0).choice(
                np.unique(g[i]), n, replace=False))]
            tr, va, te = keep(tr, 96), keep(va, 32), keep(te, 48)

        keras.utils.set_random_seed(seed)
        b_tr, b_va = att.patient_index(g, tr), att.patient_index(g, va)
        p_tr, p_va = sorted(b_tr), sorted(b_va)
        n = np.bincount([y[b_tr[p]][0] for p in p_tr], minlength=2).astype(float)
        w = n.sum() / (2.0 * n)
        m_att = fit(att.attention_mil(X.shape[1:], att.BAG_SIZE),
                    att.bag_dataset(X, y, b_tr, p_tr, att.BAGS_PER_BATCH, True, seed, w),
                    att.bag_dataset(X, y, b_va, p_va, att.BAGS_PER_BATCH, False, seed, w),
                    "attention_seed{}".format(seed))

        keras.utils.set_random_seed(seed)
        cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=y[tr])
        m_cnn = fit(build_cnn_ours(X.shape[1:], 2),
                    make_dataset(X, tr, y, cw[y], 128, shuffle=True, seed=seed),
                    make_dataset(X, va, y, cw[y], 128), "cnn_seed{}".format(seed))

        ext = np.arange(len(ye)) if not SMOKE else np.where(np.isin(ge, np.unique(ge)[::8]))[0]
        for db, XX, yy, gg, idx in (("PTB-XL", X, y, g, np.sort(te)),
                                    ("PTB Diagnostic", Xe, ye, ge, ext)):
            pats = np.unique(gg[idx])
            bags = [np.where(gg[idx] == p)[0] for p in pats]
            truth = np.array([yy[idx][b[0]] for b in bags])
            data = {"attention": attention_parts(m_att, XX, idx), "mean": cnn_proba(m_cnn, XX, idx)}

            # the pooled re-implementation must agree with the trained model itself
            r = bags[0][:att.BAG_SIZE]
            xb = np.zeros((1, att.BAG_SIZE) + XX.shape[1:], np.float32)
            mb = np.zeros((1, att.BAG_SIZE), np.float32)
            xb[0, :len(r)], mb[0, :len(r)] = XX[idx[r]], 1.0
            ref = np.asarray(m_att.predict_on_batch([xb, mb]))[0]
            assert np.allclose(ref, pool_attention(data["attention"], r), atol=1e-4), "pooling mismatch"

            rng = np.random.default_rng(seed)
            score = {"attention": patient_scores("attention", data["attention"], bags,
                                                 att.BAG_SIZE, rng, att.EVAL_DRAWS)[:, 1],
                     "mean": patient_scores("mean", data["mean"], bags, None, rng)[:, 1]}
            is_cal = np.array([p in calib for p in pats])
            np.savez_compressed("{}/preds/{}_seed{}.npz".format(OUT, db.replace(" ", "_"), seed),
                                patients=pats, y_true=truth, calib=is_cal, **score)
            for rule, s in score.items():
                sets = [("zero-shot, all", np.ones(len(pats), bool), 0.5)]
                if db != "PTB-XL":
                    sets.append(("zero-shot, 138", ~is_cal, 0.5))
                    if is_cal.any() and len(set(truth[is_cal])) == 2:
                        sets.append(("threshold refitted, 138", ~is_cal,
                                     best_threshold(truth[is_cal], s[is_cal])[0]))
                for name, sel, thr in sets:
                    met = binary_metrics(truth[sel], (s[sel] >= thr).astype(int), s[sel])
                    runs.append(dict(seed=seed, database=db, setting=name, rule=rule,
                                     n_patients=int(sel.sum()), threshold=thr, **met))
                for k in K_VALUES:
                    if k > max(map(len, bags)):
                        continue
                    ms = [binary_metrics(truth, (q >= 0.5).astype(int), q) for q in (
                        patient_scores(rule, data[rule], bags, k,
                                       np.random.default_rng(seed + rep))[:, 1]
                        for rep in range(N_REPEATS))]
                    scaling.append(dict(seed=seed, database=db, rule=rule, k=k,
                                        accuracy=np.mean([m["accuracy"] for m in ms]),
                                        macro_f1=np.mean([m["macro_f1"] for m in ms]),
                                        auroc=np.mean([m["auroc"] for m in ms])))
        pd.DataFrame(runs).to_csv(OUT + "/runs.csv", index=False)
        pd.DataFrame(scaling).to_csv(OUT + "/scaling.csv", index=False)
        summarise(pd.DataFrame(runs))
        del m_att, m_cnn
        gc.collect()
        keras.backend.clear_session()


def summarise(df):
    lines = [df.groupby(["database", "setting", "rule"])[
        ["accuracy", "macro_f1", "se_MI", "sp_MI", "auroc"]].mean().round(4).to_string()]
    for db in df.database.unique():
        a_only = m_only = 0
        for seed in df.seed.unique():
            d = np.load("{}/preds/{}_seed{}.npz".format(OUT, db.replace(" ", "_"), seed))
            a = (d["attention"] >= 0.5).astype(int) == d["y_true"]
            m = (d["mean"] >= 0.5).astype(int) == d["y_true"]
            a_only, m_only = a_only + int((a & ~m).sum()), m_only + int((~a & m).sum())
        p = stats.binomtest(a_only, a_only + m_only).pvalue if a_only + m_only else 1.0
        lines.append("{}: attention only {} | mean only {} | exact McNemar p = {:.4g} "
                     "({} seeds)".format(db, a_only, m_only, p, df.seed.nunique()))
    text = "\n".join(lines)
    open(OUT + "/summary.txt", "w").write(text + "\n")
    print(text, flush=True)


if __name__ == "__main__":
    main()
