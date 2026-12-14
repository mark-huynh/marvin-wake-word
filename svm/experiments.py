"""
Experiment harness for marvin_svm.py. Results are written up in EXPERIMENTS.md.

Every experiment is scored on the FULL validation split (all ~10k clips, so
"marvin" is as rare as in test). The test split is only used once, at the end.

    python experiments.py baseline | grid | features | negatives | mining | augment | optuna
"""
import argparse
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import marvin_svm as m

ROOT = Path("data/speech_commands_v0.02")
CACHE = Path("data/cache")
WAKE = m.WAKE_WORD


# ---------- cached features for every clip, per feature setting ----------
def features(n_seg=5, n_mfcc=13):
    path = CACHE / f"feats_seg{n_seg}_mfcc{n_mfcc}.npz"
    if path.exists():
        d = np.load(path)
        return {k: d[k] for k in d.files}
    CACHE.mkdir(parents=True, exist_ok=True)
    t = time.time()
    splits = m.split_files(ROOT)
    out = {}
    for s in ("train", "val", "test"):
        out[f"X_{s}"] = np.array([m.featurize(m.load_wav(p), n_seg, n_mfcc)
                                  for p, _ in splits[s]], dtype=np.float32)
        out[f"w_{s}"] = np.array([w for _, w in splits[s]])
        out[f"p_{s}"] = np.array([str(p) for p, _ in splits[s]])
    out["X_bg"] = np.array([m.featurize(c, n_seg, n_mfcc)
                            for c in m.background_chunks(ROOT)], dtype=np.float32)
    np.savez(path, **out)
    print(f"[cached {path.name} in {time.time() - t:.0f}s]")
    return out


def train_set(F, neg_per_pos=5, seed=0):
    """All train marvins + neg_per_pos random other-word clips each + background slices."""
    w = F["w_train"]
    pos, neg = np.where(w == WAKE)[0], np.where(w != WAKE)[0]
    rng = np.random.default_rng(seed)
    neg = rng.choice(neg, min(len(neg), neg_per_pos * len(pos)), replace=False)
    idx = np.r_[pos, neg]
    X = np.vstack([F["X_train"][idx], F["X_bg"]])
    y = np.r_[(w[idx] == WAKE).astype(int), np.zeros(len(F["X_bg"]), dtype=int)]
    return X, y, idx


def fit(X, y, C=10, gamma_mult=1.0):
    gamma = gamma_mult / X.shape[1]          # 'scale' == 1/d after standardising
    model = make_pipeline(StandardScaler(),
                          SVC(kernel="rbf", C=C, gamma=gamma, class_weight="balanced"))
    t = time.time()
    model.fit(X, y)
    model.fit_seconds = time.time() - t
    return model


def evaluate(model, X, y):
    s = model.decision_function(X)
    p, r, thr = precision_recall_curve(y, s)
    f1 = 2 * p * r / (p + r + 1e-12)
    i = f1[:-1].argmax()
    fpr, tpr, _ = roc_curve(y, s)
    pred = s > 0
    return {
        "AP": average_precision_score(y, s),
        "recall@0": pred[y == 1].mean(),
        "FP@0": int(pred[y == 0].sum()),
        "F1@0": 2 * (pred & (y == 1)).sum() / (pred.sum() + y.sum()),
        "bestF1": f1[i], "bestThr": thr[i],
        "recall@FPR0.5%": tpr[fpr <= 0.005].max(),
        "SVs": int(model[-1].n_support_.sum()),
        "fit_s": model.fit_seconds,
    }


def report(name, model, F, n_train):
    yv = (F["w_val"] == WAKE).astype(int)
    r = evaluate(model, F["X_val"], yv)
    print(f"{name:<28} n={n_train:<6} AP={r['AP']:.3f}  recall@0={r['recall@0']:.3f}  "
          f"FP@0={r['FP@0']:<4} F1@0={r['F1@0']:.3f}  bestF1={r['bestF1']:.3f} "
          f"(thr {r['bestThr']:+.2f})  recall@FPR0.5%={r['recall@FPR0.5%']:.3f}  "
          f"SVs={r['SVs']}  fit={r['fit_s']:.0f}s", flush=True)
    return r


# ---------- experiments ----------
def exp_baseline():
    F = features()
    X, y, _ = train_set(F)
    report("baseline C=10 gamma=scale", fit(X, y), F, len(y))


def exp_grid():
    F = features()
    X, y, _ = train_set(F)
    for C in (1, 10, 100):
        for g in (0.25, 0.5, 1, 2, 4):
            report(f"C={C} gamma={g}/d", fit(X, y, C, g), F, len(y))


def exp_features(C=10, g=1.0):
    for n_seg, n_mfcc in ((5, 13), (3, 13), (8, 13), (10, 13), (5, 20), (8, 20)):
        F = features(n_seg, n_mfcc)
        X, y, _ = train_set(F)
        report(f"seg={n_seg} mfcc={n_mfcc} (d={X.shape[1]})", fit(X, y, C, g), F, len(y))


def exp_negatives(n_seg=5, n_mfcc=13, C=10, g=1.0):
    F = features(n_seg, n_mfcc)
    for k in (5, 10, 20):
        X, y, _ = train_set(F, neg_per_pos=k)
        report(f"neg_per_pos={k}", fit(X, y, C, g), F, len(y))


def exp_mining(n_seg=5, n_mfcc=13, C=10, g=1.0, rounds=3, add=2000):
    """Score every unused train negative, add the highest scorers, retrain."""
    F = features(n_seg, n_mfcc)
    X, y, idx = train_set(F)
    model = fit(X, y, C, g)
    report("mining round 0", model, F, len(y))
    used = set(idx.tolist())
    neg_pool = np.array([i for i in np.where(F["w_train"] != WAKE)[0] if i not in used])
    for rnd in range(1, rounds + 1):
        scores = model.decision_function(F["X_train"][neg_pool])
        hard = neg_pool[np.argsort(scores)[::-1][:add]]
        print(f"  round {rnd}: {int((scores > 0).sum())} false accepts among "
              f"{len(neg_pool)} unused train negatives; adding top {len(hard)}")
        X = np.vstack([X, F["X_train"][hard]])
        y = np.r_[y, np.zeros(len(hard), dtype=int)]
        neg_pool = np.setdiff1d(neg_pool, hard)
        model = fit(X, y, C, g)
        report(f"mining round {rnd}", model, F, len(y))


def augment(x, rng, noises, max_shift=1600):
    x = np.pad(x, (0, max(0, m.SR - len(x))))[:m.SR]
    s = int(rng.integers(-max_shift, max_shift + 1))     # +-100 ms time shift
    x = np.roll(x, s)
    if s > 0:
        x[:s] = 0
    elif s < 0:
        x[s:] = 0
    if rng.random() < 0.8:                               # background noise, 5-20 dB SNR
        n = noises[rng.integers(len(noises))]
        start = rng.integers(0, len(n) - m.SR)
        n = n[start:start + m.SR]
        snr = rng.uniform(5, 20)
        x = x + n * np.sqrt((np.mean(x ** 2) + 1e-10) / ((np.mean(n ** 2) + 1e-10) * 10 ** (snr / 10)))
    return x


def exp_augment(n_seg=5, n_mfcc=13, C=10, g=1.0, copies=(1, 2)):
    F = features(n_seg, n_mfcc)
    X0, y0, _ = train_set(F)
    rng = np.random.default_rng(0)
    noises = [m.load_wav(p) for p in sorted((ROOT / "_background_noise_").glob("*.wav"))]
    pos_paths = F["p_train"][F["w_train"] == WAKE]
    signals = [m.load_wav(p) for p in pos_paths]
    for k in copies:
        Xa = np.array([m.featurize(augment(x, rng, noises), n_seg, n_mfcc)
                       for _ in range(k) for x in signals], dtype=np.float32)
        X, y = np.vstack([X0, Xa]), np.r_[y0, np.ones(len(Xa), dtype=int)]
        report(f"augmented positives x{k}", fit(X, y, C, g), F, len(y))


def train_with_mining(F, neg_per_pos, C, g, rounds, add=2000):
    """train_set + `rounds` of hard negative mining over the unused train negatives."""
    X, y, idx = train_set(F, neg_per_pos)
    model = fit(X, y, C, g)
    pool = np.setdiff1d(np.where(F["w_train"] != WAKE)[0], idx)
    for _ in range(rounds):
        hard = pool[np.argsort(model.decision_function(F["X_train"][pool]))[::-1][:add]]
        X, y = np.vstack([X, F["X_train"][hard]]), np.r_[y, np.zeros(len(hard), dtype=int)]
        pool = np.setdiff1d(pool, hard)
        model = fit(X, y, C, g)
    return model, len(y)


FEATURE_SETS = ["seg5_mfcc13", "seg8_mfcc13", "seg10_mfcc13"]   # E4 dropped the rest


def exp_optuna(n_trials=30):
    """Optuna TPE search (with mining inside each trial); maximises validation AP."""
    import optuna

    cache = {}

    def objective(trial):
        feat = trial.suggest_categorical("features", FEATURE_SETS)
        C = trial.suggest_float("C", 1, 1000, log=True)
        g = trial.suggest_float("gamma_mult", 0.25, 4, log=True)
        k = trial.suggest_categorical("neg_per_pos", [5, 10])
        rounds = trial.suggest_int("mining_rounds", 1, 2)
        n_seg, n_mfcc = (int(s) for s in feat.replace("seg", "").split("_mfcc"))
        if feat not in cache:
            cache[feat] = features(n_seg, n_mfcc)
        F = cache[feat]
        model, n = train_with_mining(F, k, C, g, rounds)
        r = report(f"trial {trial.number}", model, F, n)
        for key in ("bestF1", "recall@0", "FP@0", "recall@FPR0.5%", "SVs"):
            trial.set_user_attr(key, float(r[key]))
        return r["AP"]

    study = optuna.create_study(
        study_name="marvin_rbf", direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=0),
        storage=f"sqlite:///{CACHE}/optuna.db", load_if_exists=True)
    study.optimize(objective, n_trials=n_trials)
    print("\nBEST", study.best_trial.number, study.best_value, study.best_params,
          study.best_trial.user_attrs)
    print("IMPORTANCE", optuna.importance.get_param_importances(study))
    write_trials_csv(study)


def write_trials_csv(study):
    """One row per trial (plain csv module: trials_dataframe() would need pandas)."""
    import csv
    attrs = ["bestF1", "recall@0", "FP@0", "recall@FPR0.5%", "SVs"]
    with open(CACHE / "optuna_trials.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trial", "AP", "features", "C", "gamma_mult", "neg_per_pos",
                    "mining_rounds", *attrs, "seconds"])
        for t in study.trials:
            p = t.params
            w.writerow([t.number, t.value, p["features"], p["C"], p["gamma_mult"],
                        p["neg_per_pos"], p["mining_rounds"],
                        *[t.user_attrs.get(a) for a in attrs],
                        (t.datetime_complete - t.datetime_start).total_seconds()])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["baseline", "grid", "features", "negatives", "mining",
                                    "augment", "optuna"])
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--seg", type=int, default=5)
    ap.add_argument("--mfcc", type=int, default=13)
    ap.add_argument("--C", type=float, default=10)
    ap.add_argument("--g", type=float, default=1.0, help="gamma multiplier: gamma = g / d")
    a = ap.parse_args()
    kw = dict(n_seg=a.seg, n_mfcc=a.mfcc, C=a.C, g=a.g)
    {"baseline": exp_baseline, "grid": exp_grid,
     "features": lambda: exp_features(a.C, a.g),
     "negatives": lambda: exp_negatives(**kw),
     "mining": lambda: exp_mining(**kw),
     "augment": lambda: exp_augment(**kw),
     "optuna": lambda: exp_optuna(a.trials)}[a.exp]()
