# "marvin" RBF-SVM: experiment log

Companion to [marvin_svm.py](marvin_svm.py). The experiments are run with [svm_experiments.py](svm_experiments.py), which now keeps only the Optuna search (E5); the code for E0–E4 is `svm/experiments.py` in commit `0a431fb`.

## Setup

- **Data:** Google Speech Commands v2, with the official speaker-disjoint split from `validation_list.txt` / `testing_list.txt`.
  - Train: 84,843 clips (1,710 "marvin")
  - Validation: 9,981 clips (195 "marvin")
  - Test: 11,005 clips (195 "marvin")
  - plus 6 background-noise recordings, which are used for training only
- **Task:** binary. Does this 1 s clip contain "marvin"?
- **Baseline model:** 13 MFCC + Δ + ΔΔ, mean and std over 5 time segments (390 dims) → StandardScaler → `SVC(rbf, gamma="scale", class_weight="balanced")`. Training uses all marvin clips, 5 random other-word clips per marvin, and 789 one-second background slices.

## How results are compared

- Each tweak is scored on the **full validation split**, where marvin is about 2% of clips, as in test.
- The test split is used only once, at the end, so the choices aren't tuned to it.
- Metrics:

| Metric | Meaning |
|---|---|
| **AP** | Average precision: area under the precision-recall curve. Doesn't depend on the threshold; **this is the main comparison metric.** |
| recall@0 / FP@0 | Share of marvins caught, and false triggers, at the SVM's default threshold of 0 |
| F1@0 | F1 at threshold 0 |
| bestF1 (thr) | Best F1 over all thresholds, and the threshold that gives it |
| recall@FPR0.5% | Recall when at most 0.5% of non-marvin clips may trigger (about 49 of 9,786) |
| SVs | Number of support vectors (inference cost) |

## Starting point: first run (before this log)

`python marvin_svm.py --data data/speech_commands_v0.02`. C was picked from {1, 10, 100} on a **subsampled** validation set (1:5), which gave F1 ≈ 0.84 for all three. Test results:

| recall | precision | F1 | false triggers | accuracy |
|---|---|---|---|---|
| 0.697 (136/195) | 0.670 | 0.683 | 67 / 10,810 | 98.86% (always answering "no" scores 98.23%) |

Most-confused words: nine (13), on (8), right (8), one (5), bird (4).

---

## Experiments

### E0: Baseline, re-scored on the full validation split

`python experiments.py baseline`. Same model as the first run (C = 10, γ = scale = 1/390). The only difference is that it's now scored on all 9,981 validation clips instead of a 1:5 subsample. Caching features for all 106k clips took 81 s; each SVM fit takes about 5 s.

| AP | recall@0 | FP@0 | F1@0 | bestF1 (thr) | recall@FPR0.5% | SVs |
|---|---|---|---|---|---|---|
| **0.795** | 0.759 | 76 | 0.706 | 0.746 (+0.28) | 0.723 | 4,071 |

**Takeaway:** the subsampled validation set made the model look better (F1 0.84) than it is at realistic class balance (F1 0.71). Every comparison from here on uses this full-validation number, **AP = 0.795**, as the reference. Raising the threshold from 0 to +0.28 alone lifts F1 from 0.71 to 0.75, because it removes false triggers.

### E1: Hand grid over C × γ (reference for the Optuna search)

`python experiments.py grid`. Here γ = g / d, with d = 390 features. Same features and training set as E0.

| C \ g | 0.25 | 0.5 | **1 (= scale)** | 2 | 4 |
|---|---|---|---|---|---|
| 1 | 0.570 | 0.694 | 0.758 | 0.752 | 0.597 |
| 10 | 0.725 | 0.775 | **0.795** | 0.772 | 0.606 |
| 100 | 0.741 | 0.774 | **0.795** | 0.772 | 0.606 |

*(validation AP)*

- **γ matters much more than C.** AP rises to a peak at γ = 1/d, then falls off sharply. At g = 4 the model starts memorizing: 9,745 of 11,049 training points become support vectors and recall at the default threshold drops to 0.30.
- **C stops mattering once it's 10 or more.** The C = 10 and C = 100 rows are almost identical.
- **The default threshold depends on γ.** Small γ gives many false triggers at threshold 0 (971 at C = 1, g = 0.25); large γ gives very few. That's another reason to compare by AP and choose the threshold separately.
- **Result: no gain.** The default (C = 10, γ = scale) is already the best point on this grid. Any further improvement has to come from features or data.

> Per your request, the remaining hyperparameter search uses **Optuna with the TPE sampler**, after the feature caches below are built.

### E2: Hard negative mining

`python experiments.py mining`. Start from the E0 model (C = 10, γ = scale). Then score every training negative the model hasn't seen yet (about 74.6k clips), add the 2,000 highest-scoring ones (the clips most like "marvin") as negatives, and retrain. Three rounds. Only training clips are mined, so validation stays untouched.

| round | train size | false accepts in unused train negatives | AP | recall@0 | FP@0 | F1@0 | bestF1 (thr) | recall@FPR0.5% | SVs | fit |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 (= E0) | 11,049 | 618 / 74,583 | 0.795 | 0.759 | 76 | 0.706 | 0.746 (+0.28) | 0.723 | 4,071 | 5 s |
| 1 | 13,049 | 0 / 72,583 | 0.850 | 0.687 | 8 | 0.795 | 0.818 (−0.12) | 0.810 | 5,230 | 30 s |
| **2** | 15,049 | 0 / 70,583 | **0.858** | 0.677 | 7 | 0.790 | **0.829 (−0.38)** | **0.821** | 6,113 | 52 s |
| 3 | 17,049 | — | 0.858 | 0.662 | 5 | 0.784 | 0.820 (−0.36) | 0.821 | 7,611 | 85 s |

- **The biggest gain so far: AP +0.063.** Recall at a 0.5% false-trigger rate goes from 0.72 to 0.82.
- **False triggers at threshold 0 drop from 76 to 7.** The randomly chosen negatives were mostly easy; the mined ones are near-misses like "nine", "on" and "right".
- **The model becomes cautious.** Recall at threshold 0 falls to about 0.68, and the best threshold moves *below* zero (−0.38). The default threshold of 0 is now too strict, so **threshold tuning becomes essential** once mining is in.
- **Gains stop after round 2.** Round 1 already leaves 0 false accepts among the remaining training negatives, so round 3 only adds easy examples and support vectors. **Adopt: 2 rounds.**
- **Cost:** fit time grows from 5 s to 52 s, and support vectors from 4.1k to 6.1k.

### E3: Augmenting the positive examples

`python experiments.py augment`. Each training "marvin" clip gets 1 or 2 extra copies with a random ±100 ms time shift, and (80% of the time) background noise from `_background_noise_` mixed in at 5–20 dB signal-to-noise ratio. Same base setup as E0, no mining.

| setting | train size | AP | recall@0 | FP@0 | F1@0 | bestF1 (thr) | recall@FPR0.5% | SVs |
|---|---|---|---|---|---|---|---|---|
| none (= E0) | 11,049 | **0.795** | 0.759 | 76 | 0.706 | **0.746** | **0.723** | 4,071 |
| ×1 | 12,759 | 0.769 | 0.815 | 195 | 0.579 | 0.731 | 0.692 | 5,234 |
| ×2 | 14,469 | 0.764 | 0.810 | 265 | 0.511 | 0.723 | 0.687 | 5,942 |

- **It hurts.** AP drops by 0.03, and false triggers at threshold 0 rise from 76 to 195–265.
- **The likely cause is a conflict with the negatives.** The same `_background_noise_` recordings are also used as "not marvin" training examples. Mixing them into positives teaches the model that noise can mean "marvin", which pushes noisy non-marvin clips over the threshold.
- **The test conditions don't reward it.** The validation and test clips are the dataset's own, fairly clean recordings, so robustness to noise earns nothing here. On real microphone audio it might.
- **The time shift may also cut off part of the word,** because many Speech Commands clips put "marvin" close to the 1 s edges.
- **Not adopted.** A fairer version would use separate noise sources for positives and negatives; that's left out to keep the script simple.

### E4: Feature settings (number of time segments, number of MFCCs)

`python experiments.py features`. C = 10, γ = 1/d (d changes with the feature setting), no mining. The feature vector has (3 × n_mfcc) coefficients × n_segments × 2 (mean, std) dimensions. Building each new feature cache took about 2 minutes.

| segments | MFCCs | d | AP | recall@0 | FP@0 | F1@0 | bestF1 (thr) | recall@FPR0.5% | SVs | fit |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 13 | 234 | 0.763 | 0.774 | 142 | 0.619 | 0.719 | 0.677 | 3,687 | 3 s |
| 5 (E0) | 13 | 390 | 0.795 | 0.759 | 76 | 0.706 | 0.746 | 0.723 | 4,071 | 5 s |
| **8** | 13 | 624 | **0.809** | 0.754 | 51 | 0.748 | 0.770 | 0.744 | 4,817 | 14 s |
| 10 | 13 | 780 | 0.799 | 0.749 | 42 | 0.762 | **0.794** | **0.749** | 5,126 | 28 s |
| 5 | 20 | 600 | 0.739 | 0.708 | 80 | 0.668 | 0.715 | 0.662 | 4,940 | 15 s |
| 8 | 20 | 960 | 0.738 | 0.672 | 63 | 0.674 | 0.714 | 0.662 | 5,637 | 49 s |

- **More time segments help, up to a point.** Going from 3 to 8 segments raises AP from 0.763 to 0.809, because finer segments keep more of the sound order ("mar-vin" vs "nine"). At 10 segments AP dips slightly, but best F1 and false triggers are better still. Segments of about 100–125 ms look like the sweet spot.
- **20 MFCCs hurt clearly** (AP −0.06). The extra coefficients describe fine spectral detail that mostly reflects the speaker's voice rather than the word. With RBF, every extra dimension also adds to the distances, which dilutes the useful ones.
- **Cost:** the fit time grows with d (5 s → 14 s → 28 s).
- **Tentatively adopt 8 segments with 13 MFCCs.** The Optuna search (E5) will settle between 5, 8 and 10 segments together with mining. 20 MFCCs and 3 segments are dropped from the search.

### E5: Optuna search (TPE) over all settings at once

`python svm_experiments.py optuna --trials 30`. Optuna 5.1 with `TPESampler(seed=0)`; the objective is validation AP, and each trial runs the full pipeline including hard negative mining (2,000 negatives added per round). The study is stored in `data/cache/optuna.db` (study `marvin_rbf`) and every trial is exported to `data/cache/optuna_trials.csv`.

Search space, narrowed by E1–E4:

| parameter | range | why |
|---|---|---|
| `features` | seg5 / seg8 / seg10, all with 13 MFCCs | E4: 3 segments and 20 MFCCs were clearly worse |
| `C` | 1 – 1000, log scale | E1: flat above about 10, but that was without mining |
| `gamma_mult` (γ = g / d) | 0.25 – 4, log scale | E1: the peak was near 1 |
| `neg_per_pos` | 5 or 10 | more random negatives vs. slower fit |
| `mining_rounds` | 1 or 2 | E2: round 3 added nothing |

All 30 trials, best first (time is the whole trial, including mining):

| trial | features | C | gamma_mult | neg/pos | mining | **AP** | bestF1 | recall@FPR0.5% | FP@0 | SVs | time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **16** | seg8 | 212.0 | 0.78 | 5 | 2 | **0.872** | 0.837 | 0.826 | 2 | 6,312 | 300 s |
| 12 | seg8 | 462.1 | 0.89 | 5 | 2 | 0.872 | 0.840 | 0.826 | 1 | 6,535 | 317 s |
| 0 | seg8 | 43.1 | 0.81 | 5 | 2 | 0.872 | 0.837 | 0.826 | 2 | 6,369 | 314 s |
| 3 | seg8 | 682.3 | 1.06 | 5 | 2 | 0.872 | 0.840 | 0.826 | 1 | 6,823 | 362 s |
| 13 | seg8 | 44.9 | 1.11 | 5 | 2 | 0.871 | 0.841 | 0.826 | 1 | 6,891 | 366 s |
| 15 | seg8 | 7.9 | 1.21 | 5 | 2 | 0.871 | 0.847 | 0.831 | 1 | 7,088 | 364 s |
| 17 | seg8 | 215.8 | 0.73 | 5 | 2 | 0.871 | 0.839 | 0.826 | 4 | 6,234 | 293 s |
| 27 | seg8 | 215.8 | 1.15 | 5 | 2 | 0.871 | 0.842 | 0.821 | 1 | 6,966 | 381 s |
| 25 | seg8 | 4.6 | 0.72 | 5 | 2 | 0.870 | 0.835 | 0.831 | 4 | 6,276 | 294 s |
| 22 | seg10 | 733.4 | 0.83 | 5 | 1 | 0.870 | 0.834 | 0.821 | 2 | 5,982 | 199 s |
| 28 | seg10 | 77.6 | 0.75 | 5 | 2 | 0.870 | 0.833 | 0.821 | 0 | 6,570 | 418 s |
| 20 | seg8 | 375.5 | 1.41 | 5 | 1 | 0.870 | 0.839 | 0.821 | 1 | 7,050 | 196 s |
| 21 | seg8 | 35.3 | 0.65 | 5 | 2 | 0.869 | 0.833 | 0.831 | 4 | 6,101 | 292 s |
| 18 | seg10 | 160.6 | 1.44 | 5 | 2 | 0.867 | 0.834 | 0.815 | 0 | 8,069 | 497 s |
| 4 | seg8 | 71.3 | 1.36 | 10 | 2 | 0.866 | 0.841 | 0.805 | 0 | 8,363 | 783 s |
| 23 | seg8 | 406.3 | 0.45 | 5 | 2 | 0.866 | 0.829 | 0.831 | 7 | 5,715 | 263 s |
| 11 | seg8 | 5.7 | 0.43 | 5 | 2 | 0.864 | 0.827 | 0.826 | 5 | 5,964 | 234 s |
| 26 | seg8 | 162.5 | 0.34 | 5 | 2 | 0.861 | 0.820 | 0.826 | 9 | 5,503 | 252 s |
| 5 | seg10 | 1.5 | 1.59 | 5 | 1 | 0.861 | 0.833 | 0.800 | 0 | 8,017 | 253 s |
| 14 | seg8 | 586.9 | 0.42 | 5 | 1 | 0.859 | 0.827 | 0.821 | 12 | 4,790 | 109 s |
| 10 | seg8 | 63.4 | 0.27 | 5 | 2 | 0.855 | 0.820 | 0.810 | 11 | 5,367 | 235 s |
| 19 | seg8 | 185.9 | 0.30 | 5 | 1 | 0.853 | 0.821 | 0.821 | 15 | 4,584 | 106 s |
| 1 | seg5 | 38.6 | 1.21 | 5 | 1 | 0.851 | 0.818 | 0.815 | 5 | 5,672 | 95 s |
| 24 | seg5 | 94.3 | 0.49 | 5 | 2 | 0.844 | 0.811 | 0.795 | 12 | 5,224 | 147 s |
| 29 | seg8 | 31.6 | 2.26 | 5 | 2 | 0.843 | 0.819 | 0.764 | 0 | 9,963 | 489 s |
| 7 | seg5 | 5.4 | 0.39 | 10 | 1 | 0.830 | 0.800 | 0.790 | 27 | 5,749 | 115 s |
| 9 | seg5 | 1.3 | 0.55 | 10 | 1 | 0.828 | 0.790 | 0.769 | 49 | 7,677 | 105 s |
| 8 | seg10 | 2.0 | 2.55 | 10 | 1 | 0.817 | 0.802 | 0.759 | 0 | 13,848 | 663 s |
| 2 | seg8 | 407.4 | 3.77 | 5 | 2 | 0.760 | 0.750 | 0.677 | 0 | 13,558 | 597 s |
| 6 | seg10 | 20.7 | 3.87 | 10 | 1 | 0.716 | 0.694 | 0.626 | 0 | 18,793 | 811 s |

Parameter importances (Optuna's default fANOVA, share of the AP variance explained):

| gamma_mult | mining_rounds | C | features | neg_per_pos |
|---|---|---|---|---|
| **0.90** | 0.06 | 0.04 | 0.001 | 0.000 |

- **The top is a plateau.** Thirteen trials sit within 0.003 AP of each other (0.869–0.872), across C from 4.6 to 733. Differences that small are noise on 195 validation marvins, so "the best trial" is really "a good region".
- **γ is the one setting that matters.** It explains 90% of the variance. The good region is gamma_mult ≈ 0.65–1.2, i.e. the sklearn default `gamma="scale"` is already close to right. Above about 2× the boundary turns into bubbles around individual clips: support vectors jump to 10k–19k and AP falls to 0.72–0.84. Below about 0.45× the boundary is too smooth and false triggers at threshold 0 climb to 9–15.
- **C barely matters once mining is on**, which repeats E1: with γ in range, C from 5 to 700 gives the same AP.
- **10 negatives per marvin never helped** and doubles the fit time (trials 4, 6–9). Mining 2,000 *hard* negatives is worth much more than thousands of extra *random* ones.
- **seg8 beats seg5** (best seg5 0.851 vs. seg8 0.872), and seg10 ties seg8 but is slower. The low "features" importance is partly an artifact: once TPE found seg8 it rarely tried the others, so there is little variance left to explain.
- **2 mining rounds > 1** in most pairs (e.g. trials 14/19 vs. 23/26 at similar γ), confirming E2.
- **Gain over the hand-tuned result:** AP 0.858 (E2: seg5, C 10, γ 1×, 2 rounds) → 0.872, bestF1 0.829 → 0.837. Most of that comes from 8 segments; the search mostly confirmed the rest.
- **Adopted (trial 16, rounded):** 8 segments × 13 MFCCs, C = 200, gamma_mult = 0.8, 5 negatives per marvin, 2 mining rounds of 2,000. Of the four tied winners it has the fewest support vectors and the shortest run. Rounding C and γ costs nothing on a plateau this flat. The detection threshold is then chosen on validation (max F1), because mining moves the best threshold below 0 (−0.17 to −0.30 in the eight best trials).

## Final: the tuned `marvin_svm.py`, scored once on test

`marvin_svm.py` now uses the E5 winner and copies the harness's procedure exactly:
- featurize every train/val/test clip (8 segments × 13 MFCCs → 624 dims)
- start from all 1,710 train marvins, 5 random negatives each and 789 background slices
- 2 rounds of hard negative mining (2,000 each), then SVC(C = 200, γ = 0.8/624, class_weight = balanced)
- choose the threshold that maximizes F1 on the full validation split; it is saved with the model and used by `--predict`

The old C loop and the subsampled validation set are gone. The first version is kept at `data/cache/marvin_svm_v1.py`. The whole run takes 7.5 min (about 4 of them on features) and the model file is 32 MB.

Training log: round 1 found 467 of 74,583 unused negatives scoring as marvin; after round 1 there were 0. 15,049 training clips, 6,357 support vectors. **Validation AP 0.872** (matches trial 16), threshold **−0.20**.

Test split (11,005 clips, 195 marvins, every clip used):

| | first run | **final** |
|---|---|---|
| features | 5 seg (390-d) | 8 seg (624-d) |
| training | 1:5 random negatives, C from {1, 10, 100} | 1:5 random + 2 rounds of mining, C 200, γ 0.8× |
| threshold | 0 | −0.20 (chosen on val) |
| test AP | – | 0.856 |
| marvin recall | 0.697 (136/195) | 0.672 (131/195) |
| precision | 0.670 | **0.949** |
| false triggers | 67 / 10,810 | **7 / 10,810** |
| F1 | 0.683 | **0.787** |
| accuracy (always-no: 98.23%) | 98.86% | **99.35%** |
| words mistaken for marvin | nine 13, on 8, right 8, one 5, bird 4 | bird 2, backward 1, bed 1, nine 1, one 1 |

- **The gain is almost all in false triggers:** 67 → 7, about 10× fewer, at nearly the same recall. That is what mining is for, and the confusable words ("nine", "on", "right") are nearly gone.
- **Recall is now the weak spot.** About a third of the marvins are still missed.
- **Validation → test gap.** Test AP is 0.856 vs. 0.872 on validation: different speakers, and only 195 marvins in each split, so ±0.02 is within noise.

How much the result depends on the threshold. This is diagnostic only: the threshold was chosen on validation, and these test numbers did not influence anything.

| threshold | val recall | val FP | val F1 | test recall | test FP | test F1 |
|---|---|---|---|---|---|---|
| 0 | 0.672 | 2 | 0.799 | 0.569 | 2 | 0.721 |
| **−0.2 (chosen)** | 0.759 | 11 | **0.836** | 0.672 | 7 | 0.787 |
| −0.4 | 0.815 | 34 | 0.820 | 0.785 | 25 | 0.820 |
| −0.6 | 0.867 | 110 | 0.713 | 0.836 | 111 | 0.695 |
| −0.8 | 0.908 | 371 | 0.476 | 0.903 | 416 | 0.447 |

- **Test scores run a little lower than validation.** On test, −0.4 would have been the best-F1 cut-off (0.825 max); validation's choice of −0.2 lands slightly on the cautious side. Both are on the same flat stretch: −0.2 to −0.4 gains 6–11 percentage points of recall for about 3–4× more false triggers.
- **For a real wake word, the cautious side is usually right:** a false wake is more annoying than having to repeat "marvin". Lowering `threshold` in the saved model is the knob if recall matters more.
- **Leaving threshold 0 would have been a mistake** (test recall 0.569). Mining pushes every score down, which is why the threshold is now picked on validation.

### What I'd try next (not done, to keep the script simple)

- Score each 1 s window of a longer stream with a sliding window and require 2–3 hits in a row. This is how a real detector would run, and it cuts false triggers further.
- Use separate noise recordings for augmenting positives and for negatives (E3's likely flaw).
- If recall must go up a lot, the next step is a small CNN on log-mel spectrograms rather than more SVM tuning: all the top SVM settings are already on a plateau around AP 0.87.
