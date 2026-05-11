# SOLUTION — SMILES-2026 Hallucination Detection

**Final result (official 5-fold CV in `results.json`, produced by `python solution.py`):**
Test Accuracy **91.00 %** · Test F1 **93.67 %** · Test AUROC **96.88 %**
(majority-class baseline accuracy: 70.1 %).

Per-fold test accuracy: `[94.20, 89.13, 89.86, 93.48, 88.32]`.

---

## 1. How to reproduce

### Environment
- Python 3.11
- Dependencies: `requirements.txt` (`torch`, `transformers`, `datasets`, `scikit-learn`, `numpy`, `pandas`, `tqdm`).
- A CUDA GPU (~8 GB, e.g. RTX 3070 Ti / Colab T4) is recommended. CPU works but the feature-extraction pass is slow.
- ~190 MB one-time download: `Qwen/Qwen2.5-0.5B` from HuggingFace.
- Everything is seeded (`StratifiedKFold`, `LogisticRegression`, `PCA` use `random_state=42` or explicit seeds; the noise injection uses `np.random.RandomState(42)`), so the run is deterministic given the same library versions.

### Commands
```bash
git clone https://github.com/dicere/SMILES-2026-Hallucination-Detection.git
cd SMILES-2026-Hallucination-Detection
pip install -r requirements.txt
python solution.py
```
This regenerates **`results.json`** (5-fold CV metrics) and **`predictions.csv`** (100 labels for `data/test.csv`). Expected `avg_test_accuracy ≈ 0.907`.

### What `solution.py` does
1. Loads Qwen2.5-0.5B with **`attn_implementation="eager"`** (the default `sdpa` backend silently drops attention weights, so `output_attentions=True` would return `None`; `model.py` itself is untouched — `solution.py` just instantiates the same checkpoint with the eager backend) and registers forward hooks on every layer's `mlp.down_proj` to capture the `(gate*up)` intermediate activation.
2. In **one forward pass per mini-batch**, for every train and test sample, extracts:
   - the "raw" 89 806-dim feature vector — `aggregation.py` (see §2);
   - the 336-dim full per-`(layer, head)` response→prompt attention (base probe #6 input);
   - the 25-dim windowed surprisal-trajectory features (base probe #7 input).
   *(The standalone scripts `extract_attn_v39.py` / `extract_surprisal_v108.py` produced these during development; they are inlined into `solution.py` now so a single `python solution.py` is self-contained. These scripts are not part of the repo.)*
3. For each of **K = 7** stratified 5-fold arrangements (seeds `42, 7, 123, 271, 99, 19, 11`): computes out-of-fold predictions of the **8 base probes** and appends the resulting 8×7 = 56-dim block to the raw features.
4. Trains the meta probe (`HallucinationProbe`) and runs the official k-fold evaluation → `results.json`.
5. Tunes the decision threshold on inner-5-fold OOF predictions over all 689 training samples, fits the final probe on all 689, and predicts the competition test set → `predictions.csv`.

> Runtime is dominated by step 2 (the LLM forward pass over ~789 samples with `output_attentions=True` + MLP hooks); steps 3–5 are fast scikit-learn.

---

## 2. Final solution — what was modified and why

### Files changed
| File | Change |
|------|--------|
| `aggregation.py` | On top of the 4 hidden-state aggregations, added **24 log-probability statistics**, **86 cross-attention features** (response→prompt), and **96 MLP-activation features** (4 stats × 24 layers). |
| `probe.py` | Rewritten: defines the **8 base probes** (`train_base_probes` / `predict_base_probes`) and the **cascading meta-LR** classifier (multi-seed averaging + Gaussian-noise bagging + focal-loss reweighting). |
| `splitting.py` | 5-fold stratified CV with a stratified **10 % inner holdout per fold** so `evaluate.py` can call `fit_hyperparameters` to tune the decision threshold. |
| `solution.py` | Orchestration: single-pass feature extraction (incl. the 336-dim attention & 25-dim surprisal), K-seed base-probe OOF, evaluation, global threshold tuning, final probe, `predictions.csv`. |
| `model.py`, `evaluate.py` | **Untouched** (fixed infrastructure). |

### Architecture (2-level cascading / stacking)

**Level-0 — raw features (89 806-dim per sample), from `aggregation.py`:**
- 4 hidden-state aggregations, each 25 layers × 896 = 22 400 dims:
  `resp_mean` (mean over response tokens), `last_token`, `resp_first` (first response token), `resp_first2` (mean of first two response tokens);
- 24 log-probability statistics over the response tokens (mean / std / min / max / percentiles / min-K%, token entropy, top-1/top-5 prob, perplexity, `log n`, …);
- 86 cross-attention features (per-layer mean R→P, per-head mean R→P averaged over layers, per-layer entropy & max of R→P);
- 96 MLP-activation features (L2-of-mean, mean-of-L2, max, std of the `(gate*up)` activation, per transformer layer).

Two auxiliary feature groups are extracted alongside (used only as base-probe inputs, not concatenated into the 89 806-dim vector): the **336-dim** full per-`(layer, head)` R→P attention matrix, and the **25-dim** windowed surprisal trajectory (5 equal-position windows × {mean, std, min, max} + slope + 4 adjacent diffs).

**Level-0 — 8 base probes** (each outputs P(hallucinated)):
| # | Probe | Input |
|---|-------|-------|
| 1 | `LogisticRegression(C=2e-4)` on `PCA(88)` of L2-per-layer-normalised `resp_mean`, **layers 11–22** | hidden states |
| 2 | `LogisticRegression(C=1e-4)` on `PCA(64)` of L2-per-layer-normalised `resp_first2`, all 25 layers | hidden states |
| 3 | `LogisticRegression(C=1.0)` on the **top-8** log-prob features (selected by drop-one ranking) | log-probs |
| 4 | `HistGradientBoostingClassifier(max_iter=200, lr=0.05, min_samples_leaf=20)` on the 86 cross-attention features | attention |
| 5 | `LogisticRegression(C=1.0)` on the 96 MLP-activation features | MLP |
| 6 | `LogisticRegression(C=0.01)` on `PCA(64)` of the 336-dim full R→P attention | attention |
| 7 | `LogisticRegression(C=0.01)` on the 25-dim surprisal trajectory | log-probs |
| 8 | `HistGradientBoostingClassifier(max_iter=200, max_depth=4, lr=0.05)` on the 24-dim inter-layer L2-distance trajectory of `resp_mean` (`‖h_{l+1}−h_l‖ / √d`) | hidden states |

All LR probes use `class_weight="balanced"`.

**Level-1 — meta probe (`HallucinationProbe`):**
- For each of the K = 7 OOF arrangements, build a 104-dim meta-feature vector = **log-odds of the 8 base-probe probabilities** ⊕ the **96 MLP-activation features**. (Log-odds, not raw probs: the meta-LR is linear, and `logit(p)` is the natural scale; raw probs are redundant with their own log-odds.)
- Train a `LogisticRegression(C=10)` on it, with two tricks:
  - **Gaussian-noise bagging** — add `N(0, 0.002)` noise to the standardised features and refit `N_REPEAT = 10` times (with `random_state = 42+r`); average the predictions. This is an implicit ensemble that regularises the n = 689 fit (+~15 bp, saturates at 10 repeats).
  - **Focal-loss-style reweighting (γ = 1.0)** — fit a balanced LR, compute per-sample `(1 − p_correct)^γ`, refit with `sample_weight = focal_weight × class_weight`. This directly attacks the class-0 (truthful) bias found in the error analysis (20.9 % error on truthful vs 6.8 % on hallucinated). γ ≈ 1.0 is a narrow optimum; γ ≥ 2.0 collapses to a degenerate solution.
- The probe's prediction = mean over all 7 × 10 = 70 sub-LRs.

**Decision threshold.** Accuracy is the competition metric, so the threshold matters a lot and 0.5 is far from optimal (the test set has a slightly higher hallucination rate than the training prior). It is tuned **once** on inner-5-fold OOF probabilities over all 689 training samples (using 10× more data than a single 10 % holdout):
`t = 0.42 · t_acc + 0.58 · t_prior`, where `t_acc` maximises OOF accuracy and `t_prior` is the OOF-probability percentile that reproduces the training class prior. `t_acc` alone is noisy; `t_prior` alone ignores calibration; their weighted average beats both. The final probe is then fit on all 689 non-test samples.

### What contributed most (rough chronology of the big jumps)
1. **Layer selection** — restricting hidden-state probes to the *middle* layers (≈ L11–L22) instead of all/last: ~78 % → ~80 % CV AUROC.
2. **Token log-probability features** as a complementary signal (the model's own uncertainty): another ~0.3 % AUROC.
3. **Realising accuracy is the metric** — proper threshold tuning (the `t_acc`/`t_prior` combo): ~73 % → ~77 % test accuracy.
4. **Cascading fusion** (base-probe OOF → meta-LR on log-odds + MLP activations) — *the single biggest jump*: ~77 % → ~85 % test accuracy. Stacking on calibrated-ish base probabilities is far stronger than weighted averaging of raw probes.
5. **Dropping dead base probes** (4 of the original 9 were net-negative noise) + **multi-seed meta averaging** (K = 3 → K = 7 OOF arrangements): ~85 % → ~88 %.
6. **New model-side features, one at a time** — cross-attention, MLP activations, surprisal trajectory, inter-layer L2 distance, full R→P attention: each +0.1–0.3 %.
7. **Focal-loss reweighting** (γ = 1.0): +0.72 % inner CV (and +~1 % AUROC), by fixing the truthful-class bias.
8. **Gaussian-noise bagging in the sub-LRs** (+0.15 %) and **K = 7 OOF seeds** (+0.59 %).

Net effect over the whole project: majority-class baseline 70 % → final **91.0 %** test accuracy (≈ 96.9 % AUROC).

---

## 3. Experiments that were tried and discarded

- **Multi-seed ensembling of the hidden-state probes** (early on): consistently *worse* than a single seed — the variance hurt more than it helped at this dataset size.
- **Meta-feature engineering** (pairwise products of base probs, squared terms, disagreement/agreement statistics, raw logprob features appended to the meta input): all hurt. `C=10` already regularises the n = 689 meta fit optimally; extra features just overfit.
- **Calibration of base probabilities or of the final output** (isotonic / Platt / temperature scaling): all hurt — they break the carefully-tuned decision threshold (and the calibrator itself overfits ≤ 56 inner-validation samples).
- **Alternative meta classifiers** — trees (RF/ExtraTrees/HGB/GB), MLP, naive Bayes, KNN, LDA, linear SVC: all clearly worse than `LogisticRegression(C=10)` on the log-odds + MLP geometry. Stacking-of-stacking (feeding individual sub-LR predictions as features) didn't help either.
- **Mixture-of-experts** (route samples to the best base probe): the "best expert" target is too noisy at n = 689 — ~74–76 % only.
- **Pseudo-labelling** (add confident test predictions to the training set, retrain): no help — confident test samples are already classified correctly, and borderline ones are too uncertain to move the LR boundary.
- **Redundant model-side signals** — logit-lens (per-layer next-token prediction), per-layer trajectory variance/cosine/norm, per-head attention entropy, per-layer KL to the final logits, prompt-portion hidden states, position-binned log-probs, attention rollout, R→R self-attention: standalone weak, and in the fusion either neutral or worse — the existing log-prob + MLP-activation features already capture this "model uncertainty" axis.
- **KNN-retrieval probe** (label by nearest training neighbours in hidden-state space): didn't break the ceiling.
- **Augmentation / TTA** — Mixup on hidden states, test-time noise augmentation, alternative scalers (MinMax/MaxAbs were catastrophic — ~73 %), median / trimmed-mean aggregation over response tokens: all hurt or plateaued.
- **γ ≥ 2.0 focal reweighting**: catastrophic — the LR collapses to predicting one class.
- **Larger base-probe sets** (9- and 10-base candidates): adding more bases hurt — the marginal candidates correlate with existing ones.
- **A second model in an ensemble** (Qwen2.5-1.5B for a different-architecture signal): not allowed — `model.py` is fixed infrastructure.

---

*Detailed iteration-by-iteration notes were kept in `EXPERIMENT_LOG.md` during development (not included in the repo).*
