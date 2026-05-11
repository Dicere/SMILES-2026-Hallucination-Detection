"""
probe.py — Hallucination probe classifier (student-implemented).

CASCADING / STACKING + MULTI-SEED META AVG + NOISE BAGGING + FOCAL REWEIGHTING.

Two levels:
  Level 0 — 8 base probes (defined here in train_base_probes / predict_base_probes).
            solution.py computes their out-of-fold predictions for K=7 stratified
            5-fold arrangements (seeds 42,7,123,271,99,19,11) and appends the
            resulting 8*7 = 56-dim block after the 89 806-dim "raw" features, so
            X is (89 806 + K*8) = 89 862-dim per sample.
  Level 1 — HallucinationProbe (below): for each of the K seed-blocks, builds the
            104-dim meta vector [ log-odds of the 8 base probs | 96 MLP-activation
            features ] and fits a LogisticRegression(C=10) with (a) Gaussian-noise
            bagging (std=0.002, 10 repeats) and (b) focal-loss-style reweighting
            (gamma=1.0, to counter the truthful-class bias). predict_proba averages
            all K*10 = 70 sub-LRs.

8 base probes (see train_base_probes for exact configs):
  B0  LR + PCA(88) on L2-normalised resp_mean layers 11-22         (C=2e-4)
  B1  LR + PCA(64) on L2-normalised resp_first2 all 25 layers      (C=1e-4)
  B2  LR on top-8 logprob features                                 (C=1.0)
  B3  HistGradientBoosting on the 86 cross-attention features
  B4  LR on the 96 MLP-activation features                         (C=1.0)
  B5  LR on PCA(64) of the 336-dim full per-(layer,head) R→P attention   (C=0.01)
  B6  LR on the 25-dim windowed surprisal-trajectory features      (C=0.01)
  B7  HistGradientBoosting(max_depth=4) on the 24-dim inter-layer L2-distance
      trajectory of resp_mean (‖h_{l+1}-h_l‖ / √d)

Raw-feature layout (89 806-dim, produced by aggregation.py):
  [    0:22400]   resp_mean      (25 layers × 896)
  [22400:44800]   last_token     (25 layers × 896)
  [44800:67200]   resp_first     (25 layers × 896)
  [67200:89600]   resp_first2    (25 layers × 896)
  [89600:89624]   logprob_24
  [89624:89710]   cross_attn_86
  [89710:89806]   mlp_act_96                       ← also fed to every meta-LR
  [89806:89806+K*8]  base-probe OOF blocks (8 dims per seed, K=7 seeds)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize

_HIDDEN_DIM = 896
_N_LAYERS   = 25
_RESP_DIM   = _N_LAYERS * _HIDDEN_DIM   # 22400
N_LOGPROB_FEATS = 24
N_XA_FEATS = 86
N_MLP_FEATS = 96
N_BASE_PROBS = 8  # B0..B7 — see train_base_probes
# v87 multi-seed META avg: K seeds for OOF base prob computation. Each seed gives
# its own bp_oof block, packed sequentially after raw features. The probe trains
# K sub-LRs (one per block) and averages their predictions.
N_OOF_SEEDS = 7  # v125: K=7 unlocked +59bp under focal architecture
OOF_SEEDS = (42, 7, 123, 271, 99, 19, 11)
N_BASE_PROBS_TOTAL = N_BASE_PROBS * N_OOF_SEEDS  # 8 * 7 = 56

# v101: Gaussian noise injection during sub-LR training (regularization via
# implicit ensemble). v99 confirmed +15bp robust at noise_std=0.001, n_repeat=10
# (bit-identical across noise-RNG seeds; rep=20 saturates at same number).
NOISE_STD = 0.002  # v129: noise sweep on K=7 found 0.002 marginally better
N_REPEAT = 10

# v114: focal-loss-like reweighting addresses class 0 (truthful) bias revealed in v112
# error analysis. Class 0 had 20.9% error vs class 1 6.8%. focal_gamma=1.0 yields
# +72bp inner CV (88.97 → 89.69%). γ=2.0 catastrophic; γ=0.5 marginal.
FOCAL_GAMMA = 1.0

# Slice offsets within the 89 806-dim raw feature vector (base-probe blocks follow)
_OFFSET_RESP   = 0
_OFFSET_LAST   = _RESP_DIM           # 22400
_OFFSET_FIRST  = 2 * _RESP_DIM       # 44800
_OFFSET_FIRST2 = 3 * _RESP_DIM       # 67200
_OFFSET_LP     = 4 * _RESP_DIM       # 89600
_OFFSET_XA     = _OFFSET_LP + N_LOGPROB_FEATS  # 89624
_OFFSET_MLP    = _OFFSET_XA + N_XA_FEATS       # 89710
_OFFSET_BASE   = _OFFSET_MLP + N_MLP_FEATS     # 89806

_LOGPROB_FEAT_NAMES = [
    "mean_lp", "std_lp", "min_lp", "max_lp", "med_lp",
    "p10", "p25", "p75", "p90",
    "mk5", "mk10", "mk20", "mk30",
    "mean*sqrtN", "exp(mean)",
    "mean_H", "std_H", "min_H", "max_H",
    "top1_mean", "top5_mean", "top1_std",
    "log_n", "perplexity",
]
_TOP8_NAMES = ['log_n', 'min_lp', 'top5_mean', 'p75', 'mk5',
               'perplexity', 'mean_lp', 'med_lp']
_TOP8_IDX = [_LOGPROB_FEAT_NAMES.index(n) for n in _TOP8_NAMES]


# ---------------------------------------------------------------------------
# Base probe definition (used by solution.py to precompute OOF)
# ---------------------------------------------------------------------------

def _l2_per_layer(X: np.ndarray, n_layers: int) -> np.ndarray:
    n = X.shape[0]
    X3 = X.reshape(n, n_layers, _HIDDEN_DIM)
    out = np.zeros_like(X3)
    for l in range(n_layers):
        out[:, l, :] = normalize(X3[:, l, :])
    return out.reshape(n, n_layers * _HIDDEN_DIM)


def _slice_resp(X, start, end, l2):
    n_layers = end - start
    sliced = X.reshape(X.shape[0], _N_LAYERS, _HIDDEN_DIM)[:, start:end, :] \
              .reshape(X.shape[0], n_layers * _HIDDEN_DIM)
    return _l2_per_layer(sliced, n_layers) if l2 else sliced


# v78b drop-base: keep only B0=v14_p4 (resp L11-22) and B2=first2_all
_LR_PCA_PROBE_CFG = [
    (_OFFSET_RESP,  11, 23, True,  88,  2e-4, 'resp_L11-22'),
    (_OFFSET_FIRST2, 0, 25, True,  64,  1e-4, 'first2_all'),
]


def split_blocks(X: np.ndarray):
    """Return (X_resp, X_last, X_first, X_first2, X_lp, X_xa, X_mlp)."""
    return (X[:, _OFFSET_RESP  :_OFFSET_RESP   + _RESP_DIM],
            X[:, _OFFSET_LAST  :_OFFSET_LAST   + _RESP_DIM],
            X[:, _OFFSET_FIRST :_OFFSET_FIRST  + _RESP_DIM],
            X[:, _OFFSET_FIRST2:_OFFSET_FIRST2 + _RESP_DIM],
            X[:, _OFFSET_LP    :_OFFSET_LP     + N_LOGPROB_FEATS],
            X[:, _OFFSET_XA    :_OFFSET_XA     + N_XA_FEATS],
            X[:, _OFFSET_MLP   :_OFFSET_MLP    + N_MLP_FEATS])


def train_base_probes(X: np.ndarray, y: np.ndarray,
                        X_aux_rp: np.ndarray | None = None,
                        X_aux_sp: np.ndarray | None = None) -> dict:
    """Train the 8 base probes. Order matters — must match predict_base_probes:
      [0] LR-PCA(88) on L2-normalised resp_mean layers 11-22       (C=2e-4)
      [1] LR-PCA(64) on L2-normalised resp_first2 all 25 layers    (C=1e-4)
      [2] LR(C=1.0) on the top-8 logprob features
      [3] HistGradientBoosting on the 86 cross-attention features
      [4] LR(C=1.0) on the 96 MLP-activation features
      [5] LR(C=0.01) on PCA(64) of the 336-dim full R→P attention  (needs X_aux_rp)
      [6] LR(C=0.01) on the 25-dim windowed surprisal trajectory   (needs X_aux_sp)
      [7] HistGradientBoosting(max_depth=4) on the 24-dim inter-layer L2-distance
          trajectory of resp_mean (computed internally from X)
    """
    X_resp, X_last, X_first, X_first2, X_lp, X_xa, X_mlp = split_blocks(X)
    block_map = {_OFFSET_RESP: X_resp, _OFFSET_FIRST2: X_first2}

    art = {'lr_pca': [], 'others': {}}

    for offset, s, e, l2, pca_n, C, name in _LR_PCA_PROBE_CFG:
        block = block_map[offset]
        Xi = _slice_resp(block, s, e, l2)
        sc = StandardScaler()
        pca = PCA(n_components=min(pca_n, Xi.shape[1]), random_state=42)
        clf = LogisticRegression(C=C, class_weight="balanced",
                                 max_iter=2000, solver="lbfgs", random_state=42)
        clf.fit(pca.fit_transform(sc.fit_transform(Xi)), y)
        art['lr_pca'].append((sc, pca, clf, offset, s, e, l2, name))

    lp_top8_sc = StandardScaler().fit(X_lp[:, _TOP8_IDX])
    lr_top8 = LogisticRegression(C=1.0, class_weight="balanced",
                                  max_iter=5000, random_state=42)
    lr_top8.fit(lp_top8_sc.transform(X_lp[:, _TOP8_IDX]), y)
    art['others']['lr_top8'] = (lp_top8_sc, lr_top8)

    hgb_xa = HistGradientBoostingClassifier(
        max_iter=200, max_depth=None, learning_rate=0.05,
        min_samples_leaf=20, random_state=42)
    hgb_xa.fit(X_xa, y)
    art['others']['hgb_xa'] = hgb_xa

    mlp_sc = StandardScaler().fit(X_mlp)
    lr_mlp = LogisticRegression(C=1.0, class_weight="balanced",
                                 max_iter=5000, random_state=42)
    lr_mlp.fit(mlp_sc.transform(X_mlp), y)
    art['others']['lr_mlp'] = (mlp_sc, lr_mlp)

    # v92 6th base: LR(C=0.01) on PCA(64) of attn_v39 full RP features
    if X_aux_rp is not None:
        rp_sc = StandardScaler().fit(X_aux_rp)
        rp_pca = PCA(n_components=min(64, X_aux_rp.shape[1]),
                      random_state=42).fit(rp_sc.transform(X_aux_rp))
        lr_rp = LogisticRegression(C=0.01, class_weight="balanced",
                                    max_iter=2000, random_state=42)
        lr_rp.fit(rp_pca.transform(rp_sc.transform(X_aux_rp)), y)
        art['others']['lr_pca_rp'] = (rp_sc, rp_pca, lr_rp)

    # v117 7th base: LR(C=0.01) on surprisal_v108 (25-dim windowed surprisal)
    if X_aux_sp is not None:
        sp_sc = StandardScaler().fit(X_aux_sp)
        lr_sp = LogisticRegression(C=0.01, class_weight="balanced",
                                     max_iter=5000, random_state=42)
        lr_sp.fit(sp_sc.transform(X_aux_sp), y)
        art['others']['lr_sp'] = (sp_sc, lr_sp)

    # v119 8th base: HGB on T2_dist (inter-layer L2 distance, 24-dim, from X_resp)
    H = X_resp.reshape(-1, _N_LAYERS, _HIDDEN_DIM)
    T2 = np.linalg.norm(H[:, 1:] - H[:, :-1], axis=2) / np.sqrt(_HIDDEN_DIM)  # (N, 24)
    hgb_t2 = HistGradientBoostingClassifier(
        max_iter=200, max_depth=4, learning_rate=0.05, random_state=42)
    hgb_t2.fit(T2, y)
    art['others']['hgb_t2'] = hgb_t2

    return art


def predict_base_probes(art: dict, X: np.ndarray,
                         X_aux_rp: np.ndarray | None = None,
                         X_aux_sp: np.ndarray | None = None) -> np.ndarray:
    """Return (N, 8) array of base-probe P(hallucinated) in the canonical order.

    X_aux_rp / X_aux_sp must be supplied when their respective probe was trained.
    """
    X_resp, X_last, X_first, X_first2, X_lp, X_xa, X_mlp = split_blocks(X)
    block_map = {_OFFSET_RESP: X_resp, _OFFSET_FIRST2: X_first2}

    probs = []
    for sc, pca, clf, offset, s, e, l2, name in art['lr_pca']:
        block = block_map[offset]
        Xi = _slice_resp(block, s, e, l2)
        Xi_proc = pca.transform(sc.transform(Xi))
        probs.append(clf.predict_proba(Xi_proc)[:, 1])

    sc, lr = art['others']['lr_top8']
    probs.append(lr.predict_proba(sc.transform(X_lp[:, _TOP8_IDX]))[:, 1])
    probs.append(art['others']['hgb_xa'].predict_proba(X_xa)[:, 1])
    sc, lr = art['others']['lr_mlp']
    probs.append(lr.predict_proba(sc.transform(X_mlp))[:, 1])

    if 'lr_pca_rp' in art['others']:
        if X_aux_rp is None:
            raise ValueError("X_aux_rp must be provided when 6th base is present")
        rp_sc, rp_pca, rp_lr = art['others']['lr_pca_rp']
        probs.append(rp_lr.predict_proba(rp_pca.transform(rp_sc.transform(X_aux_rp)))[:, 1])

    if 'lr_sp' in art['others']:
        if X_aux_sp is None:
            raise ValueError("X_aux_sp must be provided when 7th base is present")
        sp_sc, sp_lr = art['others']['lr_sp']
        probs.append(sp_lr.predict_proba(sp_sc.transform(X_aux_sp))[:, 1])

    if 'hgb_t2' in art['others']:
        H = X_resp.reshape(-1, _N_LAYERS, _HIDDEN_DIM)
        T2 = np.linalg.norm(H[:, 1:] - H[:, :-1], axis=2) / np.sqrt(_HIDDEN_DIM)
        probs.append(art['others']['hgb_t2'].predict_proba(T2)[:, 1])

    return np.column_stack(probs)


# ---------------------------------------------------------------------------
# Main probe — meta-LR only
# ---------------------------------------------------------------------------

class HallucinationProbe(nn.Module):
    """Multi-seed meta-LR(C=10) ensemble on (5 base probs + 96 MLP features).

    Trains K=N_OOF_SEEDS sub-LRs, one per OOF base prob arrangement (each block
    of 5 columns appended after the MLP block in X). predict_proba averages
    sub-LR outputs.

    X is shape (N, FEAT_DIM_RAW + K*N_BASE_PROBS). The k-th base-prob block sits
    at columns [_OFFSET_BASE + k*N_BASE_PROBS : _OFFSET_BASE + (k+1)*N_BASE_PROBS].
    """

    def __init__(self) -> None:
        super().__init__()
        self._threshold: float = 0.5
        self._train_prior: float = 0.7
        self._sub_probes: list = []  # list of (scaler, lr) tuples, length K

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Use predict / predict_proba directly.")

    @staticmethod
    def _meta_features_for_seed(X: np.ndarray, seed_idx: int) -> np.ndarray:
        """Build (logodds + mlp) feature vector for one of K seed slots."""
        X_mlp  = X[:, _OFFSET_MLP :_OFFSET_MLP  + N_MLP_FEATS]
        offset = _OFFSET_BASE + seed_idx * N_BASE_PROBS
        X_base = X[:, offset:offset + N_BASE_PROBS]
        eps = 1e-6
        X_base_clip = np.clip(X_base, eps, 1 - eps)
        X_log_odds = np.log(X_base_clip / (1 - X_base_clip))
        return np.concatenate([X_log_odds, X_mlp], axis=1)  # (N, N_BASE_PROBS + 96)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HallucinationProbe":
        self._train_prior = float(np.mean(y))
        self._sub_probes = []
        rng = np.random.RandomState(42)
        n_pos = int((y == 1).sum())
        n_neg = int((y == 0).sum())
        cw0 = len(y) / (2.0 * n_neg)
        cw1 = len(y) / (2.0 * n_pos)
        for k in range(N_OOF_SEEDS):
            meta_feat = self._meta_features_for_seed(X, k)
            repeats = []
            for r in range(N_REPEAT):
                if NOISE_STD > 0:
                    noisy = meta_feat + rng.normal(0, NOISE_STD, meta_feat.shape).astype(np.float32)
                else:
                    noisy = meta_feat
                sc = StandardScaler().fit(noisy)
                Xs = sc.transform(noisy)
                if FOCAL_GAMMA > 0:
                    lr0 = LogisticRegression(C=10.0, class_weight="balanced",
                                               max_iter=5000, random_state=42 + r)
                    lr0.fit(Xs, y)
                    p_tr = lr0.predict_proba(Xs)[:, 1]
                    p_correct = np.where(y == 1, p_tr, 1.0 - p_tr)
                    focal_w = (1.0 - p_correct) ** FOCAL_GAMMA
                    sw = focal_w * np.where(y == 1, cw1, cw0)
                    lr = LogisticRegression(C=10.0, max_iter=5000, random_state=42 + r)
                    lr.fit(Xs, y, sample_weight=sw)
                else:
                    lr = LogisticRegression(C=10.0, class_weight="balanced",
                                             max_iter=5000, random_state=42 + r)
                    lr.fit(Xs, y)
                repeats.append((sc, lr))
            self._sub_probes.append(repeats)
        print(f"  [multi-seed-meta + noise + focal gamma={FOCAL_GAMMA}] K={N_OOF_SEEDS} x R={N_REPEAT} sub-LRs on {meta_feat.shape}")
        return self

    def fit_hyperparameters(self, X_val: np.ndarray, y_val: np.ndarray) -> "HallucinationProbe":
        """Combo threshold (acc + prior matching, α=0.5) on AVERAGED predictions."""
        from sklearn.metrics import accuracy_score
        probs = self.predict_proba(X_val)[:, 1]
        candidates = np.unique(np.concatenate([probs, np.linspace(0.0, 1.0, 201)]))
        best_threshold, best_score = 0.5, -1.0
        for t in candidates:
            preds = (probs >= t).astype(int)
            score = accuracy_score(y_val, preds)
            if score > best_score:
                best_score, best_threshold = score, float(t)
        t_acc = best_threshold
        t_prior = float(np.percentile(probs, (1.0 - self._train_prior) * 100.0))
        # Combine the accuracy-tuned and prior-matched thresholds (alpha plateau
        # 0.38-0.44; 0.42 has the lowest variance across folds).
        ALPHA = 0.42
        self._threshold = ALPHA * t_acc + (1.0 - ALPHA) * t_prior
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= self._threshold).astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Average across K sub-probes × R noise repeats."""
        sub_probs = []
        for k, repeats in enumerate(self._sub_probes):
            meta_feat = self._meta_features_for_seed(X, k)
            rep_probs = []
            for sc, lr in repeats:
                rep_probs.append(lr.predict_proba(sc.transform(meta_feat))[:, 1])
            sub_probs.append(np.mean(rep_probs, axis=0))
        avg_p1 = np.mean(sub_probs, axis=0)
        return np.column_stack([1 - avg_p1, avg_p1])
