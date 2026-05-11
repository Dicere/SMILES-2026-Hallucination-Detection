"""
aggregation.py — Token aggregation strategy and feature extraction
               (student-implemented).

9-way Late Fusion (v45 best, CV=81.55% seed=42, 81.15% multi-seed mean):

Returns concatenated feature vector per sample (89806-dim total):
  [    0:22400]  resp_mean      — mean over response tokens, all 25 layers
  [22400:44800]  last_token     — last real token, all 25 layers
  [44800:67200]  resp_first     — first response token, all 25 layers
  [67200:89600]  resp_first2    — mean of first 2 response tokens, all 25 layers
  [89600:89624]  logprob_24     — 24 per-sample stats over response logprobs
  [89624:89710]  cross_attn_86  — R→P attention features (24 trans layers × 14 heads)
  [89710:89806]  mlp_act_96     — MLP intermediate activation stats (24 layers × 4)

Probes (handled in probe.py):
  P1: resp_mean L12-19 L2 pca=88 C=1e-4               w=0.311
  P2: last_all25 L2 pca=64 C=1e-5                     w=0.129
  P4: resp_mean L11-22 L2 pca=88 C=2e-4               w=0.078
  P5: HGB on full 24 logprob features                 w=0.018
  P6: LR on top-8 logprob features                    w=0.060
  P7: LR on resp_first L0-12 L2 pca=64 C=1e-5         w=0.200
  P8: LR on resp_first2 all25 L2 pca=64 C=1e-4        w=0.075
  P9: HGB on 86 cross-attn features                   w=0.060
  P10: LR(C=1.0) on 96 MLP activation features (NEW v45) w=0.070
"""

from __future__ import annotations

import numpy as np
import torch

_HIDDEN_DIM = 896
_N_LAYERS   = 25  # 1 embedding + 24 transformer
_RESP_DIM   = _N_LAYERS * _HIDDEN_DIM  # 22400 each block
N_LOGPROB_FEATS = 24

# Cross-attention features: 24 trans layers × 14 heads
_N_LAYERS_TRANS = 24
N_HEADS = 14
N_XA_FEATS = _N_LAYERS_TRANS + N_HEADS + _N_LAYERS_TRANS + _N_LAYERS_TRANS  # 86

# MLP activation stats: 24 trans layers × 4 stats
N_MLP_STATS = 4
N_MLP_FEATS = _N_LAYERS_TRANS * N_MLP_STATS  # 96

# The "raw" feature vector produced by this module. solution.py then appends the
# base-probe OOF columns (N_BASE_PROBS * N_OOF_SEEDS of them — those counts live
# in probe.py, the single source of truth), giving the full feature matrix.
FEAT_DIM_RAW = 4 * _RESP_DIM + N_LOGPROB_FEATS + N_XA_FEATS + N_MLP_FEATS  # 89806


def _percentile(arr: np.ndarray, q: float) -> float:
    return float(np.percentile(arr, q)) if arr.size else 0.0


def _summarize_logprobs(logprobs: np.ndarray, entropies: np.ndarray,
                        top1: np.ndarray, top5: np.ndarray) -> np.ndarray:
    """Compute the 24 per-sample features."""
    n = logprobs.size
    if n == 0:
        return np.zeros(N_LOGPROB_FEATS, dtype=np.float32)

    mean_lp = float(logprobs.mean())
    std_lp  = float(logprobs.std()) if n > 1 else 0.0
    min_lp  = float(logprobs.min())
    max_lp  = float(logprobs.max())
    med_lp  = float(np.median(logprobs))
    p10 = _percentile(logprobs, 10)
    p25 = _percentile(logprobs, 25)
    p75 = _percentile(logprobs, 75)
    p90 = _percentile(logprobs, 90)

    sorted_lp = np.sort(logprobs)
    def _mink(k_pct: float) -> float:
        k = max(1, int(np.ceil(n * k_pct / 100.0)))
        return float(sorted_lp[:k].mean())

    mk5  = _mink(5)
    mk10 = _mink(10)
    mk20 = _mink(20)
    mk30 = _mink(30)

    mean_x_sqrtn = mean_lp * float(np.sqrt(n))
    exp_mean     = float(np.exp(mean_lp))

    mean_H = float(entropies.mean()) if entropies.size else 0.0
    std_H  = float(entropies.std()) if entropies.size > 1 else 0.0
    min_H  = float(entropies.min()) if entropies.size else 0.0
    max_H  = float(entropies.max()) if entropies.size else 0.0

    mean_top1 = float(top1.mean()) if top1.size else 0.0
    mean_top5 = float(top5.mean()) if top5.size else 0.0
    std_top1  = float(top1.std()) if top1.size > 1 else 0.0

    log_n      = float(np.log(n + 1))
    perplexity = min(float(np.exp(-mean_lp)), 1e6)

    return np.array([
        mean_lp, std_lp, min_lp, max_lp, med_lp,
        p10, p25, p75, p90,
        mk5, mk10, mk20, mk30,
        mean_x_sqrtn, exp_mean,
        mean_H, std_H, min_H, max_H,
        mean_top1, mean_top5, std_top1,
        log_n, perplexity,
    ], dtype=np.float32)


def _compute_logprob_feats(logits_sample: torch.Tensor,
                           input_ids_sample: torch.Tensor,
                           real_len: int, resp_start: int) -> np.ndarray:
    """Per-token logprob stats for a single sample.

    logits_sample: (T, V) — log-softmax-able tensor
    input_ids_sample: (T,) — token ids
    """
    rs = max(1, min(int(resp_start), real_len - 1))
    if rs >= real_len:
        return np.zeros(N_LOGPROB_FEATS, dtype=np.float32)

    pred_logits = logits_sample[rs - 1:real_len - 1].float()  # (n, V)
    target_ids  = input_ids_sample[rs:real_len]                # (n,)
    log_probs = torch.log_softmax(pred_logits, dim=-1)
    tok_lp = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)

    top_p, _ = torch.topk(log_probs.exp(), k=5, dim=-1)
    top1 = top_p[:, 0]
    top5 = top_p.sum(dim=-1)
    probs = log_probs.exp()
    entropy = -(probs * log_probs).sum(dim=-1)

    return _summarize_logprobs(
        tok_lp.cpu().numpy().astype(np.float64),
        entropy.cpu().numpy().astype(np.float64),
        top1.cpu().numpy().astype(np.float64),
        top5.cpu().numpy().astype(np.float64),
    )


def _compute_mlp_feats(mlp_intermediates, real_len: int, resp_start: int) -> np.ndarray:
    """Per-layer MLP activation statistics for a single sample.

    mlp_intermediates: dict {layer_idx (0..23): tensor of shape (T, D_mlp)}
    Returns: (N_MLP_FEATS,) — 4 stats × 24 layers.
    """
    rs = max(1, min(int(resp_start), real_len - 1))
    if rs >= real_len:
        return np.zeros(N_MLP_FEATS, dtype=np.float32)

    feats = np.zeros(N_MLP_FEATS, dtype=np.float32)
    for l in range(_N_LAYERS_TRANS):
        if l not in mlp_intermediates:
            continue
        act = mlp_intermediates[l].float()       # (T, D)
        resp_act = act[rs:real_len, :]
        if resp_act.size(0) == 0:
            continue
        norms = resp_act.norm(dim=-1)            # (n_resp,)
        mean_act = resp_act.mean(dim=0)          # (D,)
        feats[l * 4 + 0] = float(mean_act.norm().item())
        feats[l * 4 + 1] = float(norms.mean().item())
        feats[l * 4 + 2] = float(resp_act.abs().max().item())
        feats[l * 4 + 3] = float(norms.std().item()) if norms.size(0) > 1 else 0.0
    return feats


def _compute_xa_feats(attentions, real_len: int, resp_start: int) -> np.ndarray:
    """Cross-attention features for a single sample.

    attentions: tuple of n_trans (24) tensors, each (n_heads, T, T) for this sample.
    Returns: (N_XA_FEATS,) — per-layer mean R→P, per-head mean R→P (avg over layers),
             per-layer entropy of R→P attention, per-layer max R→P attention.
    """
    rs = max(1, min(int(resp_start), real_len - 1))
    if rs >= real_len or rs == 0:
        return np.zeros(N_XA_FEATS, dtype=np.float32)

    n_layers = len(attentions)  # 24
    n_heads = attentions[0].shape[0]

    per_layer_mean = np.zeros(n_layers, dtype=np.float32)
    per_layer_entropy = np.zeros(n_layers, dtype=np.float32)
    per_layer_max = np.zeros(n_layers, dtype=np.float32)
    per_head_sum = np.zeros(n_heads, dtype=np.float32)

    for l, att in enumerate(attentions):
        # att: (n_heads, T, T) — attention weights from query position to key position
        # We want att[head, q in [rs, real_len), k in [0, rs)]
        rp = att[:, rs:real_len, :rs].float()  # (n_heads, n_resp, n_prompt)
        mean_per_head = rp.mean(dim=(1, 2))     # (n_heads,)
        per_layer_mean[l] = float(mean_per_head.mean().item())
        per_head_sum += mean_per_head.cpu().numpy()
        per_layer_max[l] = float(rp.max().item())
        # entropy of total attention received by each prompt token
        att_dist = rp.sum(dim=(0, 1))           # (n_prompt,)
        if att_dist.sum() > 0:
            p = (att_dist / att_dist.sum()).cpu().numpy() + 1e-12
            per_layer_entropy[l] = -float((p * np.log(p)).sum())
        else:
            per_layer_entropy[l] = 0.0

    per_head_mean = per_head_sum / max(n_layers, 1)

    return np.concatenate([per_layer_mean, per_head_mean,
                           per_layer_entropy, per_layer_max]).astype(np.float32)


def aggregate(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    resp_start: int | None = None,
    logits: torch.Tensor | None = None,
    input_ids: torch.Tensor | None = None,
    attentions: tuple | None = None,
    mlp_intermediates: dict | None = None,
) -> torch.Tensor:
    """Return all features = 89806-dim.

    Layout: [resp_mean | last | first | first2 | logprob | cross_attn | mlp]

    Args:
        hidden_states:      (n_layers, seq_len, hidden_dim)
        attention_mask:     (seq_len,)
        resp_start:         First token index of assistant response.
        logits:             (seq_len, vocab) — optional; if None, logprob feats=0
        input_ids:          (seq_len,) — required if logits is provided
        attentions:         tuple of n_trans (24) tensors, each (n_heads, T, T)
        mlp_intermediates:  dict {layer_idx: (T, D_mlp)} from forward hooks
    """
    real_len = int(attention_mask.sum().item())
    if resp_start is None:
        resp_start = max(1, int(real_len * 0.60))
    rs = min(int(resp_start), real_len - 1)
    rs = max(rs, 1)

    # resp_mean (current P1/P4 source)
    resp_vecs = hidden_states[:, rs:real_len, :]
    if resp_vecs.size(1) > 0:
        resp_mean = resp_vecs.mean(dim=1)              # (n_layers, H)
        resp_first = resp_vecs[:, 0, :]                # (n_layers, H)
        n_first2 = min(2, resp_vecs.size(1))
        resp_first2 = resp_vecs[:, :n_first2, :].mean(dim=1)
    else:
        resp_mean = hidden_states[:, rs - 1, :]
        resp_first = hidden_states[:, rs - 1, :]
        resp_first2 = hidden_states[:, rs - 1, :]

    # Last real token (P2 source)
    last_idx = real_len - 1
    last_tok = hidden_states[:, last_idx, :]           # (n_layers, H)

    # Logprob feats
    if logits is not None and input_ids is not None:
        lp_feats = _compute_logprob_feats(logits, input_ids, real_len, rs)
        lp_feats_t = torch.from_numpy(lp_feats).to(hidden_states.device)
    else:
        lp_feats_t = torch.zeros(N_LOGPROB_FEATS, device=hidden_states.device)

    # Cross-attn feats
    if attentions is not None:
        xa_feats = _compute_xa_feats(attentions, real_len, rs)
        xa_feats_t = torch.from_numpy(xa_feats).to(hidden_states.device)
    else:
        xa_feats_t = torch.zeros(N_XA_FEATS, device=hidden_states.device)

    # MLP activation feats
    if mlp_intermediates is not None:
        mlp_feats = _compute_mlp_feats(mlp_intermediates, real_len, rs)
        mlp_feats_t = torch.from_numpy(mlp_feats).to(hidden_states.device)
    else:
        mlp_feats_t = torch.zeros(N_MLP_FEATS, device=hidden_states.device)

    return torch.cat([
        resp_mean.reshape(-1).float(),
        last_tok.reshape(-1).float(),
        resp_first.reshape(-1).float(),
        resp_first2.reshape(-1).float(),
        lp_feats_t.float(),
        xa_feats_t.float(),
        mlp_feats_t.float(),
    ], dim=0)


def extract_geometric_features(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    resp_start: int | None = None,
) -> torch.Tensor:
    """Geometric features (unused — tested in iter 4, no improvement)."""
    real_len = int(attention_mask.sum().item())
    if resp_start is None:
        resp_start = max(1, int(real_len * 0.60))
    rs = min(int(resp_start), real_len - 1)

    resp_vecs = hidden_states[:, rs:real_len, :].float()
    resp_mean = resp_vecs.mean(dim=1)

    layer_norms = resp_mean.norm(dim=-1)
    a = resp_mean[:-1]
    b = resp_mean[1:]
    cos_sims = torch.nn.functional.cosine_similarity(a, b, dim=-1)
    log_resp_len = torch.tensor(
        [float(real_len - rs)], device=hidden_states.device).log1p()

    return torch.cat([layer_norms, cos_sims, log_resp_len], dim=0).float()


def aggregation_and_feature_extraction(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    use_geometric: bool = False,
    resp_start: int | None = None,
    logits: torch.Tensor | None = None,
    input_ids: torch.Tensor | None = None,
    attentions: tuple | None = None,
    mlp_intermediates: dict | None = None,
) -> torch.Tensor:
    """Main entry point. Returns 89806-dim vector:
    4 hidden aggs + 24 logprob + 86 xa + 96 mlp."""
    return aggregate(hidden_states, attention_mask,
                     resp_start=resp_start,
                     logits=logits, input_ids=input_ids,
                     attentions=attentions,
                     mlp_intermediates=mlp_intermediates)
