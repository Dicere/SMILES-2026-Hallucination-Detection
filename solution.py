"""
Hallucination Detection in Small Language Models — main entry point.

Run:
    python solution.py

What it does:
  1. Loads Qwen2.5-0.5B (eager attention so attention weights are exposed).
  2. For every train/test sample, in ONE forward pass, extracts:
       • hidden-state aggregations + log-prob stats + cross-attention + MLP
         activations           → aggregation.py  (89 806-dim "raw" feature vector)
       • full per-(layer,head) response→prompt attention  (336-dim)   [base #6 input]
       • windowed surprisal-trajectory features            (25-dim)   [base #7 input]
  3. Builds out-of-fold predictions of 8 base probes for K=7 stratified
     5-fold arrangements, appends them to the raw features.
  4. Trains the meta probe (HallucinationProbe), runs the official k-fold
     evaluation → results.json.
  5. Tunes the decision threshold on inner-OOF predictions, fits the final
     probe on all non-test data, predicts the competition test set
     → predictions.csv.

# Files you can edit:
    - aggregation.py — layer selection, token pooling, hand-crafted features
    - probe.py       — HallucinationProbe (the classifier) + base-probe definitions
    - splitting.py   — train / validation / test split strategy
# Fixed infrastructure (do not edit)
    - model.py       — LLM loader (get_model_and_tokenizer)
    - evaluate.py    — evaluation loop, summary table, JSON output

# Data Format — ChatML and Special Tokens
    The `prompt` column uses ChatML, the conversation template built into Qwen:
        <|im_start|>system
        You are a helpful assistant.<|im_end|>
        <|im_start|>user
        ... question and context ... <|im_end|>
        <|im_start|>assistant
    `<|im_start|>` opens a turn (role follows), `<|im_end|>` closes it,
    `<|endoftext|>` is the EOS token appended to the model's response.
    The `prompt` ends right after `<|im_start|>assistant\n`; the `response`
    column holds the generated text.  We feed `prompt + response` to the
    feature extractor so the hidden states capture the joint representation —
    the hallucination signal lives there.
"""

import time
import warnings

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

warnings.filterwarnings("ignore")  # silence sklearn convergence / numeric warnings

from aggregation import aggregation_and_feature_extraction
from evaluate import print_summary, run_evaluation, save_predictions, save_results
from model import MAX_LENGTH, get_model_and_tokenizer
from probe import HallucinationProbe
from splitting import split_data

# ---------------------------------------------------------------------
DATA_FILE        = "./data/dataset.csv"   # labelled training data
TEST_FILE        = "./data/test.csv"      # competition test set (labels are null)
OUTPUT_FILE      = "results.json"         # evaluation summary
PREDICTIONS_FILE = "predictions.csv"      # predicted labels for the test set
BATCH_SIZE       = 4
USE_GEOMETRIC    = False                  # geo features tested: no improvement over base

assert OUTPUT_FILE == "results.json"
assert PREDICTIONS_FILE == "predictions.csv"

# --- inline feature extractors used in addition to aggregation.py ----------
# (these reuse the same forward pass; see extract_attn_v39.py / extract_surprisal_v108.py
#  for the standalone versions that produced the original cached .npz files.)

_N_TRANS_LAYERS = 24
_N_HEADS        = 14
N_FULL_RP       = _N_TRANS_LAYERS * _N_HEADS          # 336  → base probe #6 input
N_SURP_WINDOWS  = 5
N_SURP_FEATS    = N_SURP_WINDOWS * 4 + 1 + (N_SURP_WINDOWS - 1)  # 25 → base probe #7 input


def _compute_full_rp(attentions, attention_mask, resp_start) -> np.ndarray:
    """Mean response→prompt attention for every (layer, head) — 336-dim.

    Mirrors extract_attn_v39.py::_extract_one (the `full_rp` part).
    `attentions`: tuple of 24 tensors, each (n_heads, T, T) for one sample.
    """
    real_len = int(attention_mask.sum().item())
    rs = max(1, min(int(resp_start), real_len - 1))
    if rs >= real_len or rs == 0:
        return np.zeros(N_FULL_RP, dtype=np.float32)
    n_layers = len(attentions)
    n_heads = attentions[0].shape[0]
    full_rp = np.zeros((n_layers, n_heads), dtype=np.float32)
    for l, att in enumerate(attentions):
        att_real = att[:, :real_len, :real_len].float()
        rp = att_real[:, rs:real_len, :rs]            # (n_heads, n_resp, n_prompt)
        full_rp[l, :] = rp.mean(dim=(1, 2)).cpu().numpy()
    return full_rp.flatten().astype(np.float32)


def _windowed_surprisal_stats(logprobs: np.ndarray) -> np.ndarray:
    """5 equal-position windows × {mean,std,min,max} + slope + 4 adjacent diffs = 25.

    Mirrors extract_surprisal_v108.py::_windowed_stats.
    """
    n = logprobs.size
    if n == 0:
        return np.zeros(N_SURP_FEATS, dtype=np.float32)
    if n < N_SURP_WINDOWS:
        logprobs = np.tile(logprobs, int(np.ceil(N_SURP_WINDOWS / n)))[:N_SURP_WINDOWS]
        n = N_SURP_WINDOWS
    edges = np.linspace(0, n, N_SURP_WINDOWS + 1).astype(int)
    feats, means = [], np.zeros(N_SURP_WINDOWS)
    for i in range(N_SURP_WINDOWS):
        a, b = edges[i], edges[i + 1]
        if b <= a:
            b = a + 1
        chunk = logprobs[a:b]
        m = float(chunk.mean()); means[i] = m
        feats.extend([m, float(chunk.std()) if chunk.size > 1 else 0.0,
                      float(chunk.min()), float(chunk.max())])
    feats.append(float(np.polyfit(np.arange(N_SURP_WINDOWS, dtype=np.float64), means, 1)[0]))
    for i in range(N_SURP_WINDOWS - 1):
        feats.append(float(means[i + 1] - means[i]))
    return np.array(feats, dtype=np.float32)


def _compute_surprisal(logits_i, input_ids_i, attention_mask_i, resp_start) -> np.ndarray:
    """Per-token response log-probs → windowed surprisal trajectory (25-dim).

    Mirrors extract_surprisal_v108.py::extract_features (the per-sample body).
    """
    real_len = int(attention_mask_i.sum().item())
    r_start = max(1, min(int(resp_start), real_len - 1))
    log_probs_full = torch.log_softmax(logits_i.float(), dim=-1)
    target_ids = input_ids_i[r_start:real_len]
    pred_log_probs = log_probs_full[r_start - 1:real_len - 1]
    if target_ids.numel() == 0 or pred_log_probs.numel() == 0:
        return np.zeros(N_SURP_FEATS, dtype=np.float32)
    tok_logprobs = pred_log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
    return _windowed_surprisal_stats(tok_logprobs.cpu().numpy().astype(np.float64))


# ---------------------------------------------------------------------
def _build_model_and_hooks(device):
    """Load Qwen2.5-0.5B with eager attention (so output_attentions works) and
    register forward hooks to capture each MLP block's (gate*up) activation."""
    _, tokenizer = get_model_and_tokenizer()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B",
        output_hidden_states=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    model.eval(); model.to(device)

    mlp_capture: dict = {}
    for _idx, _layer in enumerate(model.model.layers):
        def _make_hook(_i):
            def _hook(_mod, _inp, _out):
                mlp_capture[_i] = _inp[0].detach()
            return _hook
        _layer.mlp.down_proj.register_forward_hook(_make_hook(_idx))
    return model, tokenizer, mlp_capture


def _resp_starts(prompts, tokenizer):
    out = []
    for p in prompts:
        ids = tokenizer(p, truncation=True, max_length=MAX_LENGTH,
                        add_special_tokens=True)["input_ids"]
        out.append(len(ids))
    return out


def _extract(texts, prompts, model, tokenizer, mlp_capture, device, desc):
    """One forward pass per mini-batch → (X_raw, X_full_rp, X_surp) for all samples."""
    resp_starts = _resp_starts(prompts, tokenizer)
    feats, rps, surps = [], [], []
    for start in tqdm(range(0, len(texts), BATCH_SIZE), desc=desc, unit="batch"):
        batch_texts = texts[start:start + BATCH_SIZE]
        enc = tokenizer(batch_texts, return_tensors="pt", padding=True,
                        truncation=True, max_length=MAX_LENGTH)
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        mlp_capture.clear()
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask,
                            output_attentions=True)
        hidden = torch.stack(outputs.hidden_states, dim=1).float()
        logits = outputs.logits
        atts = outputs.attentions
        mask = attention_mask.cpu()
        for i in range(hidden.size(0)):
            gi = start + i
            sample_atts = tuple(atts[l][i] for l in range(len(atts)))
            sample_mlp = {l: mlp_capture[l][i] for l in mlp_capture}
            feat = aggregation_and_feature_extraction(
                hidden[i], mask[i], use_geometric=USE_GEOMETRIC,
                resp_start=resp_starts[gi], logits=logits[i], input_ids=input_ids[i],
                attentions=sample_atts, mlp_intermediates=sample_mlp)
            feats.append(feat.cpu())
            rps.append(_compute_full_rp(sample_atts, attention_mask[i], resp_starts[gi]))
            surps.append(_compute_surprisal(logits[i], input_ids[i],
                                             attention_mask[i], resp_starts[gi]))
    X_raw = np.vstack([f.numpy() for f in feats])
    X_rp  = np.vstack(rps).astype(np.float32)
    X_sp  = np.vstack(surps).astype(np.float32)
    return X_raw, X_rp, X_sp


# ---------------------------------------------------------------------
if __name__ == "__main__":
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Device : {device}  |  Max length : {MAX_LENGTH} tokens  |  Geometric feats : {USE_GEOMETRIC}")

    df = pd.read_csv(DATA_FILE)
    all_texts   = [f"{r['prompt']}{r['response']}" for _, r in df.iterrows()]
    all_prompts = [f"{r['prompt']}" for _, r in df.iterrows()]
    y = np.array([int(float(h)) for h in df["label"]])
    print(f"Loaded {len(y)} samples ({int(y.sum())} hallucinated / {int((y == 0).sum())} truthful)")

    model, tokenizer, mlp_capture = _build_model_and_hooks(device)

    # ── 1. Extract features for the training set ─────────────────────────────
    t0 = time.time()
    X_raw, X_train_full_rp, X_train_sp = _extract(
        all_texts, all_prompts, model, tokenizer, mlp_capture, device,
        desc="Extract train")
    extract_time = time.time() - t0
    print(f"Train features: raw {X_raw.shape}, full_rp {X_train_full_rp.shape}, "
          f"surprisal {X_train_sp.shape}  ({extract_time:.1f}s)")

    # ── 2. Multi-seed cascading: OOF predictions of the base probes ──────────
    from probe import (train_base_probes, predict_base_probes,
                       N_BASE_PROBS, N_OOF_SEEDS, OOF_SEEDS)
    from sklearn.model_selection import StratifiedKFold

    print(f"Precomputing K={N_OOF_SEEDS} base-probe OOF arrays (seeds {OOF_SEEDS}) ...")
    bp_blocks = []
    for s in OOF_SEEDS:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
        bp_oof = np.zeros((len(X_raw), N_BASE_PROBS), dtype=np.float32)
        for tr, te in skf.split(np.arange(len(X_raw)), y):
            art = train_base_probes(X_raw[tr], y[tr],
                                    X_aux_rp=X_train_full_rp[tr], X_aux_sp=X_train_sp[tr])
            bp_oof[te] = predict_base_probes(art, X_raw[te],
                                             X_aux_rp=X_train_full_rp[te], X_aux_sp=X_train_sp[te])
        bp_blocks.append(bp_oof)
        print(f"  seed={s} OOF base probs computed")
    X_base_oof = np.concatenate(bp_blocks, axis=1)            # (N, K*N_BASE_PROBS)
    X = np.concatenate([X_raw, X_base_oof], axis=1).astype(np.float32)
    print(f"Feature matrix : {X.shape}  ({X_raw.shape[1]} raw + {N_OOF_SEEDS}x{N_BASE_PROBS} base-probe OOF)")

    # ── 3. Official k-fold evaluation → results.json ─────────────────────────
    splits = split_data(y, df)
    print(f"Splits : {len(splits)} fold(s)")
    for i, (tr, va, te) in enumerate(splits):
        print(f"  Fold {i + 1}: train={len(tr)}  val={len(va) if va is not None else 'N/A'}  test={len(te)}")
    fold_results = run_evaluation(splits, X, y, HallucinationProbe)
    print_summary(fold_results, X.shape[1], len(X), extract_time)
    save_results(fold_results, X.shape[1], len(X), extract_time, OUTPUT_FILE)

    # ── 4. Extract features for the competition test set ─────────────────────
    df_test     = pd.read_csv(TEST_FILE)
    test_texts  = [f"{r['prompt']}{r['response']}" for _, r in df_test.iterrows()]
    test_prompts = [f"{r['prompt']}" for _, r in df_test.iterrows()]
    test_ids    = df_test.index
    X_test_raw, X_test_full_rp, X_test_sp = _extract(
        test_texts, test_prompts, model, tokenizer, mlp_capture, device,
        desc="Extract test")
    print(f"Test features: raw {X_test_raw.shape}")

    # Base-probe predictions for the test set: train base probes once on the full
    # training set, replicate the predictions K times (only the OOF training-time
    # arrangement differs across seeds; the inference output is the same).
    art_full = train_base_probes(X_raw, y, X_aux_rp=X_train_full_rp, X_aux_sp=X_train_sp)
    X_base_test_single = predict_base_probes(art_full, X_test_raw,
                                             X_aux_rp=X_test_full_rp, X_aux_sp=X_test_sp).astype(np.float32)
    X_base_test = np.tile(X_base_test_single, (1, N_OOF_SEEDS))
    X_test = np.concatenate([X_test_raw, X_base_test], axis=1).astype(np.float32)
    print(f"X_test shape: {X_test.shape}")

    # ── 5. Threshold tuning on inner-OOF + final probe → predictions.csv ─────
    # A single inner holdout for thresholding is noisy (~62 samples). Instead we
    # run an inner 5-fold CV over all non-test samples, pick the threshold that
    # maximises accuracy on those OOF predictions, then fit the final probe on
    # ALL non-test samples.
    from sklearn.metrics import accuracy_score
    idx_non_test = np.unique(np.concatenate([
        np.concatenate([idx_tr, idx_va]) if idx_va is not None else idx_tr
        for idx_tr, idx_va, _ in splits]))
    y_non_test = y[idx_non_test]
    X_non_test = X[idx_non_test]
    print("Computing OOF probabilities for global threshold tuning ...")
    inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = np.zeros(len(idx_non_test))
    for inner_tr, inner_va in inner_skf.split(np.arange(len(idx_non_test)), y_non_test):
        ip = HallucinationProbe()
        ip.fit(X_non_test[inner_tr], y_non_test[inner_tr])
        oof_probs[inner_va] = ip.predict_proba(X_non_test[inner_va])[:, 1]

    cand = np.unique(np.concatenate([oof_probs, np.linspace(0.0, 1.0, 201)]))
    t_acc, best_oof_acc = 0.5, 0.0
    for t in cand:
        a = accuracy_score(y_non_test, (oof_probs >= t).astype(int))
        if a > best_oof_acc:
            best_oof_acc, t_acc = a, float(t)
    train_prior = float(np.mean(y_non_test))
    t_prior = float(np.percentile(oof_probs, (1.0 - train_prior) * 100.0))
    ALPHA = 0.42
    best_t = ALPHA * t_acc + (1.0 - ALPHA) * t_prior
    print(f"OOF threshold tuning: t_acc={t_acc:.4f}  t_prior={t_prior:.4f}  "
          f"combined={best_t:.4f}  OOF acc(at t_acc)={best_oof_acc:.4f}")

    final_probe = HallucinationProbe()
    final_probe.fit(X[idx_non_test], y[idx_non_test])
    final_probe._threshold = best_t
    print(f"Final probe threshold: {final_probe._threshold:.4f}")

    save_predictions(final_probe, X_test, test_ids, PREDICTIONS_FILE)
