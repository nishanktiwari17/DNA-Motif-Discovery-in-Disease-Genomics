import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import logomaker
from keras.layers import Conv1D
from time import sleep

def _onehot_ATCG(seq: str):
    idx = {"A":0,"T":1,"C":2,"G":3}
    k = len(seq)
    M = np.zeros((k,4), dtype=np.float32)
    for i,ch in enumerate(seq):
        j = idx.get(ch, None)
        if j is not None:
            M[i,j] = 1.0
    return M

def _pwm_max_score(seq: str, pwm: np.ndarray) -> float:
    """
    Slide PWM (k,4) across seq; return max dot(onehot_window, pwm).
    Higher means stronger motif hit. Seq must be ATCGN only; Ns are ignored by one-hot.
    """
    k = pwm.shape[0]
    if len(seq) < k:
        return 0.0
    best = -1e9
    for i in range(len(seq) - k + 1):
        win = seq[i:i+k]
        X = _onehot_ATCG(win)      # (k,4)
        score = float((X * pwm).sum())
        if score > best:
            best = score
    return best if best > -1e9 else 0.0

def compute_filter_deltas(ref_seqs, alt_seqs, pwms):
    """
    For each variant (row) and filter (col), compute Δscore = max(PWM•alt) - max(PWM•ref).
    Returns: deltas (n_vars x n_filters) np.ndarray, and per-filter mean|Δ| for ranking.
    """
    n = len(ref_seqs)
    m = len(pwms)
    deltas = np.zeros((n, m), dtype=np.float32)
    for i in range(n):
        ref = ref_seqs[i]
        alt = alt_seqs[i]
        for j in range(m):
            s_ref = _pwm_max_score(ref, pwms[j])
            s_alt = _pwm_max_score(alt, pwms[j])
            deltas[i, j] = s_alt - s_ref
    mean_abs = np.mean(np.abs(deltas), axis=0) if n > 0 else np.zeros(m, dtype=np.float32)
    return deltas, mean_abs

def plot_filter_delta_heatmap(deltas, top_k_filters=10, top_k_variants=50, title="Filter Δscore heatmap (alt - ref)"):
    """
    Heatmap of per-variant Δscores for the most affected filters.
    Selects filters with highest mean|Δ| and top variants by max|Δ|.
    """
    if deltas.size == 0:
        print("[mut-motif] No deltas to plot."); return
    n, m = deltas.shape
    mean_abs = np.mean(np.abs(deltas), axis=0)
    top_f_idx = np.argsort(-mean_abs)[:min(top_k_filters, m)]

    per_var_max = np.max(np.abs(deltas[:, top_f_idx]), axis=1)
    top_v_idx = np.argsort(-per_var_max)[:min(top_k_variants, n)]

    Z = deltas[top_v_idx][:, top_f_idx]
    plt.figure(figsize=(min(12, 1.0 + Z.shape[1]*0.6), min(10, 1.0 + Z.shape[0]*0.25)))
    im = plt.imshow(Z, aspect='auto', cmap='coolwarm', vmin=-np.max(np.abs(Z)), vmax=np.max(np.abs(Z)))
    plt.colorbar(im, fraction=0.02, pad=0.04, label="Δ PWM score (alt-ref)")
    plt.title(title)
    plt.xlabel("Top filters (by mean |Δ|)")
    plt.ylabel("Top variants (by max |Δ|)")
    plt.tight_layout()
    plt.show()

def plot_top_mutated_motif_logos(pwms, mean_abs_delta, max_to_show=6):
    """
    Show logos for the filters most perturbed by variants (highest mean|Δscore|).
    """
    if len(pwms) == 0:
        print("[mut-motif] No PWMs to plot."); return
    order = np.argsort(-mean_abs_delta)[:min(max_to_show, len(pwms))]
    for rank, j in enumerate(order, start=1):
        show_pwm_logo(pwms[j], f"Mutated motif candidate #{rank} (Filter {j+1})")

def plot_variant_delta_bar(meta_df, delta_series, top_n=25, title="Top variant prediction deltas (alt-ref)"):
    """
    Bar chart of largest |Δ prediction| variants using model outputs (not PWM scores).
    Expects meta_df columns ['chrom','pos','ref','alt'] and delta_series aligned to rows.
    """
    if len(delta_series) == 0:
        print("[mut-motif] No prediction deltas to plot."); return
    s = pd.Series(delta_series).copy()
    idx = np.argsort(-np.abs(s.values))[:min(top_n, len(s))]
    s_top = s.iloc[idx]
    labels = meta_df.iloc[idx][["chrom","pos","ref","alt"]].astype(str).agg(":".join, axis=1)
    plt.figure(figsize=(12, 4))
    colors = np.where(s_top.values>=0, "#2ca02c", "#d62728")  # green up, red down
    plt.bar(range(len(s_top)), s_top.values, tick_label=labels, color=colors)
    plt.xticks(rotation=75, ha='right', fontsize=8)
    plt.ylabel("Δ prediction (alt - ref)")
    plt.title(title)
    plt.tight_layout()
    plt.show()
    
def visualize_filters(model, max_filters=32):
    conv_layer = next((l for l in model.layers if isinstance(l, Conv1D)), None)
    if conv_layer is None:
        print("No Conv1D layer found."); return
    weights = conv_layer.get_weights()
    if not weights:
        print("Conv layer has no weights (train first)."); return
    W = weights[0]  # (k, 4, n_filters)
    n = min(max_filters, W.shape[2])

    cols = 4
    rows = int(np.ceil(n/cols))
    plt.figure(figsize=(cols*4, rows*2.5))
    for i in range(n):
        plt.subplot(rows, cols, i+1)
        plt.imshow(W[:, :, i], cmap='coolwarm', aspect='auto')
        plt.title(f'Filter {i+1}', fontsize=8)
        plt.xticks(range(4), ['A','T','C','G']); plt.yticks([])
    plt.tight_layout(); plt.show()


def conv_filters_to_pwms(model):
    """Convert first Conv1D layer kernels -> list of PWMs (A,T,C,G columns)."""
    conv = next((l for l in model.layers if isinstance(l, Conv1D)), None)
    W, _ = conv.get_weights()  # (k,4,nf)
    pwms = []
    for i in range(W.shape[2]):
        logits = W[:, :, i]
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits); P = P / P.sum(axis=1, keepdims=True)
        pwms.append(P)  # (k,4) in A,T,C,G order
    return pwms


def show_pwm_logo(pwm, title="Learned motif"):
    df = pd.DataFrame(pwm, columns=["A","T","C","G"])
    plt.figure(figsize=(8,2.2))
    logomaker.Logo(df, color_scheme="classic")
    plt.title(title); plt.tight_layout(); plt.show()


def show_all_pwm_logos(pwms, max_to_show=12):
    """Show logos for multiple learned filters (first N)."""
    n = min(max_to_show, len(pwms))
    for i in range(n):
        show_pwm_logo(pwms[i], f"Filter {i+1} (logo)")

def _revcomp_pwm_ATCG(pwm):
    """Reverse-complement a PWM with ATCG columns -> ATCG columns."""
    # A<->T, C<->G then reverse rows
    return pwm[::-1][:, [1,0,3,2]]

def _mean_column_pearson(a, b):
    """Mean Pearson correlation across the 4 columns (robust to flat columns)."""
    a = np.asarray(a, dtype=np.float32); b = np.asarray(b, dtype=np.float32)
    scores = []
    for c in range(4):
        x = a[:, c]; y = b[:, c]
        sx = x.std(); sy = y.std()
        if sx < 1e-8 or sy < 1e-8:
            scores.append(0.0)
        else:
            r = float(np.corrcoef(x, y)[0, 1])
            if np.isnan(r): r = 0.0
            scores.append(r)
    return float(np.mean(scores))

def slide_and_score(pwm_learned, pwm_ref):
    """
    Pearson-based match score between a learned PWM and a reference JASPAR PWM.
    Slides the shorter across the longer; evaluates forward and reverse-complement.
    Returns: (best_score, best_offset, orientation='fwd'|'rev')
    """
    rc = _revcomp_pwm_ATCG(pwm_ref)
    best = (-1.0, 0, "fwd")
    Ls, Lr = pwm_learned.shape[0], pwm_ref.shape[0]

    def scan(P, Q, ori):
        nonlocal best
        if Ls <= Lr:
            for s in range(Lr - Ls + 1):
                sc = _mean_column_pearson(P, Q[s:s+Ls, :])
                if sc > best[0]: best = (sc, s, ori)
        else:
            for s in range(Ls - Lr + 1):
                sc = _mean_column_pearson(P[s:s+Lr, :], Q)
                if sc > best[0]: best = (sc, s, ori)

    scan(pwm_learned, pwm_ref, "fwd")
    scan(pwm_learned, rc, "rev")
    return best

def compare_filters_to_motifs(pwms, jaspar_pwms_by_id):
    """Return DataFrame: filter_id, motif_id, score, offset, orientation."""
    rows = []
    for i, p in enumerate(pwms):
        for motif_id, ref_pwm in jaspar_pwms_by_id.items():
            sc, off, ori = slide_and_score(p, ref_pwm)
            rows.append((i, motif_id, sc, off, ori))
    df = pd.DataFrame(rows, columns=["filter_id","motif_id","score","offset","orientation"])
    return df.sort_values(["score"], ascending=False).reset_index(drop=True)


def plot_training_history(history):
    plt.figure(figsize=(12,4))
    plt.subplot(1,2,1)
    plt.plot(history.history.get('accuracy', []), label='Train Acc')
    if 'val_accuracy' in history.history:
        plt.plot(history.history['val_accuracy'], label='Val Acc')
    plt.legend(); plt.xlabel('Epoch'); plt.ylabel('Accuracy')

    plt.subplot(1,2,2)
    plt.plot(history.history.get('loss', []), label='Train Loss')
    if 'val_loss' in history.history:
        plt.plot(history.history['val_loss'], label='Val Loss')
    plt.legend(); plt.xlabel('Epoch'); plt.ylabel('Loss')
    plt.tight_layout(); plt.show()


def model_predict_proba(model, X):
    """Return probabilities (numpy 1D)."""
    return model.predict(X, verbose=0).ravel()

def evaluate_variant_effects(model, ref_seqs, alt_seqs, one_hot_fn):
    """Return DataFrame with p_ref, p_alt, delta."""
    Xr = one_hot_fn(ref_seqs)
    Xa = one_hot_fn(alt_seqs)
    pr = model_predict_proba(model, Xr)
    pa = model_predict_proba(model, Xa)
    df = pd.DataFrame({"p_ref": pr, "p_alt": pa, "delta": pa - pr})
    return df


__all__ = [
    'visualize_filters',
    'conv_filters_to_pwms', 'show_pwm_logo', 'show_all_pwm_logos',
    'slide_and_score', 'compare_filters_to_motifs',
    'plot_training_history', 'evaluate_variant_effects',
    'compute_filter_deltas',
    'plot_filter_delta_heatmap',
    'plot_top_mutated_motif_logos',
    'plot_variant_delta_bar',
]
