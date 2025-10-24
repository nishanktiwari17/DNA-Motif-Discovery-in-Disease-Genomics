import argparse
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score

from keras.layers import Conv1D

from plotting_utils import (
    plot_variant_delta_manhattan,
    plot_filter_grid,
    plot_ref_alt_motif_hits,
)

from config import (
    USE_REAL, PROMOTERS_BED, CHR_FASTA_DIR, RNG_SEED,
    NEGATIVE_MODE, USE_VARIANTS, MOTIFS_FILE, SAVE_PATH,
)
from config import SEQ_LENGTH
from model import build_model, train_model
from data_utils import (
    generate_realistic_synthetic, one_hot_encode,
    load_promoters_from_bed_chr_folder, fetch_jaspar_motif,
    jaspar_pwm_ATCG, pwm_scan_has_hit,
    make_negatives_from_promoters, load_clinvar_tsv, apply_variant_to_seq,
)
from analysis import (
    visualize_filters, conv_filters_to_pwms, show_pwm_logo, show_all_pwm_logos,
    slide_and_score, compare_filters_to_motifs,
    plot_training_history, evaluate_variant_effects
)

def load_motif_ids(path):
    try:
        with open(path) as f:
            return [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    except Exception:
        return []

def build_dataset(args):
    rng = np.random.default_rng(RNG_SEED)
    if not args.real:
        sequences, y = generate_realistic_synthetic(
            num_samples=args.num_samples, motif_prevalence=args.motif_prevalence)
        return sequences, y, None, None

    seqs_pos, bed_used = load_promoters_from_bed_chr_folder(
        args.promoters_bed, args.chr_fasta_dir, SEQ_LENGTH)
    seqs_neg = make_negatives_from_promoters(seqs_pos, mode=args.neg_mode)
    sequences = seqs_pos + seqs_neg
    y = np.array([1]*len(seqs_pos) + [0]*len(seqs_neg), dtype=np.int32)
    return sequences, y, seqs_pos, bed_used

def run_training(args):
    sequences, y, promoters, bed_used = build_dataset(args)
    X = one_hot_encode(sequences, SEQ_LENGTH)

    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    model = build_model(SEQ_LENGTH)
    history = train_model(model, X_tr, y_tr, X_val, y_val)

    y_prob = model.predict(X_val, verbose=0).ravel()
    print(f"AUROC: {roc_auc_score(y_val, y_prob):.3f}")
    print(f"AP (PR-AUC): {average_precision_score(y_val, y_prob):.3f}")

    plot_training_history(history)
    visualize_filters(model)

    pwms = conv_filters_to_pwms(model)
    if pwms:
        show_all_pwm_logos(pwms, max_to_show=1)

        plot_filter_grid(
        pwms=list(pwms),
        outdir=args.plot_outdir,
        titles=[f"F{i}" for i in range(len(pwms))],
        top_n=args.top_n_filters
)

    jaspar_pwms_by_id = {}
    ids = load_motif_ids(args.motifs_file) or []
    if not ids:
        ids = [args.motif_id]
    for mid in ids:
        m = fetch_jaspar_motif(mid)
        jaspar_pwms_by_id[mid] = jaspar_pwm_ATCG(m)

    comp = compare_filters_to_motifs(pwms, jaspar_pwms_by_id)
    if not comp.empty:
        top = comp.iloc[0]
        print(f"Top match: filter {int(top.filter_id)} ↔ {top.motif_id} "
              f"score={top.score:.3f} offset={int(top.offset)} {top.orientation}")

    if args.real and args.use_variants:
        if bed_used is None or promoters is None:
            print("[warn] No promoter set available for variant scoring.")
        else:
            cv = load_clinvar_tsv(args.clinvar_tsv)
            ref_seqs, alt_seqs, meta = [], [], []
            for i, r in bed_used.reset_index().iterrows():
                seq = promoters[i]
                chrom, start, end = str(r["chrom"]), int(r["start"]), int(r["end"])
                hits = cv[cv['_chrom'] == chrom]
                if hits.empty: 
                    continue
                for _, v in hits.iterrows():
                    alt_seq = apply_variant_to_seq(
                        seq, r, v['_chrom'], int(v['_pos']), v['_ref'], v['_alt'])
                    if alt_seq is None: 
                        continue
                    ref_seqs.append(seq)
                    alt_seqs.append(alt_seq)
                    meta.append((chrom, int(v['_pos']), v['_ref'], v['_alt']))

            if ref_seqs:
                df = evaluate_variant_effects(model, ref_seqs, alt_seqs, one_hot_encode)
                meta_df = pd.DataFrame(meta, columns=["chrom","pos","ref","alt"])
                out = pd.concat([meta_df, df], axis=1)
                out.to_csv("variant_effects.csv", index=False)
                print(f"[variants] Scored {len(out)} promoter SNVs. "
                f"Mean Δ (alt-ref) = {out['delta'].mean():.4f}. "
                f"Saved -> variant_effects.csv")

                plot_variant_delta_manhattan(
    out.rename(columns={"pos": "pos"}),
    outdir=args.plot_outdir,
    title="Variant Δ (alt − ref) across genome"
)


                pwms = conv_filters_to_pwms(model)
                if pwms and not args.no_plots:
                    from analysis import (
                        compute_filter_deltas,
                        plot_filter_delta_heatmap,
                        plot_top_mutated_motif_logos,
                        plot_variant_delta_bar,
                    )
                #1) per-filter Δ PWM score heatmap
                deltas, mean_abs = compute_filter_deltas(ref_seqs, alt_seqs, pwms)
                plot_filter_delta_heatmap(deltas, top_k_filters=10, top_k_variants=50)

                #2) logos of the most-perturbed filters (mutated motif candidates)
                plot_top_mutated_motif_logos(pwms, mean_abs, max_to_show=6)
    
                #3) ranked bar of model Δprediction by variant (alt - ref)
                plot_variant_delta_bar(meta_df, out["delta"].values, top_n=25)
            else:
                print("[variants] No overlapping SNVs found in promoters (or all filtered).")

    model.save(args.save)
    print(f"Saved model -> {args.save}")

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--real", action="store_true", default=USE_REAL,
                   help="Use real promoters instead of synthetic.")
    p.add_argument("--use-variants", action="store_true", default=USE_VARIANTS,
                   help="Score ClinVar ref/alt effects on promoters.")
    p.add_argument("--promoters-bed", default=PROMOTERS_BED)
    p.add_argument("--chr-fasta-dir", default=CHR_FASTA_DIR)
    p.add_argument("--neg-mode", choices=["dinuc","random"], default=NEGATIVE_MODE)
    p.add_argument("--motifs-file", default=MOTIFS_FILE)
    p.add_argument("--motif-id", default="MA0139.1")
    p.add_argument("--clinvar-tsv", default="clinvar_variants.tsv")
    p.add_argument("--num-samples", type=int, default=5000)
    p.add_argument("--motif-prevalence", type=float, default=0.4)
    p.add_argument("--save", default=SAVE_PATH)
    p.add_argument("--plot-outdir", type=str, default="plots",
                    help="Where to save generated figures.")
    p.add_argument("--top-n-filters", type=int, default=16,
                    help="How many learned filters to show in the grid.")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    run_training(args)
