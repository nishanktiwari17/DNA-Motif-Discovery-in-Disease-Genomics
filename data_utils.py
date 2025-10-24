import os, glob, re
import numpy as np
import pandas as pd
import requests
from Bio import motifs
from Bio.Seq import Seq
from pyfaidx import Fasta
import numpy as np
from config import RNG_SEED

from config import JASPAR_MOTIF_ID, SEQ_LENGTH, RNG_SEED

# JASPAR utilities
def fetch_jaspar_motif(motif_id=JASPAR_MOTIF_ID):
    """Fetch a JASPAR motif; if offline, return a small synthetic motif."""
    try:
        url = f"http://jaspar.genereg.net/api/v1/matrix/{motif_id}.jaspar"
        r = requests.get(url, timeout=5)
        r.raise_for_status()
        tmp = f"temp_{motif_id}.jaspar"
        with open(tmp, "w") as f: f.write(r.text)
        with open(tmp) as handle: m = motifs.read(handle, "jaspar")
        os.remove(tmp)
        return m
    except Exception as e:
        print(f"[warn] JASPAR fetch failed: {e}. Using synthetic fallback.")
        return create_synthetic_motif()

def create_synthetic_motif():
    instances = [Seq("CCGCGTGG"), Seq("CCGCGCGG"), Seq("CCACGTGG"), Seq("CCGTGTGG")]
    return motifs.create(instances)

def jaspar_pwm_ATCG(m):
    """Return PWM as (k,4) in the order A,T,C, G (to match the rest of the code)."""
    L = len(m.consensus)
    A = np.array([m.pwm["A"][i] for i in range(L)])
    C = np.array([m.pwm["C"][i] for i in range(L)])
    G = np.array([m.pwm["G"][i] for i in range(L)])
    T = np.array([m.pwm["T"][i] for i in range(L)])
    return np.stack([A, T, C, G], axis=1)

def pwm_scan_has_hit(seq, pwm, threshold=0.8):
    """Very simple PWM scan: cosine-like score against one-hot windows."""
    k = pwm.shape[0]
    idx = {"A":0,"T":1,"C":2,"G":3}
    p_norm = np.linalg.norm(pwm.flatten()) + 1e-12
    best = 0.0
    for i in range(len(seq)-k+1):
        window = seq[i:i+k]
        onehot = np.zeros((k,4), dtype=np.float32)
        ok = True
        for j,ch in enumerate(window):
            if ch not in idx: ok=False; break
            onehot[j, idx[ch]] = 1.0
        if not ok: continue
        score = float(np.dot(pwm.flatten(), onehot.flatten())/p_norm)
        if score > best: best = score
        if best >= threshold: return True
    return False


# Synthetic data
def pwm_sample_instance(jaspar_motif, rng):
    pwm = jaspar_motif.pwm
    L = len(jaspar_motif.consensus)
    alphabet = ['A','C','G','T']
    out = []
    for i in range(L):
        probs = np.array([pwm[a][i] for a in alphabet], dtype=np.float32)
        probs = probs / probs.sum() if probs.sum() > 0 else np.array([0.25]*4)
        out.append(rng.choice(alphabet, p=probs))
    return ''.join(out)

def reverse_complement(s):
    comp = str.maketrans('ACGTN', 'TGCAN')
    return s.translate(comp)[::-1]

def insert_motif(background, motif_seq, rng):
    L = len(motif_seq)
    if rng.random() < 0.5:
        motif_seq = reverse_complement(motif_seq)
    start = int(rng.integers(0, max(1, len(background) - L)))
    return background[:start] + motif_seq + background[start+L:]

def generate_realistic_synthetic(num_samples=2000, seq_length=SEQ_LENGTH,
                                 motif_prevalence=0.3, rng_seed=RNG_SEED):
    rng = np.random.default_rng(rng_seed)
    motif = fetch_jaspar_motif()
    n_pos = int(num_samples * motif_prevalence)
    n_neg = num_samples - n_pos

    def rand_bg(L): return ''.join(rng.choice(list('ATCG'), size=L))
    positives, negatives = [], []

    for _ in range(n_pos):
        inst = pwm_sample_instance(motif, rng)
        positives.append(insert_motif(rand_bg(seq_length), inst, rng))
    for _ in range(n_neg):
        negatives.append(rand_bg(seq_length))

    X = positives + negatives
    y = np.array([1]*len(positives) + [0]*len(negatives), dtype=np.int32)
    return X, y


# FASTA / promoters (supports NC_, NT_, NW_)
def _norm_chrom(s: str) -> str:
    """
    Normalize chromosome label to one of: 1..22, X, Y, MT.
    Handles UCSC/Ensembl (chr1/1) and NCBI accessions: NC_, NT_, NW_.
    """
    s = str(s).strip()
    s = s.replace("chr", "").replace("Chr", "").replace("CHR", "")
    m_nc = re.match(r"^NC_0*0*(\d+)", s)
    if m_nc:
        n = int(m_nc.group(1))
        if 1 <= n <= 22: return str(n)
        if n == 23: return "X"
        if n == 24: return "Y"
    if s.startswith("NC_012920"):
        return "MT"
    if s.startswith(("NT_", "NW_")):
        return s.upper()
    if s in {"M", "m", "Mt", "MT"}:
        return "MT"
    return s.upper()

def _open_chr_fastas(folder):
    """
    Map normalized chrom -> (Fasta handle, record_name).
    Each .fa file should contain exactly one record (one chrom/scaffold).
    """
    mapping = {}
    for path in glob.glob(os.path.join(folder, "*.fa")):
        fa = Fasta(path)  # requires .fai beside it
        rec_names = list(fa.keys())
        if not rec_names:
            continue
        rec = rec_names[0]
        candidates = {
            _norm_chrom(os.path.basename(path).replace(".fa", "")),
            _norm_chrom(rec),
            _norm_chrom("chr" + rec),
        }
        for k in candidates:
            mapping[k] = (fa, rec)
    return mapping

def load_promoters_from_bed_chr_folder(bed_path, chr_fasta_folder,
                                       seq_length=SEQ_LENGTH, max_N_frac=0.3):
    """
    Load promoter sequences given a BED and a folder of per-chrom FASTAs (.fa + .fai).
    Robust to chromosome naming differences (chr1/1/NC_000001.xx; handles NT_/NW_ too).
    Returns (seqs, bed_subset)
    """
    fa_map = _open_chr_fastas(chr_fasta_folder)

    bed = pd.read_csv(
        bed_path, sep="\t", header=None,
        names=["chrom","start","end","name","score","strand"],
        dtype={0:str,1:int,2:int,5:str}, engine="python"
    )

    rc_tbl = str.maketrans("ACGTN", "TGCAN")
    seqs, keep_idx = [], []
    dropped_nochrom = dropped_N = clipped = 0

    for idx, r in bed.iterrows():
        chrom_key = _norm_chrom(r["chrom"])
        if chrom_key not in fa_map:
            dropped_nochrom += 1
            continue

        (fa, rec) = fa_map[chrom_key]
        start = max(0, int(r["start"]))
        end = max(start, int(r["end"]))

        try:
            s = fa[rec][start:end].seq.upper()
        except Exception:
            try:
                clen = len(fa[rec])
                if start >= clen:
                    dropped_nochrom += 1
                    continue
                end = min(end, clen)
                s = fa[rec][start:end].seq.upper()
                clipped += 1
            except Exception:
                dropped_nochrom += 1
                continue

        if (r["strand"] or "+") == "-":
            s = s.translate(rc_tbl)[::-1]

        if len(s) >= seq_length:
            s = s[:seq_length]
        else:
            s = s + "N" * (seq_length - len(s))

        if (s.count("N") / seq_length) > max_N_frac:
            dropped_N += 1
            continue

        seqs.append(s)
        keep_idx.append(idx)

    print(f"[real-data] kept={len(seqs)} dropped_nochrom={dropped_nochrom} "
          f"dropped_N={dropped_N} clipped={clipped}")

    bed_subset = bed.iloc[keep_idx].reset_index(drop=True)
    return seqs, bed_subset


# ClinVar helpers
def load_clinvar_tsv(path):
    df = pd.read_csv(path, sep="\t")
    cols = {c.lower(): c for c in df.columns}
    for n in ['chrom','pos','ref','alt']:
        if n not in cols:
            raise ValueError(f"ClinVar TSV missing column: {n}")
    df['_chrom'] = df[cols['chrom']]
    df['_pos']   = df[cols['pos']].astype(int)
    df['_ref']   = df[cols['ref']].astype(str)
    df['_alt']   = df[cols['alt']].astype(str)
    return df

def apply_variant_to_seq(seq, bed_row, var_chrom, var_pos_1based, ref, alt):
    start = int(bed_row["start"]); end = int(bed_row["end"])
    pos0  = var_pos_1based - 1
    if not (start <= pos0 < end):
        return None
    offset = pos0 - start
    if offset < 0 or offset >= len(seq): return None
    if seq[offset] != ref.upper() and seq[offset] != "N": return None
    alt_seq = seq[:offset] + alt.upper() + seq[offset+1:]
    return alt_seq


# One-hot encoding
def one_hot_encode(sequences, seq_length=SEQ_LENGTH):
    if isinstance(sequences, str):
        sequences = [sequences]
    mapping = {"A":[1,0,0,0], "T":[0,1,0,0], "C":[0,0,1,0], "G":[0,0,0,1]}
    enc = np.zeros((len(sequences), seq_length, 4), dtype=np.float32)
    for i, seq in enumerate(sequences):
        seq = str(seq).upper()
        lim = min(len(seq), seq_length)
        for j in range(lim):
            enc[i, j] = mapping.get(seq[j], [0,0,0,0])
    return enc

def dinuc_shuffle(seq, rng=None):
    if rng is None:
        rng = np.random.default_rng(RNG_SEED)
    if len(seq) < 2: 
        return seq
    from collections import defaultdict
    adj = defaultdict(list)
    for a, b in zip(seq[:-1], seq[1:]):
        adj[a].append(b)
    for k in adj:
        rng.shuffle(adj[k])
    s0 = seq[0]
    out = [s0]
    counts = {k: len(v) for k, v in adj.items()}
    for _ in range(len(seq)-1):
        a = out[-1]
        if counts.get(a, 0) == 0:
            candidates = [k for k,c in counts.items() if c>0]
            if not candidates: break
            a = rng.choice(candidates)
            out.append(a)
            continue
        b = adj[a][counts[a]-1]
        counts[a] -= 1
        out.append(b)
    return ''.join(out)[:len(seq)]

def make_negatives_from_promoters(promoter_seqs, mode="dinuc", rng_seed=RNG_SEED):
    rng = np.random.default_rng(rng_seed)
    negs = []
    for s in promoter_seqs:
        if mode == "dinuc":
            negs.append(dinuc_shuffle(s, rng))
        else:
            negs.append(''.join(rng.choice(list('ATCG'), size=len(s))))
    return negs


__all__ = [
    'fetch_jaspar_motif', 'create_synthetic_motif',
    'generate_realistic_synthetic',
    'load_promoters_from_bed_chr_folder',
    'jaspar_pwm_ATCG', 'pwm_scan_has_hit',
    'one_hot_encode', 'dinuc_shuffle', 'make_negatives_from_promoters',
    'load_clinvar_tsv', 'apply_variant_to_seq','dinuc_shuffle', 'make_negatives_from_promoters'
]
