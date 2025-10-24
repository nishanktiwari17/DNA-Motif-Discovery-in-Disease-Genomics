from dataclasses import dataclass
from typing import List, Optional
import numpy as np

@dataclass
class Variant:
    seq_idx: Optional[int] = None
    pos: Optional[int] = None
    ref: str = ""
    alt: str = ""
    var_id: str = ""
    chrom: Optional[str] = None
    pos_1based: Optional[int] = None
    strand: str = "+"
    gene: str = ""
    clnsig: Optional[str] = None

def _norm_chr(x: str) -> str:
    x = str(x).strip()
    return x if x.startswith("chr") else f"chr{x}"

def _ci_get(row, *names, default=None):
    for n in names:
        for k in row.keys():
            if k.lower() == n.lower():
                return row[k]
    return default

def load_variants_tsv(path: str) -> List[Variant]:
    import csv
    out: List[Variant] = []
    with open(path, newline="") as f:
        rdr = csv.DictReader(f, delimiter="\t")
        if rdr.fieldnames is None:
            raise ValueError("Header row required in variants TSV")
        headers = {h.lower() for h in rdr.fieldnames}
        uses_index_mode = {"var_id", "seq_idx", "pos", "ref", "alt"}.issubset(headers)
        uses_genomic_mode = {"chrom", "pos", "ref", "alt"}.issubset(headers)
        if not (uses_index_mode or uses_genomic_mode):
            raise ValueError("Unrecognized TSV headers")
        for row in rdr:
            if uses_index_mode:
                var_id = _ci_get(row, "var_id") or ""
                seq_idx = int(_ci_get(row, "seq_idx"))
                pos = int(_ci_get(row, "pos"))
                ref = (_ci_get(row, "ref") or "").upper().strip()
                alt = (_ci_get(row, "alt") or "").upper().strip()
                out.append(Variant(seq_idx=seq_idx, pos=pos, ref=ref, alt=alt, var_id=var_id))
            else:
                chrom = _norm_chr(_ci_get(row, "chrom"))
                pos_1b = int(_ci_get(row, "pos"))
                ref = (_ci_get(row, "ref") or "").upper().strip()
                alt = (_ci_get(row, "alt") or "").upper().strip()
                strand = (_ci_get(row, "strand") or "+").strip()
                strand = strand if strand in ("+", "-") else "+"
                gene = (_ci_get(row, "gene") or "").strip()
                clnsig = _ci_get(row, "clnsig")
                var_id = f"{chrom}:{pos_1b}_{ref}>{alt}"
                out.append(Variant(
                    seq_idx=None, pos=None, ref=ref, alt=alt, var_id=var_id,
                    chrom=chrom, pos_1based=pos_1b, strand=strand, gene=gene, clnsig=clnsig
                ))
    return out
