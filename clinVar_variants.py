from cyvcf2 import VCF
from intervaltree import IntervalTree
import csv

PROMOTERS_BED = "promoters.bed"
CLINVAR_VCF   = "clinvar_grch38.vcf.gz" 
OUT_TSV       = "clinvar_variants.tsv"

trees = {}
with open(PROMOTERS_BED) as f:
    for line in f:
        if not line.strip() or line.startswith("#"): 
            continue
        chrom, start, end, name, score, strand = line.strip().split("\t")[:6]
        trees.setdefault(chrom, IntervalTree()).addi(int(start), int(end), (name, strand))

def in_promoter(chrom, pos):
    """Return (name, strand) list if variant position intersects a promoter, else []."""
    t = trees.get(chrom)
    if not t: return []
    hits = t.at(pos-1) 
    return [(iv.data[0], iv.data[1]) for iv in hits]

def parse_gene(info):
    gi = info.get("GENEINFO")
    if not gi: return "NA"
    first = gi.split("|")[0]
    return first.split(":")[0] if ":" in first else first

def parse_clnsig(info):
    x = info.get("CLNSIG")
    return x if x else "NA"

vcf = VCF(CLINVAR_VCF)
rows = []
for v in vcf:
    hits = in_promoter(v.CHROM, v.POS)
    if not hits:
        continue
    gene = parse_gene(v.INFO)
    clnsig = parse_clnsig(v.INFO)
    for (pname, pstrand) in hits:
        rows.append([v.CHROM, v.POS, v.REF, ",".join(v.ALT), clnsig, pstrand, gene])

with open(OUT_TSV, "w", newline="") as out:
    w = csv.writer(out, delimiter="\t")
    w.writerow(["chrom","pos","ref","alt","clnsig","strand","gene"])
    w.writerows(rows)

print(f"Wrote {OUT_TSV} with {len(rows)} rows")
