from pathlib import Path

SRC = Path("GCF_000001405.40_GRCh38.p14_genomic.fna")
OUT = Path("chr_fastas")
OUT.mkdir(exist_ok=True)

writer = None
name = None

with SRC.open() as f:
    for line in f:
        if line.startswith(">"):
            if writer: 
                writer.close()
            name = line[1:].strip().split()[0]
            writer = (OUT / f"{name}.fa").open("w")
            writer.write(line)
        else:
            writer.write(line)

if writer:
    writer.close()

print("Splitting FASTA into chr_fastas/*.fa completed" )
