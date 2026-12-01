import gzip
import json
import os
import re
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

CANDIDATE_PATHS = [
    os.path.join(ROOT_DIR, "data_raw", "gencode.v50.annotation.gtf.gz"),
    os.path.join("data_raw", "gencode.v50.annotation.gtf.gz"),
]
GTF_PATH = next((p for p in CANDIDATE_PATHS if os.path.exists(p)), None)
if GTF_PATH is None:
    raise FileNotFoundError(
        "Could not find gencode.v50.annotation.gtf.gz in data_raw/."
    )

OUT_PATH = os.path.join(DATA_DIR, "01_genes_tss.csv")
COUNTS_PATH = os.path.join(DATA_DIR, "step1_counts.json")

# Paper excludes chrY and chrM; keep standard autosomes + chrX
VALID_CHROMS = {f"chr{i}" for i in range(1, 23)} | {"chrX"}

RE_GENE_ID = re.compile(r'gene_id "([^"]+)"')
RE_GENE_NAME = re.compile(r'gene_name "([^"]+)"')
RE_GENE_TYPE = re.compile(r'gene_type "([^"]+)"')


def main():
    """Stream GENCODE v50 GTF and extract strand-aware protein-coding TSS windows."""
    print(f"Streaming GTF from: {GTF_PATH} ...")
    all_gene_ids = set()
    records = []

    with gzip.open(GTF_PATH, "rt", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                continue

            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9 or parts[2] != "gene":
                continue

            chrom = parts[0]
            if chrom not in VALID_CHROMS:
                continue

            attrs = parts[8]
            m_id = RE_GENE_ID.search(attrs)
            if not m_id:
                continue

            raw_id = m_id.group(1)
            clean_id = raw_id.split(".")[0]
            all_gene_ids.add(clean_id)

            m_type = RE_GENE_TYPE.search(attrs)
            gene_type = m_type.group(1) if m_type else "unknown"
            if gene_type != "protein_coding":
                continue

            start = int(parts[3])
            end = int(parts[4])
            strand = parts[6]
            m_name = RE_GENE_NAME.search(attrs)
            gene_name = m_name.group(1) if m_name else clean_id

            # Strand-aware Transcription Start Site (1-based GTF coordinates)
            tss = start if strand == "+" else end

            if strand == "+":
                up1kb_start = max(1, tss - 1000)
                up1kb_end = max(1, tss - 1)
                dn1kb_start = tss
                dn1kb_end = tss + 1000
                tata_start = max(1, tss - 45)
                tata_end = max(1, tss - 15)
            else:
                up1kb_start = tss + 1
                up1kb_end = tss + 1000
                dn1kb_start = max(1, tss - 1000)
                dn1kb_end = tss
                tata_start = tss + 15
                tata_end = tss + 45

            records.append({
                "gene_id": clean_id,
                "gene_id_versioned": raw_id,
                "gene_name": gene_name,
                "gene_type": gene_type,
                "chrom": chrom,
                "strand": strand,
                "gene_start": start,
                "gene_end": end,
                "tss": tss,
                "win500_start": max(1, tss - 500),
                "win500_end": tss + 500,
                "win2kb_start": max(1, tss - 2000),
                "win2kb_end": tss + 2000,
                "up1kb_start": up1kb_start,
                "up1kb_end": up1kb_end,
                "dn1kb_start": dn1kb_start,
                "dn1kb_end": dn1kb_end,
                "tata_start": tata_start,
                "tata_end": tata_end,
            })

    df = pd.DataFrame(records).drop_duplicates(subset=["gene_id"]).reset_index(drop=True)
    df.to_csv(OUT_PATH, index=False)

    counts = {
        "n_all_valid_chrom": len(all_gene_ids),
        "n_protein_coding": len(df),
    }
    with open(COUNTS_PATH, "w", encoding="utf-8") as cf:
        json.dump(counts, cf, indent=2)

    print(f"All unique genes on chr1-22 + chrX: {len(all_gene_ids):,}")
    print(f"Saved {len(df):,} unique protein_coding genes to {OUT_PATH}")
    print("\nSample rows:")
    print(df[["gene_id", "gene_name", "chrom", "strand", "tss", "win500_start", "win500_end", "tata_start", "tata_end"]].head(5).to_string(index=False))


if __name__ == "__main__":
    main()
