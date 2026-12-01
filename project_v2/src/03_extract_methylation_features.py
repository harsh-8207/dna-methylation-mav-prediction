import json
import os
import time
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

TSS_PATH = os.path.join(DATA_DIR, "01_genes_tss.csv")
MAV_PATH = os.path.join(DATA_DIR, "02_target_mav.csv")
OUT_PATH = os.path.join(DATA_DIR, "03_methylation_features.csv")
COUNTS_PATH = os.path.join(DATA_DIR, "step3_counts.json")

CANDIDATE_WGBS = [
    os.path.join(ROOT_DIR, "data_raw", "ENCFF867JRG.bed.gz"),
    os.path.join("data_raw", "ENCFF867JRG.bed.gz"),
]
WGBS_PATH = next((p for p in CANDIDATE_WGBS if os.path.exists(p)), None)
if WGBS_PATH is None:
    raise FileNotFoundError("Could not find ENCFF867JRG.bed.gz in data_raw/.")

MIN_COVERAGE = 10
MIN_CPG_IN_500 = 3
CHUNK_SIZE = 1_000_000


def merge_intervals(starts, ends):
    """Merge sorted/unsorted inclusive intervals into sorted disjoint numpy arrays."""
    if len(starts) == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    order = np.argsort(starts)
    s_sorted = starts[order]
    e_sorted = ends[order]
    merged_s = [int(s_sorted[0])]
    merged_e = [int(e_sorted[0])]
    for s, e in zip(s_sorted[1:], e_sorted[1:]):
        s_i, e_i = int(s), int(e)
        if s_i <= merged_e[-1] + 1:
            if e_i > merged_e[-1]:
                merged_e[-1] = e_i
        else:
            merged_s.append(s_i)
            merged_e.append(e_i)
    return np.array(merged_s, dtype=np.int64), np.array(merged_e, dtype=np.int64)


def window_stats(pos, p, ent, intermed, w_start, w_end):
    """Compute exact N, MML, MML_std, NME, and intermed_frac inside [w_start, w_end]."""
    lo = int(np.searchsorted(pos, w_start, side="left"))
    hi = int(np.searchsorted(pos, w_end, side="right"))
    n = hi - lo
    if n == 0:
        return 0, np.nan, np.nan, np.nan, np.nan
    p_slice = p[lo:hi]
    mml = float(np.mean(p_slice))
    mml_std = float(np.std(p_slice, ddof=1)) if n >= 2 else 0.0
    nme = float(np.mean(ent[lo:hi]))
    inter = float(np.mean(intermed[lo:hi]))
    return n, mml, mml_std, nme, inter


def main():
    t0 = time.time()

    mav_df = pd.read_csv(MAV_PATH, usecols=["gene_id", "mav"])
    tss_df = pd.read_csv(
        TSS_PATH,
        usecols=[
            "gene_id", "chrom", "strand",
            "win500_start", "win500_end",
            "win2kb_start", "win2kb_end",
            "up1kb_start", "up1kb_end",
            "dn1kb_start", "dn1kb_end",
        ],
    )
    genes = tss_df.merge(mav_df, on="gene_id", how="inner").reset_index(drop=True)
    n_genes = len(genes)
    print(f"Loaded {n_genes:,} target protein_coding genes with TSS windows.")

    # Build disjoint +-2kb promoter intervals per chromosome so streaming uses minimal RAM
    chrom_intervals = {}
    for chrom, grp in genes.groupby("chrom"):
        ms, me = merge_intervals(
            grp["win2kb_start"].to_numpy(dtype=np.int64) - 2,
            grp["win2kb_end"].to_numpy(dtype=np.int64) + 2,
        )
        chrom_intervals[chrom] = (ms, me)

    print(f"Streaming WGBS from: {WGBS_PATH} (symmetric CpG merge, combined cov >= {MIN_COVERAGE}x)...")
    collected_chunks = []
    total_rows = 0
    promoter_raw_rows = 0

    reader = pd.read_csv(
        WGBS_PATH,
        sep="\t",
        header=None,
        usecols=[0, 1, 5, 9, 10],
        names=["chrom", "start", "strand", "cov", "pct"],
        dtype={"chrom": "string", "start": np.int64, "strand": "string", "cov": np.int32, "pct": np.float32},
        chunksize=CHUNK_SIZE,
    )

    for chunk_idx, chunk in enumerate(reader, start=1):
        total_rows += len(chunk)
        mask = (chunk["cov"] > 0) & (chunk["chrom"].isin(chrom_intervals))
        sub = chunk.loc[mask]
        if sub.empty:
            continue

        for chrom, csub in sub.groupby("chrom", sort=False):
            starts = csub["start"].to_numpy(dtype=np.int64)
            strands = csub["strand"].to_numpy()
            # Symmetric 1-based CpG dinucleotide anchor: '+' at start+1, '-' at start
            cpg_pos = np.where(strands == "+", starts + 1, starts)

            ms, me = chrom_intervals[chrom]
            idx = np.searchsorted(ms, cpg_pos, side="right") - 1
            in_prom = (idx >= 0) & (cpg_pos <= me[np.maximum(idx, 0)])
            if not np.any(in_prom):
                continue

            cov_arr = csub["cov"].to_numpy(dtype=np.int64)[in_prom]
            pct_arr = csub["pct"].to_numpy(dtype=np.float64)[in_prom]
            meth_reads = cov_arr * (pct_arr / 100.0)
            pos_keep = cpg_pos[in_prom]
            promoter_raw_rows += len(pos_keep)

            collected_chunks.append(
                pd.DataFrame({
                    "chrom": chrom,
                    "cpg_pos": pos_keep,
                    "cov": cov_arr,
                    "meth_reads": meth_reads,
                })
            )

        if chunk_idx % 15 == 0:
            print(f"  Streamed {total_rows:,} rows ({promoter_raw_rows:,} promoter strand rows kept) in {time.time() - t0:.1f}s...")

    raw_prom_df = pd.concat(collected_chunks, ignore_index=True)
    # Exact symmetric '+'/'-' strand merge per CpG dinucleotide
    merged_cpg = (
        raw_prom_df.groupby(["chrom", "cpg_pos"], as_index=False, sort=True)
        .agg(cov=("cov", "sum"), meth_reads=("meth_reads", "sum"))
    )
    n_merged_before_cov = len(merged_cpg)
    merged_cpg = merged_cpg[merged_cpg["cov"] >= MIN_COVERAGE].reset_index(drop=True)
    n_merged_after_cov = len(merged_cpg)

    p_all = np.clip(merged_cpg["meth_reads"].to_numpy() / merged_cpg["cov"].to_numpy(), 0.0, 1.0)
    ent_all = np.zeros_like(p_all, dtype=np.float64)
    nz = (p_all > 0.0) & (p_all < 1.0)
    pm = p_all[nz]
    ent_all[nz] = -(pm * np.log2(pm) + (1.0 - pm) * np.log2(1.0 - pm))
    inter_all = ((p_all > 0.2) & (p_all < 0.8)).astype(np.float64)

    merged_cpg["p"] = p_all
    merged_cpg["ent"] = ent_all
    merged_cpg["inter"] = inter_all

    # Build per-chromosome numpy arrays for fast exact slicing
    chrom_arrays = {}
    for chrom, grp in merged_cpg.groupby("chrom", sort=False):
        chrom_arrays[chrom] = (
            grp["cpg_pos"].to_numpy(dtype=np.int64),
            grp["p"].to_numpy(dtype=np.float64),
            grp["ent"].to_numpy(dtype=np.float64),
            grp["inter"].to_numpy(dtype=np.float64),
        )

    rows = []
    for row in genes.itertuples(index=False):
        if row.chrom not in chrom_arrays:
            continue
        pos, p, ent, inter = chrom_arrays[row.chrom]

        n500, mml500, mml_std500, nme500, inter500 = window_stats(pos, p, ent, inter, row.win500_start, row.win500_end)
        n2kb, mml2kb, mml_std2kb, nme2kb, _ = window_stats(pos, p, ent, inter, row.win2kb_start, row.win2kb_end)
        _, mml_up, _, nme_up, _ = window_stats(pos, p, ent, inter, row.up1kb_start, row.up1kb_end)
        _, mml_dn, _, nme_dn, _ = window_stats(pos, p, ent, inter, row.dn1kb_start, row.dn1kb_end)

        rows.append({
            "gene_id": row.gene_id,
            "cpg_n_500": n500,
            "cpg_n_2kb": n2kb,
            "nme_500": nme500,
            "nme_2kb": nme2kb,
            "nme_up1kb": nme_up,
            "nme_dn1kb": nme_dn,
            "nme_tss_dip": (nme500 - nme2kb) if (np.isfinite(nme500) and np.isfinite(nme2kb)) else np.nan,
            "intermed_cpg_frac_500": inter500,
            "mml_500": mml500,
            "mml_2kb": mml2kb,
            "mml_up1kb": mml_up,
            "mml_dn1kb": mml_dn,
            "mml_std_500": mml_std500,
            "mml_std_2kb": mml_std2kb,
        })

    res = pd.DataFrame(rows)
    n_pass_3cpg = int((res["cpg_n_500"] >= MIN_CPG_IN_500).sum())
    res.to_csv(OUT_PATH, index=False)

    with open(COUNTS_PATH, "w", encoding="utf-8") as cf:
        json.dump(
            {
                "total_wgbs_rows": total_rows,
                "promoter_raw_rows": promoter_raw_rows,
                "merged_cpg_sites_before_cov": n_merged_before_cov,
                "merged_cpg_sites_ge10x": n_merged_after_cov,
                "genes_ge3_cpgs_500bp": n_pass_3cpg,
            },
            cf,
            indent=2,
        )

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.1f}s! Streamed {total_rows:,} WGBS rows.")
    print(f"Merged promoter CpGs: {n_merged_before_cov:,} -> {n_merged_after_cov:,} with >= {MIN_COVERAGE}x coverage.")
    print(f"Genes with >= {MIN_CPG_IN_500} merged CpGs in +-500bp: {n_pass_3cpg:,} / {len(res):,}")

    check = res[res["cpg_n_500"] >= MIN_CPG_IN_500].merge(mav_df, on="gene_id")
    for col in ["nme_500", "mml_500", "intermed_cpg_frac_500", "mml_std_500", "nme_2kb", "mml_2kb"]:
        sub = check[[col, "mav"]].dropna()
        print(f"  Pearson r({col:22s}, MAV) = {sub[col].corr(sub['mav']):+.4f} (n={len(sub):,})")


if __name__ == "__main__":
    main()
