import io
import os
import time
import numpy as np
import pandas as pd
import requests
from Bio import motifs
from pyfaidx import Fasta

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

TSS_PATH = os.path.join(DATA_DIR, "01_genes_tss.csv")
MAV_PATH = os.path.join(DATA_DIR, "02_target_mav.csv")
METH_PATH = os.path.join(DATA_DIR, "03_methylation_features.csv")
OUT_PATH = os.path.join(DATA_DIR, "04_sequence_features.csv")
MOTIF_CACHE_PATH = os.path.join(DATA_DIR, "jaspar_v2_motifs.jaspar")

# Corrected Fang et al. (2023) Table 1 & Results TF panels:
# SOX8 replaces SOX5 (#2 High-NME in Table 1); TCF7L2 moved to Low-MML (Table 1 p. 2054)
HIGH_NME_TFS = [
    "MYOG", "SOX8", "ZNF148", "ASCL1", "SOX10", "FOXG1",
    "CEBPA", "MITF", "KLF4", "KLF5", "PBX1", "ATF4",
    "ESRRB", "MEIS1", "TEAD4", "JUN", "ETV4",
]
LOW_MML_TFS = [
    "CTCF", "NFIC", "NFIB", "NFIX", "SP1", "SP2",
    "ELK1", "ETV5", "CEBPB", "SOX2", "FOXA2", "NRF1", "TCF7L2",
]
TATA_TFS = ["TBP"]
ALL_FETCH_TFS = HIGH_NME_TFS + LOW_MML_TFS + TATA_TFS
REL_SCORE_THRESHOLD = 0.85

# Lookup table for ASCII bases: A=0, C=1, G=2, T=3, N/other=4
BASE_LUT = np.full(256, 4, dtype=np.uint8)
BASE_LUT[ord("A")] = 0
BASE_LUT[ord("a")] = 0
BASE_LUT[ord("C")] = 1
BASE_LUT[ord("c")] = 1
BASE_LUT[ord("G")] = 2
BASE_LUT[ord("g")] = 2
BASE_LUT[ord("T")] = 3
BASE_LUT[ord("t")] = 3

COMPLEMENT = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")


def revcomp(seq):
    return seq.translate(COMPLEMENT)[::-1]


def find_fasta_file():
    search_roots = [os.path.join(ROOT_DIR, "data_raw"), "data_raw"]
    for root in search_roots:
        if not os.path.exists(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if not d.startswith(".") and d != "__pycache__"]
            for fn in filenames:
                low = fn.lower()
                if (low.endswith(".fa") or low.endswith(".fasta")) and not low.endswith(".fai"):
                    return os.path.join(dirpath, fn)
    raise FileNotFoundError("Uncompressed .fa/.fasta genome file not found in data_raw/.")


def fetch_or_load_jaspar_motifs():
    """Fetch 30 panel TFs + TBP from JASPAR CORE vertebrate REST API and cache inside project_v2/data/."""
    if os.path.exists(MOTIF_CACHE_PATH) and os.path.getsize(MOTIF_CACHE_PATH) > 100:
        print(f"Loading cached JASPAR v2 motifs from: {MOTIF_CACHE_PATH}")
        with open(MOTIF_CACHE_PATH, "r", encoding="utf-8") as f:
            parsed = list(motifs.parse(f, "jaspar"))
        print(f"Loaded {len(parsed)} JASPAR motifs from cache.")
        return parsed

    print(f"Fetching {len(ALL_FETCH_TFS)} JASPAR CORE vertebrate PWMs from jaspar.elixir.no ...")
    session = requests.Session()
    jaspar_blocks = []
    missing = []

    for tf in ALL_FETCH_TFS:
        try:
            r = session.get(
                "https://jaspar.elixir.no/api/v1/matrix/",
                params={
                    "collection": "CORE",
                    "tax_group": "vertebrates",
                    "name": tf,
                    "version": "latest",
                    "format": "json",
                },
                timeout=15,
            )
            r.raise_for_status()
            results = r.json().get("results", [])
            match = next((x for x in results if x.get("name", "").upper() == tf.upper()), None)
            if match is None and results:
                match = results[0]
            if match is None:
                missing.append(tf)
                continue

            mid = match["matrix_id"]
            r_pfm = session.get(
                f"https://jaspar.elixir.no/api/v1/matrix/{mid}/",
                params={"format": "jaspar"},
                timeout=15,
            )
            r_pfm.raise_for_status()
            jaspar_blocks.append(r_pfm.text.strip())
            print(f"  [OK] {tf:8s} -> {mid}")
        except Exception as exc:
            print(f"  [Warn] Failed to fetch {tf}: {exc}")
            missing.append(tf)

    if not jaspar_blocks:
        raise RuntimeError("Could not fetch any JASPAR motifs (check internet/DNS).")

    full_text = "\n\n".join(jaspar_blocks) + "\n"
    with open(MOTIF_CACHE_PATH, "w", encoding="utf-8") as f:
        f.write(full_text)

    parsed = list(motifs.parse(io.StringIO(full_text), "jaspar"))
    print(f"Cached {len(parsed)} JASPAR motifs to {MOTIF_CACHE_PATH} (missing: {missing or 'none'}).")
    return parsed


def build_pssm_arrays(motif_list):
    """Compile Biopython motifs into 5xW NumPy log-odds tables; separate TBP for TATA-box."""
    panel_compiled = []
    tata_compiled = None
    seen_names = set()

    for m in motif_list:
        tf_name = m.name.upper().split("::")[0]
        if tf_name in seen_names:
            continue
        seen_names.add(tf_name)

        pwm = m.counts.normalize(pseudocounts=0.5)
        pssm = pwm.log_odds()
        w = len(pssm["A"])

        fwd = np.full((5, w), -100.0, dtype=np.float32)
        fwd[0, :] = pssm["A"]
        fwd[1, :] = pssm["C"]
        fwd[2, :] = pssm["G"]
        fwd[3, :] = pssm["T"]

        rev = np.full((5, w), -100.0, dtype=np.float32)
        rev[0, :] = fwd[3, ::-1]
        rev[1, :] = fwd[2, ::-1]
        rev[2, :] = fwd[1, ::-1]
        rev[3, :] = fwd[0, ::-1]

        s_max = float(np.sum(np.max(fwd[:4, :], axis=0)))
        s_min = float(np.sum(np.min(fwd[:4, :], axis=0)))
        denom = max(s_max - s_min, 1e-6)

        if tf_name == "TBP":
            tata_compiled = (tf_name, w, fwd, s_min, denom)
        else:
            group = "high_nme" if tf_name in HIGH_NME_TFS else ("low_mml" if tf_name in LOW_MML_TFS else "other")
            panel_compiled.append((tf_name, group, w, fwd, rev, s_min, denom))

    return panel_compiled, tata_compiled


def compute_cpg_stats(seq_upper):
    """Exact Saxonov et al. (2006) / Fang et al. (2023) CpG density & GC content."""
    n_a = seq_upper.count("A")
    n_c = seq_upper.count("C")
    n_g = seq_upper.count("G")
    n_t = seq_upper.count("T")
    valid_len = n_a + n_c + n_g + n_t
    if valid_len < 50:
        return np.nan, np.nan, 0

    obs_cpg = seq_upper.count("CG")
    exp_cpg = (((n_c + n_g) / 2.0) ** 2) / valid_len
    cpg_density = (obs_cpg / exp_cpg) if exp_cpg > 0 else np.nan
    gc_content = (n_c + n_g) / valid_len
    return cpg_density, gc_content, obs_cpg


def score_tata(seq_bytes, tata_compiled):
    """Forward-strand TBP score in the [-45, -15] bp core promoter window."""
    if tata_compiled is None:
        return np.nan
    _, w, fwd, s_min, denom = tata_compiled
    arr = BASE_LUT[np.frombuffer(seq_bytes, dtype=np.uint8)]
    n_pos = len(arr) - w + 1
    if n_pos <= 0:
        return np.nan
    s_fwd = np.zeros(n_pos, dtype=np.float32)
    for k in range(w):
        s_fwd += fwd[arr[k : k + n_pos], k]
    rel = (s_fwd - s_min) / denom
    return float(np.max(rel))


def score_sequence_all_motifs(seq_bytes, compiled_motifs):
    """Vectorized dual-strand PWM scan returning max relative score & hit counts."""
    arr = BASE_LUT[np.frombuffer(seq_bytes, dtype=np.uint8)]
    L = len(arr)

    scores_out = {}
    high_nme_hits = 0
    low_mml_hits = 0
    high_nme_max_list = []
    low_mml_max_list = []

    for tf_name, group, w, fwd, rev, s_min, denom in compiled_motifs:
        n_pos = L - w + 1
        if n_pos <= 0:
            scores_out[f"tf_{tf_name}"] = np.nan
            continue

        s_fwd = np.zeros(n_pos, dtype=np.float32)
        s_rev = np.zeros(n_pos, dtype=np.float32)
        for k in range(w):
            bases = arr[k : k + n_pos]
            s_fwd += fwd[bases, k]
            s_rev += rev[bases, k]

        best_both = np.maximum(s_fwd, s_rev)
        rel = (best_both - s_min) / denom
        max_rel = float(np.max(rel))
        n_hits = int(np.sum(rel >= REL_SCORE_THRESHOLD))

        scores_out[f"tf_{tf_name}"] = max_rel
        if group == "high_nme":
            high_nme_hits += n_hits
            high_nme_max_list.append(max_rel)
        elif group == "low_mml":
            low_mml_hits += n_hits
            low_mml_max_list.append(max_rel)

    scores_out["high_nme_tf_hits"] = high_nme_hits
    scores_out["low_mml_tf_hits"] = low_mml_hits
    scores_out["high_nme_tf_mean_max"] = float(np.mean(high_nme_max_list)) if high_nme_max_list else np.nan
    scores_out["low_mml_tf_mean_max"] = float(np.mean(low_mml_max_list)) if low_mml_max_list else np.nan
    scores_out["tf_nme_minus_mml_score"] = scores_out["high_nme_tf_mean_max"] - scores_out["low_mml_tf_mean_max"]
    return scores_out


def main():
    t0 = time.time()

    fasta_path = find_fasta_file()
    print(f"Using FASTA genome: {fasta_path}")
    genome = Fasta(fasta_path, as_raw=True, sequence_always_upper=True)

    motif_list = fetch_or_load_jaspar_motifs()
    panel_motifs, tata_motif = build_pssm_arrays(motif_list)
    n_hn = sum(1 for x in panel_motifs if x[1] == "high_nme")
    n_lm = sum(1 for x in panel_motifs if x[1] == "low_mml")
    print(f"Compiled {len(panel_motifs)} panel PWMs ({n_hn} High-NME, {n_lm} Low-MML) + TBP={tata_motif is not None}.")

    mav_df = pd.read_csv(MAV_PATH, usecols=["gene_id", "mav"])
    tss_df = pd.read_csv(
        TSS_PATH,
        usecols=["gene_id", "chrom", "strand", "win500_start", "win500_end", "win2kb_start", "win2kb_end", "tata_start", "tata_end"],
    )
    genes = tss_df.merge(mav_df, on="gene_id", how="inner").reset_index(drop=True)
    n_genes = len(genes)
    print(f"Extracting sequence, TATA-box, and TF motif features for {n_genes:,} target genes...\n")

    chrom_lengths = {c: len(genome[c]) for c in genes["chrom"].unique() if c in genome}
    rows = []

    for i, row in enumerate(genes.itertuples(index=False), start=1):
        chrom = row.chrom
        if chrom not in chrom_lengths:
            continue
        clen = chrom_lengths[chrom]

        s2 = max(0, int(row.win2kb_start) - 1)
        e2 = min(clen, int(row.win2kb_end))
        seq_2kb = genome[chrom][s2:e2]

        s5 = max(0, int(row.win500_start) - 1)
        e5 = min(clen, int(row.win500_end))
        seq_500 = seq_2kb[(s5 - s2) : (e5 - s2)]

        st = max(0, int(row.tata_start) - 1)
        et = min(clen, int(row.tata_end))
        seq_tata = seq_2kb[(st - s2) : (et - s2)] if (st >= s2 and et <= e2) else genome[chrom][st:et]

        if row.strand == "-":
            seq_2kb = revcomp(seq_2kb)
            seq_500 = revcomp(seq_500)
            seq_tata = revcomp(seq_tata)

        cpg_d500, gc_500, obs_500 = compute_cpg_stats(seq_500)
        cpg_d2kb, gc_2kb, _ = compute_cpg_stats(seq_2kb)
        is_cpg_island = int((cpg_d500 >= 0.6) and (gc_500 >= 0.5)) if (np.isfinite(cpg_d500) and np.isfinite(gc_500)) else 0
        tata_score = score_tata(seq_tata.encode("ascii", errors="ignore"), tata_motif)

        rec = {
            "gene_id": row.gene_id,
            "cpg_density_500": cpg_d500,
            "cpg_density_2kb": cpg_d2kb,
            "gc_content_500": gc_500,
            "gc_content_2kb": gc_2kb,
            "cpg_obs_500": obs_500,
            "is_cpg_island": is_cpg_island,
            "tata_box_score": tata_score,
        }

        motif_feats = score_sequence_all_motifs(seq_500.encode("ascii", errors="ignore"), panel_motifs)
        rec.update(motif_feats)
        rows.append(rec)

        if i % 1000 == 0 or i == n_genes:
            print(f"  Processed {i:,}/{n_genes:,} genes in {time.time() - t0:.1f}s...")

    seq_df = pd.DataFrame(rows)
    seq_df.to_csv(OUT_PATH, index=False)
    print(f"\nSaved {len(seq_df):,} rows x {seq_df.shape[1]} columns to {OUT_PATH}")

    if os.path.exists(METH_PATH):
        meth_df = pd.read_csv(METH_PATH, usecols=["gene_id", "cpg_n_500", "nme_500", "mml_500", "nme_2kb", "mml_2kb"])
        meth_df = meth_df[meth_df["cpg_n_500"] >= 3]
        chk = seq_df.merge(meth_df, on="gene_id").merge(mav_df, on="gene_id")
        print("\nBiological sanity checks (Cf. Fang et al. Fig. 3C: r(CpG, NME)=-0.21, r(CpG, MML)=-0.35):")
        for a, b in [
            ("cpg_density_500", "nme_500"),
            ("cpg_density_500", "mml_500"),
            ("cpg_density_2kb", "nme_2kb"),
            ("cpg_density_2kb", "mml_2kb"),
            ("cpg_density_500", "mav"),
            ("tata_box_score", "mav"),
            ("high_nme_tf_hits", "mav"),
            ("low_mml_tf_hits", "mav"),
        ]:
            sub = chk[[a, b]].dropna()
            print(f"  Pearson r({a:20s}, {b:8s}) = {sub[a].corr(sub[b]):+.4f} (n={len(sub):,})")


if __name__ == "__main__":
    main()
