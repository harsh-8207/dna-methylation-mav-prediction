import gzip
import json
import os
import re
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import SplineTransformer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

TSS_PATH = os.path.join(DATA_DIR, "01_genes_tss.csv")
OUT_PATH = os.path.join(DATA_DIR, "02_target_mav.csv")
COUNTS_PATH = os.path.join(DATA_DIR, "step2_counts.json")
PLOT_PATH = os.path.join(RESULTS_DIR, "fig1_mav_spline.png")

MAX_SAMPLES = 5
MIN_GENES_PER_CELL = 500
MIN_CELL_FRACTION = 0.02
RIBO_PATTERN = re.compile(r"^(RPS|RPL|MRPS|MRPL)(\d+[A-Z0-9]*|A|P\d+)$", re.IGNORECASE)
MT_PATTERN = re.compile(r"^MT-", re.IGNORECASE)


def find_matrix_files():
    """Locate all 10x .matrix.mtx.gz files inside data_raw/GSE165087_RAW."""
    found = []
    search_roots = [
        os.path.join(ROOT_DIR, "data_raw", "GSE165087_RAW"),
        os.path.join("data_raw", "GSE165087_RAW"),
    ]
    seen = set()
    for root in search_roots:
        if not os.path.exists(root):
            continue
        for dirpath, _, filenames in os.walk(root):
            for fn in filenames:
                if fn.endswith("matrix.mtx.gz"):
                    full_path = os.path.abspath(os.path.join(dirpath, fn))
                    if full_path not in seen:
                        seen.add(full_path)
                        found.append(full_path)
    if not found:
        raise FileNotFoundError("No *matrix.mtx.gz files found in data_raw/GSE165087_RAW/.")
    found.sort(key=lambda p: os.path.getsize(p), reverse=True)
    return found


def fit_smooth_mav(means, stds):
    """Fit smooth cubic B-spline in log1p(mean) space + linear mean term for exact orthogonality."""
    u = np.log1p(means).reshape(-1, 1)
    spline = SplineTransformer(n_knots=6, degree=3, knots="quantile", extrapolation="linear")
    u_basis = spline.fit_transform(u)
    design = np.hstack([u_basis, means.reshape(-1, 1)])
    reg = LinearRegression()
    reg.fit(design, stds)
    fitted = reg.predict(design)
    mav = stds - fitted
    return fitted, mav


def compute_sample_mav(matrix_path, valid_protein_ids):
    """Compute paper-aligned smooth log1p B-spline MAV for a single 10x Genomics sample."""
    prefix = matrix_path.replace("matrix.mtx.gz", "")
    features_path = prefix + "features.tsv.gz"
    sample_name = os.path.basename(prefix).rstrip("._-")

    if not os.path.exists(features_path):
        raise FileNotFoundError(f"Missing features file for {sample_name}: {features_path}")

    with gzip.open(matrix_path, "rb") as f:
        mat = scipy.io.mmread(f).tocsr()

    features = pd.read_csv(features_path, sep="\t", header=None, compression="gzip")
    gene_ids = features[0].astype(str).str.split(".").str[0].values
    gene_names = features[1].astype(str).values if features.shape[1] > 1 else gene_ids

    n_genes_raw, n_cells_raw = mat.shape

    # 1. Retain cells with >= 500 expressed genes
    genes_per_cell = np.asarray((mat > 0).sum(axis=0)).ravel()
    keep_cells = genes_per_cell >= MIN_GENES_PER_CELL
    mat = mat[:, keep_cells].tocsr()
    n_cells = mat.shape[1]

    if n_cells < 100:
        print(f"  [Skip] {sample_name}: only {n_cells} cells passed >= {MIN_GENES_PER_CELL} genes filter.")
        return None

    # 2. Library sizes computed across ALL genes before gene filtering
    lib_sizes = np.asarray(mat.sum(axis=0)).ravel().astype(np.float64)
    nonzero_lib = lib_sizes > 0
    if not np.all(nonzero_lib):
        mat = mat[:, nonzero_lib].tocsr()
        lib_sizes = lib_sizes[nonzero_lib]
        n_cells = mat.shape[1]

    # 3. Filter genes BEFORE spline fitting: protein_coding only, non-ribo, non-MT, >= 2% cells
    pct_expressed = np.asarray((mat > 0).sum(axis=1)).ravel() / n_cells
    is_protein = np.array([gid in valid_protein_ids for gid in gene_ids])
    is_ribo = np.array([bool(RIBO_PATTERN.match(g)) for g in gene_names])
    is_mt = np.array([bool(MT_PATTERN.match(g)) for g in gene_names])
    keep_genes = (pct_expressed >= MIN_CELL_FRACTION) & is_protein & (~is_ribo) & (~is_mt)

    if features.shape[1] > 2:
        is_gene_expr = features[2].astype(str).values == "Gene Expression"
        if np.any(is_gene_expr):
            keep_genes &= is_gene_expr

    mat = mat[keep_genes, :].tocsr()
    kept_ids = gene_ids[keep_genes]
    kept_names = gene_names[keep_genes]
    kept_pct = pct_expressed[keep_genes]

    # 4. Library-size normalise (CP10K) and log2(x + 1) transform
    scale_factors = sp.diags(1e4 / lib_sizes)
    mat_norm = (mat @ scale_factors).tocsr()
    mat_norm.data = np.log2(mat_norm.data + 1.0)

    # 5. Compute mean (m_i) and unbiased sample std dev (s_i, ddof=1) in low-RAM chunks
    n_kept = mat_norm.shape[0]
    means = np.empty(n_kept, dtype=np.float64)
    stds = np.empty(n_kept, dtype=np.float64)
    chunk_size = 500
    for start in range(0, n_kept, chunk_size):
        end = min(start + chunk_size, n_kept)
        block = mat_norm[start:end].toarray()
        means[start:end] = block.mean(axis=1)
        stds[start:end] = block.std(axis=1, ddof=1)

    # 6. Fit smooth log1p cubic B-spline
    fitted_stds, mav = fit_smooth_mav(means, stds)
    r_check = float(np.corrcoef(means, mav)[0, 1])

    print(
        f"  [OK] {sample_name}: {n_cells:,}/{n_cells_raw:,} cells | "
        f"{n_kept:,}/{n_genes_raw:,} genes | r(mean, MAV)={r_check:+.5f} | "
        f"MAV [{mav.min():.3f}, {mav.max():.3f}]"
    )

    return pd.DataFrame({
        "gene_id": kept_ids,
        "gene_name": kept_names,
        "sample": sample_name,
        "mean_expr": means,
        "std_expr": stds,
        "fitted_std": fitted_stds,
        "pct_expressed": kept_pct,
        "mav": mav,
    })


def main():
    tss_df = pd.read_csv(TSS_PATH, usecols=["gene_id", "gene_type"])
    valid_protein_ids = set(tss_df.loc[tss_df["gene_type"] == "protein_coding", "gene_id"])

    matrix_files = find_matrix_files()
    selected = matrix_files[:MAX_SAMPLES]
    print(f"Found {len(matrix_files)} scRNA-seq samples. Processing top {len(selected)} largest samples...\n")

    sample_dfs = []
    for path in selected:
        df_s = compute_sample_mav(path, valid_protein_ids)
        if df_s is not None:
            sample_dfs.append(df_s)

    if not sample_dfs:
        raise RuntimeError("No valid scRNA-seq samples produced MAV values.")

    all_df = pd.concat(sample_dfs, ignore_index=True)
    inter_r_mean = np.nan
    inter_r_min = np.nan
    if len(sample_dfs) > 1:
        pivot_mav = all_df.pivot_table(index="gene_id", columns="sample", values="mav")
        corr_mat = pivot_mav.corr()
        upper = corr_mat.values[np.triu_indices_from(corr_mat.values, k=1)]
        inter_r_mean = float(np.nanmean(upper))
        inter_r_min = float(np.nanmin(upper))
        print(f"\nInter-sample MAV Pearson r: mean = {inter_r_mean:.3f}, min = {inter_r_min:.3f}")

    # Aggregate per gene (require presence in at least ceil(n_samples/2) = 3 of 5 samples)
    min_req = max(1, (len(sample_dfs) + 1) // 2)
    agg = (
        all_df.groupby("gene_id", as_index=False)
        .agg(
            gene_name=("gene_name", "first"),
            n_samples=("sample", "nunique"),
            mean_expr=("mean_expr", "mean"),
            std_expr=("std_expr", "mean"),
            fitted_std=("fitted_std", "mean"),
            pct_expressed=("pct_expressed", "mean"),
            mav=("mav", "mean"),
            mav_std_across_samples=("mav", "std"),
        )
    )
    agg = agg[agg["n_samples"] >= min_req].reset_index(drop=True)

    # Verify independence gate on aggregated MAV
    agg_r = float(agg["mean_expr"].corr(agg["mav"]))
    agg_mean = float(agg["mav"].mean())
    print(f"\nAggregated ({len(agg):,} genes): mean(MAV) = {agg_mean:+.6f}, Pearson r(mean_expr, MAV) = {agg_r:+.6f}")

    # Diagnostic 2-panel plot
    first_df = sample_dfs[0].sort_values("mean_expr")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    axes[0].scatter(first_df["mean_expr"], first_df["std_expr"], s=6, alpha=0.35, color="#2E86AB", label="Genes (observed)")
    axes[0].plot(first_df["mean_expr"], first_df["fitted_std"], color="crimson", lw=2.2, label="Smooth log1p B-spline")
    axes[0].set_xlabel("Mean log2(CP10K + 1) expression (m_i)")
    axes[0].set_ylabel("Sample Standard Deviation (s_i)")
    axes[0].set_title(f"MAV Calibration Curve ({first_df['sample'].iloc[0]})")
    axes[0].legend()

    axes[1].scatter(agg["mean_expr"], agg["mav"], s=6, alpha=0.32, color="#4C72B0", label="Aggregated genes")
    axes[1].axhline(0.0, color="crimson", lw=1.8, linestyle="--", label="Zero-residual baseline")
    axes[1].set_xlabel("Mean log2(CP10K + 1) expression (m_i)")
    axes[1].set_ylabel("Mean-Adjusted Variability (MAV = s_i - s_hat_i)")
    axes[1].set_title(f"Residual Independence Check (r = {agg_r:+.4f})")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=180, bbox_inches="tight")
    plt.close()

    agg.to_csv(OUT_PATH, index=False)
    with open(COUNTS_PATH, "w", encoding="utf-8") as cf:
        json.dump(
            {
                "n_expressed_protein_coding": len(agg),
                "mean_mav": agg_mean,
                "corr_mean_mav": agg_r,
                "inter_sample_r_mean": inter_r_mean,
                "inter_sample_r_min": inter_r_min,
            },
            cf,
            indent=2,
        )

    print(f"Saved {len(agg):,} target genes to {OUT_PATH}")
    print(f"Saved diagnostic spline plot to {PLOT_PATH}")


if __name__ == "__main__":
    main()
