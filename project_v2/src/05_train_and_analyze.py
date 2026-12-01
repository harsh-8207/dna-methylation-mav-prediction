import json
import os
import warnings
import joblib
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu, pearsonr, spearmanr
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_selection import mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RES_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RES_DIR, exist_ok=True)

SEED = 42
sns.set_theme(style="whitegrid", context="notebook")

LEAKAGE_FORBIDDEN = {
    "mean_expr", "std_expr", "fitted_std", "pct_expressed",
    "n_samples", "mav_std_across_samples", "cpg_n_500", "cpg_n_2kb", "mav",
}


def load_and_merge():
    """Merge TSS, MAV target, WGBS methylation, and FASTA sequence/TF features with strict gates."""
    tss = pd.read_csv(
        os.path.join(DATA_DIR, "01_genes_tss.csv"),
        usecols=["gene_id", "gene_name", "gene_type", "chrom", "strand", "tss"],
    )
    mav = pd.read_csv(
        os.path.join(DATA_DIR, "02_target_mav.csv"),
        usecols=["gene_id", "mean_expr", "std_expr", "fitted_std", "pct_expressed", "mav"],
    )
    meth = pd.read_csv(os.path.join(DATA_DIR, "03_methylation_features.csv"))
    seq = pd.read_csv(os.path.join(DATA_DIR, "04_sequence_features.csv"))

    df = (
        tss.merge(mav, on="gene_id", how="inner")
        .merge(meth, on="gene_id", how="inner")
        .merge(seq, on="gene_id", how="inner")
    )
    n_joined = len(df)

    # Strict quality filters
    df = df[df["gene_type"] == "protein_coding"]
    df = df[df["cpg_n_500"] >= 3]
    df = df.dropna(subset=["mav", "nme_500", "mml_500", "cpg_density_500"]).reset_index(drop=True)
    n_clean = len(df)

    # Build transparent Data Funnel CSV
    s1 = json.load(open(os.path.join(DATA_DIR, "step1_counts.json"), encoding="utf-8"))
    s2 = json.load(open(os.path.join(DATA_DIR, "step2_counts.json"), encoding="utf-8"))
    s3 = json.load(open(os.path.join(DATA_DIR, "step3_counts.json"), encoding="utf-8"))

    funnel = pd.DataFrame([
        {"Stage": "1. GENCODE v50 Genes (chr1-22, chrX)", "Count": s1["n_all_valid_chrom"], "Notes": "Excludes chrY, chrM, unplaced scaffolds"},
        {"Stage": "2. Strictly protein_coding Genes", "Count": s1["n_protein_coding"], "Notes": "Removes lncRNAs, pseudogenes, artifacts"},
        {"Stage": "3. Expressed in CLL scRNA-seq (>=3/5 samples)", "Count": s2["n_expressed_protein_coding"], "Notes": ">=500 genes/cell, >=2% cells, excludes MT-* & RPS/RPL"},
        {"Stage": "4. WGBS Promoter Coverage (>=3 CpGs at >=10x in +-500bp)", "Count": s3["genes_ge3_cpgs_500bp"], "Notes": f"Merged {s3['merged_cpg_sites_ge10x']:,} symmetric CpGs from {s3['total_wgbs_rows']:,} raw rows"},
        {"Stage": "5. Final Clean ML Dataset (All Features Valid)", "Count": n_clean, "Notes": f"Dropped {n_joined - n_clean} low-CpG/missing rows"},
    ])
    funnel.to_csv(os.path.join(RES_DIR, "01_data_funnel.csv"), index=False)
    print(f"Final clean ML dataset: {n_clean:,} protein-coding genes (funnel saved to results/01_data_funnel.csv).")
    return df, funnel


def eval_regression(y_true, y_pred, p01, p99):
    """Evaluate raw and 1%-Winsorized regression & correlation metrics."""
    r, p_r = pearsonr(y_true, y_pred)
    rho, p_rho = spearmanr(y_true, y_pred)
    yw = np.clip(y_true, p01, p99)
    pw = np.clip(y_pred, p01, p99)
    rw, _ = pearsonr(yw, pw)
    return {
        "Test_R2": float(r2_score(y_true, y_pred)),
        "Pearson_r": float(r),
        "Pearson_p": float(p_r),
        "Spearman_rho": float(rho),
        "Spearman_p": float(p_rho),
        "Test_R2_Winsor": float(r2_score(yw, pw)),
        "Pearson_r_Winsor": float(rw),
        "RMSE": float(root_mean_squared_error(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
    }


def categorize_feature(name):
    if name.startswith("nme_") or name.startswith("intermed_"):
        return "NME (Entropy)"
    if name.startswith("mml_"):
        return "MML (Mean Meth)"
    if name.startswith("cpg_") or name.startswith("gc_") or name in {"is_cpg_island", "tata_box_score"}:
        return "CpG / Sequence"
    return "TF Motif"


def make_biological_plots(df):
    """Plot 2 (Fang et al. Fig. 3C & 6A) and Plot 3 (Collinearity Heatmap)."""
    # --- Fig 2: Fang et al. Fig. 3C & Fig. 6A validation ---
    bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0, np.inf]
    labels = ["0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0", ">1.0"]
    tmp = df[["cpg_density_500", "nme_500", "mml_500"]].dropna().copy()
    tmp["cpg_bin"] = pd.cut(tmp["cpg_density_500"], bins=bins, labels=labels, right=True)

    tmp2 = df[["mav", "nme_500", "cpg_density_500"]].dropna().copy()
    tmp2["MAV Quartile"] = pd.qcut(tmp2["mav"], q=4, labels=["Q1\n(Stable)", "Q2", "Q3", "Q4\n(Variable)"])
    q1_nme = tmp2.loc[tmp2["MAV Quartile"] == "Q1\n(Stable)", "nme_500"]
    q4_nme = tmp2.loc[tmp2["MAV Quartile"] == "Q4\n(Variable)", "nme_500"]
    _, p_q4_q1 = mannwhitneyu(q4_nme, q1_nme, alternative="greater")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    sns.boxplot(data=tmp, x="cpg_bin", y="nme_500", ax=axes[0], color="#4C72B0", showfliers=False)
    axes[0].set_title("Promoter NME vs. CpG Density\n(Cf. Fang et al. Fig. 3C)")
    axes[0].set_xlabel("CpG Density (Obs / Exp)")
    axes[0].set_ylabel("Normalized Methylation Entropy (NME)")
    axes[0].tick_params(axis="x", rotation=15)

    sns.boxplot(data=tmp, x="cpg_bin", y="mml_500", ax=axes[1], color="#DD8452", showfliers=False)
    axes[1].set_title("Promoter MML vs. CpG Density\n(Cf. Fang et al. Fig. 3C)")
    axes[1].set_xlabel("CpG Density (Obs / Exp)")
    axes[1].set_ylabel("Mean Methylation Level (MML)")
    axes[1].tick_params(axis="x", rotation=15)

    sns.pointplot(data=tmp2, x="MAV Quartile", y="nme_500", ax=axes[2], color="#0F766E", capsize=0.14)
    axes[2].set_title(f"Promoter NME by MAV Quartile (Fig. 6A)\nQ4 > Q1 Mann-Whitney p = {p_q4_q1:.2e}")
    axes[2].set_xlabel("Gene Expression Variability Quartile")
    axes[2].set_ylabel("NME (±500 bp) ± 95% CI")

    plt.tight_layout()
    plt.savefig(os.path.join(RES_DIR, "fig2_biological_validation_fig3c_fig6a.png"), dpi=180, bbox_inches="tight")
    plt.close()

    # --- Fig 3: Feature Collinearity Heatmap ---
    heat_cols = [
        "nme_500", "nme_2kb", "intermed_cpg_frac_500",
        "mml_500", "mml_2kb", "mml_std_500",
        "cpg_density_500", "gc_content_500", "is_cpg_island", "tata_box_score",
        "high_nme_tf_hits", "low_mml_tf_hits", "mav",
    ]
    corr = df[heat_cols].corr(method="spearman")
    plt.figure(figsize=(10.5, 8.2))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0.0, vmin=-0.85, vmax=0.85, linewidths=0.4)
    plt.title("Spearman Correlation Matrix: Epigenetic, Sequence, TF Features & MAV (Zero RNA Leakage)", pad=12)
    plt.tight_layout()
    plt.savefig(os.path.join(RES_DIR, "fig3_feature_collinearity_heatmap.png"), dpi=180, bbox_inches="tight")
    plt.close()


def select_features_train_only(X_train, y_train, domain_cols, tf_indiv_cols, top_k=8):
    """Rank 30 individual TFs strictly inside 80% training data and keep top_k informative TFs."""
    scores = []
    X_tf_filled = X_train[tf_indiv_cols].fillna(X_train[tf_indiv_cols].median())
    mi = mutual_info_regression(X_tf_filled, y_train, random_state=SEED)
    for col, mi_val in zip(tf_indiv_cols, mi):
        rho, _ = spearmanr(X_tf_filled[col], y_train)
        scores.append({
            "tf": col,
            "abs_spearman": abs(float(rho)) if np.isfinite(rho) else 0.0,
            "mi": float(mi_val),
        })
    rank_df = pd.DataFrame(scores)
    rank_df["r_sp"] = rank_df["abs_spearman"].rank(ascending=False)
    rank_df["r_mi"] = rank_df["mi"].rank(ascending=False)
    rank_df["avg_rank"] = 0.5 * (rank_df["r_sp"] + rank_df["r_mi"])
    rank_df = rank_df.sort_values("avg_rank").reset_index(drop=True)
    selected_tfs = rank_df["tf"].head(top_k).tolist()
    print(f"Stage-2 Training-Only TF Selection: kept top {top_k}/30 TFs -> {selected_tfs}")
    return domain_cols + selected_tfs, selected_tfs


def main():
    df, _ = load_and_merge()
    make_biological_plots(df)

    # Strictly define 54 candidate features
    nme_cols = ["nme_500", "nme_2kb", "nme_up1kb", "nme_dn1kb", "nme_tss_dip", "intermed_cpg_frac_500"]
    mml_cols = ["mml_500", "mml_2kb", "mml_up1kb", "mml_dn1kb", "mml_std_500", "mml_std_2kb"]
    seq_core_cols = [
        "cpg_density_500", "cpg_density_2kb", "gc_content_500", "gc_content_2kb",
        "cpg_obs_500", "is_cpg_island", "tata_box_score",
    ]
    tf_agg_cols = [
        "high_nme_tf_hits", "low_mml_tf_hits",
        "high_nme_tf_mean_max", "low_mml_tf_mean_max", "tf_nme_minus_mml_score",
    ]
    tf_indiv_cols = [c for c in df.columns if c.startswith("tf_") and c != "tf_nme_minus_mml_score"]

    domain_cols = nme_cols + mml_cols + seq_core_cols + tf_agg_cols
    all_features = domain_cols + tf_indiv_cols
    assert len(all_features) == 54, f"Expected 54 features, got {len(all_features)}"
    assert len(set(all_features) & LEAKAGE_FORBIDDEN) == 0, "Leakage column detected!"

    # Stratified 80/20 Train-Test Split by MAV deciles
    y = df["mav"].to_numpy(dtype=np.float64)
    strat_bins = pd.qcut(y, q=10, labels=False, duplicates="drop")
    idx_all = df.index.to_numpy()
    idx_train, idx_test = train_test_split(idx_all, test_size=0.20, random_state=SEED, stratify=strat_bins)

    df["split"] = "TRAIN"
    df.loc[idx_test, "split"] = "UNSEEN_TEST"
    df.to_csv(os.path.join(DATA_DIR, "master_dataset_v2.csv"), index=False)

    X_train_all = df.loc[idx_train, all_features]
    X_test_all = df.loc[idx_test, all_features]
    y_train = df.loc[idx_train, "mav"].to_numpy(dtype=np.float64)
    y_test = df.loc[idx_test, "mav"].to_numpy(dtype=np.float64)

    q25_train, med_train, q75_train = [float(v) for v in np.quantile(y_train, [0.25, 0.50, 0.75])]
    p01_train, p99_train = [float(v) for v in np.quantile(y_train, [0.01, 0.99])]
    print(f"\nSplit: Train = {len(idx_train):,} (80%), Unseen Test = {len(idx_test):,} (20%)")

    # Stage-2 Feature Selection inside 80% Training Data
    selected_features, selected_tfs = select_features_train_only(X_train_all, y_train, domain_cols, tf_indiv_cols, top_k=8)
    X_train = X_train_all[selected_features]
    X_test = X_test_all[selected_features]

    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)

    # Check CV of All 54 vs Selected 32 using baseline RF
    rf_chk = Pipeline([("imp", SimpleImputer(strategy="median")), ("model", RandomForestRegressor(n_estimators=200, max_depth=6, min_samples_leaf=30, random_state=SEED, n_jobs=-1))])
    cv_all54 = float(np.mean(cross_val_score(rf_chk, X_train_all, y_train, cv=cv, scoring="r2", n_jobs=-1)))
    cv_sel32 = float(np.mean(cross_val_score(rf_chk, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1)))
    print(f"Feature Selection CV Check -> All 54 features CV R2 = {cv_all54:+.4f} | Selected {len(selected_features)} features CV R2 = {cv_sel32:+.4f}")

    # =========================================================================
    # TASK A: CONTINUOUS MAV REGRESSION BENCHMARK (4 MODELS)
    # =========================================================================
    print("\n--- Task A: Continuous MAV Regression Benchmark ---")
    reg_rows = []

    # 1. Dummy Baseline
    dummy_reg = DummyRegressor(strategy="mean")
    dummy_cv = cross_val_score(dummy_reg, X_train, y_train, cv=cv, scoring="r2")
    dummy_reg.fit(X_train, y_train)
    dummy_pred = dummy_reg.predict(X_test)
    m_dum = {
        "Model": "Dummy Baseline (Mean)",
        "CV_R2_Mean": float(np.mean(dummy_cv)),
        "CV_R2_Std": float(np.std(dummy_cv)),
        "Test_R2": float(r2_score(y_test, dummy_pred)),
        "Pearson_r": 0.0,
        "Pearson_p": 1.0,
        "Spearman_rho": 0.0,
        "Spearman_p": 1.0,
        "Test_R2_Winsor": float(r2_score(np.clip(y_test, p01_train, p99_train), np.clip(dummy_pred, p01_train, p99_train))),
        "Pearson_r_Winsor": 0.0,
        "RMSE": float(root_mean_squared_error(y_test, dummy_pred)),
        "MAE": float(mean_absolute_error(y_test, dummy_pred)),
    }
    reg_rows.append(m_dum)

    # 2. Ridge Regression
    ridge_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", RidgeCV(alphas=np.logspace(-2, 4, 25))),
    ])
    ridge_cv = cross_val_score(ridge_pipe, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1)
    ridge_pipe.fit(X_train, y_train)
    ridge_pred = ridge_pipe.predict(X_test)
    m_ridge = eval_regression(y_test, ridge_pred, p01_train, p99_train)
    m_ridge.update({"Model": "Ridge Regression (Linear)", "CV_R2_Mean": float(np.mean(ridge_cv)), "CV_R2_Std": float(np.std(ridge_cv))})
    reg_rows.append(m_ridge)

    # 3. Random Forest Regressor (Headline Model, unified n_estimators=500)
    rf_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(n_estimators=250, random_state=SEED, n_jobs=-1)),
    ])
    rf_grid = {
        "model__max_depth": [4, 6, 8, 12],
        "model__min_samples_leaf": [15, 30, 50],
        "model__max_features": ["sqrt", 0.4, 0.7],
    }
    rf_search = RandomizedSearchCV(rf_pipe, rf_grid, n_iter=15, cv=cv, scoring="r2", random_state=SEED, n_jobs=-1)
    rf_search.fit(X_train, y_train)
    best_rf_params = {k.replace("model__", ""): v for k, v in rf_search.best_params_.items()}
    print(f"  [RF Best Params] {best_rf_params}")

    best_rf_reg = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(n_estimators=500, random_state=SEED, n_jobs=-1, **best_rf_params)),
    ])
    rf_cv = cross_val_score(best_rf_reg, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1)
    best_rf_reg.fit(X_train, y_train)
    rf_pred = best_rf_reg.predict(X_test)
    m_rf = eval_regression(y_test, rf_pred, p01_train, p99_train)
    m_rf.update({"Model": "Random Forest (Tuned)", "CV_R2_Mean": float(np.mean(rf_cv)), "CV_R2_Std": float(np.std(rf_cv))})
    reg_rows.append(m_rf)

    # 4. HistGradientBoosting Regressor
    hgb_pipe = Pipeline([
        ("model", HistGradientBoostingRegressor(random_state=SEED)),
    ])
    hgb_grid = {
        "model__max_iter": [100, 200],
        "model__learning_rate": [0.02, 0.05],
        "model__max_depth": [3, 4, 5],
        "model__min_samples_leaf": [20, 40],
        "model__l2_regularization": [1.0, 10.0],
    }
    hgb_search = RandomizedSearchCV(hgb_pipe, hgb_grid, n_iter=16, cv=cv, scoring="r2", random_state=SEED, n_jobs=-1)
    hgb_search.fit(X_train, y_train)
    best_hgb_reg = hgb_search.best_estimator_
    hgb_cv = cross_val_score(best_hgb_reg, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1)
    hgb_pred = best_hgb_reg.predict(X_test)
    m_hgb = eval_regression(y_test, hgb_pred, p01_train, p99_train)
    m_hgb.update({"Model": "HistGradientBoosting (Tuned)", "CV_R2_Mean": float(np.mean(hgb_cv)), "CV_R2_Std": float(np.std(hgb_cv))})
    reg_rows.append(m_hgb)

    reg_df = pd.DataFrame(reg_rows)[[
        "Model", "CV_R2_Mean", "CV_R2_Std", "Test_R2", "Pearson_r", "Pearson_p",
        "Spearman_rho", "Spearman_p", "Test_R2_Winsor", "Pearson_r_Winsor", "RMSE", "MAE",
    ]]
    reg_df.to_csv(os.path.join(RES_DIR, "02_regression_benchmark.csv"), index=False)
    print(reg_df[["Model", "CV_R2_Mean", "Test_R2", "Pearson_r", "Pearson_p", "Spearman_rho", "Pearson_r_Winsor"]].to_string(index=False))

    # =========================================================================
    # 4-WAY FEATURE ABLATION STUDY (Unified n_estimators=500)
    # =========================================================================
    print("\n--- 4-Way Feature Ablation Study (Random Forest, n_estimators=500) ---")
    seq_subset = seq_core_cols + tf_agg_cols + selected_tfs
    ablation_defs = [
        ("0a. MML Only", mml_cols),
        ("0b. NME Only", nme_cols),
        ("1. DNA Sequence Only", seq_subset),
        ("2. Mean Meth + Sequence (MML)", mml_cols + seq_subset),
        ("3. Entropy + Sequence (NME)", nme_cols + seq_subset),
        ("4. Full (NME + MML + Sequence)", selected_features),
    ]
    ab_rows = []
    for label, cols in ablation_defs:
        pipe_ab = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(n_estimators=500, random_state=SEED, n_jobs=-1, **best_rf_params)),
        ])
        cv_ab = cross_val_score(pipe_ab, X_train_all[cols], y_train, cv=cv, scoring="r2", n_jobs=-1)
        pipe_ab.fit(X_train_all[cols], y_train)
        pred_ab = pipe_ab.predict(X_test_all[cols])
        m_ab = eval_regression(y_test, pred_ab, p01_train, p99_train)
        m_ab["Feature_Set"] = label
        m_ab["Num_Features"] = len(cols)
        m_ab["CV_R2_Mean"] = float(np.mean(cv_ab))
        ab_rows.append(m_ab)
    ab_df = pd.DataFrame(ab_rows)[[
        "Feature_Set", "Num_Features", "CV_R2_Mean", "Test_R2", "Pearson_r", "Spearman_rho", "Pearson_r_Winsor", "RMSE",
    ]]
    ab_df.to_csv(os.path.join(RES_DIR, "03_feature_ablation.csv"), index=False)
    print(ab_df.to_string(index=False))

    # =========================================================================
    # TASK B: REGIME CLASSIFICATION (High-MAV Q4 vs. Stable Q1)
    # =========================================================================
    print("\n--- Task B: High Variability (Q4) vs. Stable (Q1) Classification ---")
    tr_ext_mask = (y_train <= q25_train) | (y_train >= q75_train)
    te_ext_mask = (y_test <= q25_train) | (y_test >= q75_train)
    X_tr_cls = X_train.loc[tr_ext_mask]
    y_tr_cls = (y_train[tr_ext_mask] >= q75_train).astype(int)
    X_te_cls = X_test.loc[te_ext_mask]
    y_te_cls = (y_test[te_ext_mask] >= q75_train).astype(int)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cls_models = {
        "Dummy Baseline (Most Freq)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(C=0.5, max_iter=1000, random_state=SEED)),
        ]),
        "Random Forest Classifier": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=500, max_depth=6, min_samples_leaf=20,
                max_features="sqrt", random_state=SEED, n_jobs=-1,
            )),
        ]),
        "HistGradientBoosting Classifier": HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.03, max_depth=3, min_samples_leaf=25, l2_regularization=5.0, random_state=SEED
        ),
    }

    cls_rows = []
    roc_curves = {}
    rf_cm = None
    best_rf_cls = None
    for name, clf in cls_models.items():
        cv_auc = cross_val_score(clf, X_tr_cls, y_tr_cls, cv=skf, scoring="roc_auc", n_jobs=-1)
        cv_acc = cross_val_score(clf, X_tr_cls, y_tr_cls, cv=skf, scoring="accuracy", n_jobs=-1)
        clf.fit(X_tr_cls, y_tr_cls)
        prob = clf.predict_proba(X_te_cls)[:, 1]
        pred_lbl = clf.predict(X_te_cls)
        cls_rows.append({
            "Model": name,
            "CV_Accuracy": float(np.mean(cv_acc)),
            "CV_Accuracy_Std": float(np.std(cv_acc)),
            "Test_Accuracy": float(accuracy_score(y_te_cls, pred_lbl)),
            "CV_ROC_AUC": float(np.mean(cv_auc)),
            "CV_ROC_AUC_Std": float(np.std(cv_auc)),
            "Test_ROC_AUC": float(roc_auc_score(y_te_cls, prob)),
            "Accuracy": float(accuracy_score(y_te_cls, pred_lbl)),
            "Precision": float(precision_score(y_te_cls, pred_lbl, zero_division=0)),
            "Recall": float(recall_score(y_te_cls, pred_lbl, zero_division=0)),
            "F1_Score": float(f1_score(y_te_cls, pred_lbl, zero_division=0)),
        })
        fpr, tpr, _ = roc_curve(y_te_cls, prob)
        roc_curves[name] = (fpr, tpr, cls_rows[-1]["Test_ROC_AUC"])
        if name == "Random Forest Classifier":
            rf_cm = confusion_matrix(y_te_cls, pred_lbl)
            best_rf_cls = clf

    cls_df = pd.DataFrame(cls_rows)
    cls_df.to_csv(os.path.join(RES_DIR, "04_classification_q4_vs_q1.csv"), index=False)
    print(cls_df.to_string(index=False))

    # =========================================================================
    # PERMUTATION IMPORTANCE + SAVE MODELS & PREDICTIONS
    # =========================================================================
    print("\n--- Computing Held-Out Test Permutation Importance (30 repeats) ---")
    perm = permutation_importance(best_rf_reg, X_test, y_test, n_repeats=30, random_state=SEED, scoring="r2", n_jobs=-1)
    mdi = best_rf_reg.named_steps["model"].feature_importances_
    imp_df = pd.DataFrame({
        "Feature": selected_features,
        "Category": [categorize_feature(f) for f in selected_features],
        "MDI_Importance": mdi,
        "Perm_Importance_Mean": perm.importances_mean,
        "Perm_Importance_Std": perm.importances_std,
    }).sort_values("Perm_Importance_Mean", ascending=False).reset_index(drop=True)
    imp_df.to_csv(os.path.join(RES_DIR, "05_feature_importance.csv"), index=False)
    print(imp_df[["Feature", "Category", "Perm_Importance_Mean", "Perm_Importance_Std"]].head(10).to_string(index=False))

    # Save Unseen Test Predictions
    var_prob_all = best_rf_cls.predict_proba(X_test)[:, 1]
    preds_df = df.loc[idx_test, [
        "gene_id", "gene_name", "chrom", "nme_500", "mml_500",
        "cpg_density_500", "tata_box_score", "mav",
    ]].rename(columns={"mav": "actual_mav"}).copy()
    preds_df["predicted_mav_rf"] = rf_pred
    preds_df["predicted_mav_hgb"] = hgb_pred
    preds_df["var_prob_rf"] = var_prob_all
    preds_df["predicted_regime"] = np.where(var_prob_all >= 0.5, "Variable", "Stable")
    preds_df.to_csv(os.path.join(RES_DIR, "06_unseen_test_predictions.csv"), index=False)

    joblib.dump(
        {
            "rf_regressor": best_rf_reg,
            "hgb_regressor": best_hgb_reg,
            "rf_classifier": best_rf_cls,
            "selected_features": selected_features,
            "q25_train": q25_train,
            "med_train": med_train,
            "q75_train": q75_train,
            "p01_train": p01_train,
            "p99_train": p99_train,
        },
        os.path.join(RES_DIR, "models_v2.joblib"),
    )

    # =========================================================================
    # PUBLICATION-CLEAN FIGURES (fig4, fig5, fig6)
    # =========================================================================
    # --- Fig 4: Regression Benchmark & 4-Way Ablation (zero overlap!) ---
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2))

    plot_reg = reg_df[reg_df["Model"] != "Dummy Baseline (Mean)"].copy()
    sns.barplot(
        data=plot_reg, x="Model", y="Pearson_r", hue="Model", legend=False,
        palette=["#7F8C8D", "#0F766E", "#E67E22"], ax=axes[0],
    )
    max_r_left = float(plot_reg["Pearson_r"].max())
    axes[0].set_ylim(0, max_r_left * 1.24)
    axes[0].set_title("Model Benchmark on Held-Out 20% Test Genes", pad=12)
    axes[0].set_ylabel("Test Pearson Correlation (r)")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=10)
    for bar, val in zip(axes[0].patches, plot_reg["Pearson_r"]):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + max_r_left * 0.03, f"{val:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    plot_ab = ab_df[ab_df["Feature_Set"].str.startswith(("1.", "2.", "3.", "4."))].copy()
    sns.barplot(
        data=plot_ab, y="Feature_Set", x="Pearson_r", hue="Feature_Set", legend=False,
        palette="viridis", ax=axes[1],
    )
    max_r_right = float(plot_ab["Pearson_r"].max())
    axes[1].set_xlim(0, max_r_right * 1.24)
    axes[1].set_title("4-Way Feature Ablation (Random Forest, 500 Trees)", pad=12)
    axes[1].set_xlabel("Test Pearson Correlation (r)")
    axes[1].set_ylabel("")
    for bar, val in zip(axes[1].patches, plot_ab["Pearson_r"]):
        axes[1].text(val + max_r_right * 0.025, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(RES_DIR, "fig4_regression_benchmark_and_ablation.png"), dpi=180, bbox_inches="tight")
    plt.close()

    # --- Fig 5: Top 15 Permutation Importance with ±1 SD Error Bars ---
    top15 = imp_df.head(15).copy()
    cat_palette = {
        "NME (Entropy)": "#D95F02",
        "MML (Mean Meth)": "#7570B3",
        "CpG / Sequence": "#1B9E77",
        "TF Motif": "#E7298A",
    }
    colors = [cat_palette[c] for c in top15["Category"]]
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    y_pos = np.arange(len(top15))
    ax.barh(
        y_pos, top15["Perm_Importance_Mean"], xerr=top15["Perm_Importance_Std"],
        color=colors, ecolor="#334155", error_kw={"elinewidth": 1.1}, capsize=3, alpha=0.92,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top15["Feature"])
    ax.invert_yaxis()
    ax.axvline(0.0, color="black", lw=0.9)
    ax.set_title("Top 15 Predictive Features (Held-Out Test Permutation Importance ± 1 SD)", pad=10)
    ax.set_xlabel("Mean Decrease in Test R² When Feature is Shuffled")
    handles = [plt.Rectangle((0, 0), 1, 1, color=col, label=cat) for cat, col in cat_palette.items()]
    ax.legend(handles=handles, title="Feature Group", loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(RES_DIR, "fig5_permutation_importance_with_errbars.png"), dpi=180, bbox_inches="tight")
    plt.close()

    # --- Fig 6: Test Diagnostics (Predicted Quartiles vs Actual MAV + ROC + Confusion Matrix) ---
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))

    preds_df["pred_q"] = pd.qcut(preds_df["predicted_mav_rf"], q=4, labels=["Q1\n(Low Pred)", "Q2", "Q3", "Q4\n(High Pred)"])
    q1_act = preds_df.loc[preds_df["pred_q"] == "Q1\n(Low Pred)", "actual_mav"]
    q4_act = preds_df.loc[preds_df["pred_q"] == "Q4\n(High Pred)", "actual_mav"]
    _, p_pred_q = mannwhitneyu(q4_act, q1_act, alternative="greater")

    sns.pointplot(data=preds_df, x="pred_q", y="actual_mav", ax=axes[0], color="#0F766E", capsize=0.14)
    axes[0].axhline(0.0, color="#64748B", lw=1.0, linestyle="--")
    axes[0].set_title(f"Unseen Test: Actual MAV by Predicted Quartile\nQ4 > Q1 Mann-Whitney p = {p_pred_q:.2e}")
    axes[0].set_xlabel("Model Predicted Variability Quartile")
    axes[0].set_ylabel("Actual scRNA-seq MAV ± 95% CI")

    for name, (fpr, tpr, auc_val) in roc_curves.items():
        if name == "Dummy Baseline (Most Freq)":
            continue
        lw = 2.4 if "Random Forest" in name else 1.6
        axes[1].plot(fpr, tpr, lw=lw, label=f"{name} (AUC = {auc_val:.3f})")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1.0, label="Random Chance (AUC = 0.500)")
    axes[1].set_title("Q4 (Variable) vs. Q1 (Stable) ROC Curve")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(loc="lower right", fontsize=8.5)

    sns.heatmap(
        rf_cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[2],
        xticklabels=["Pred Stable", "Pred Variable"],
        yticklabels=["Actual Stable (Q1)", "Actual Variable (Q4)"],
    )
    rf_acc = cls_df.loc[cls_df["Model"] == "Random Forest Classifier", "Accuracy"].iloc[0]
    axes[2].set_title(f"RF Confusion Matrix (Unseen Extremes)\nAccuracy = {rf_acc*100:.1f}%")
    axes[2].set_xlabel("Predicted Label")
    axes[2].set_ylabel("True Label")

    plt.tight_layout()
    plt.savefig(os.path.join(RES_DIR, "fig6_test_diagnostics_and_roc.png"), dpi=180, bbox_inches="tight")
    plt.close()

    # --- Fig 7: Validation (5-Fold CV) vs. Unseen Test Accuracy & ROC-AUC across 3 Algorithms ---
    plot_cls = cls_df[cls_df["Model"] != "Dummy Baseline (Most Freq)"].copy().reset_index(drop=True)
    short_names = [
        m.replace(" Classifier", "") for m in plot_cls["Model"]
    ]
    x = np.arange(len(short_names))
    width = 0.34

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2))

    # Left Panel: Validation vs. Test Accuracy (%)
    cv_acc_pct = plot_cls["CV_Accuracy"].to_numpy() * 100.0
    cv_acc_std_pct = plot_cls["CV_Accuracy_Std"].to_numpy() * 100.0
    te_acc_pct = plot_cls["Test_Accuracy"].to_numpy() * 100.0
    dum_acc_pct = float(cls_df.loc[cls_df["Model"] == "Dummy Baseline (Most Freq)", "Test_Accuracy"].iloc[0]) * 100.0

    b1 = axes[0].bar(
        x - width / 2, cv_acc_pct, width, yerr=cv_acc_std_pct, capsize=4,
        color="#3B82F6", edgecolor="#1E3A8A", linewidth=0.8, error_kw={"elinewidth": 1.1, "ecolor": "#1E293B"},
        label="Validation Accuracy (5-Fold CV ± 1 SD)",
    )
    b2 = axes[0].bar(
        x + width / 2, te_acc_pct, width,
        color="#0F766E", edgecolor="#115E59", linewidth=0.8,
        label="Unseen Test Accuracy (20% Holdout)",
    )
    axes[0].axhline(dum_acc_pct, color="#DC2626", linestyle="--", lw=1.2, label=f"Dummy Baseline ({dum_acc_pct:.1f}%)")
    axes[0].set_ylim(40, 78)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_names, fontsize=10)
    axes[0].set_ylabel("Classification Accuracy (%)", fontsize=10.5)
    axes[0].set_title("Validation vs. Unseen Test Accuracy (3 Algorithms)", pad=12, fontweight="bold")
    axes[0].legend(loc="upper left", fontsize=8.8, frameon=True)
    axes[0].grid(axis="y", alpha=0.3)
    for bar, val, err in zip(b1, cv_acc_pct, cv_acc_std_pct):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + err + 0.9, f"{val:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#1E3A8A")
    for bar, val in zip(b2, te_acc_pct):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.9, f"{val:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#0F766E")

    # Right Panel: Validation vs. Test ROC-AUC
    cv_auc_vals = plot_cls["CV_ROC_AUC"].to_numpy()
    cv_auc_stds = plot_cls["CV_ROC_AUC_Std"].to_numpy()
    te_auc_vals = plot_cls["Test_ROC_AUC"].to_numpy()

    b3 = axes[1].bar(
        x - width / 2, cv_auc_vals, width, yerr=cv_auc_stds, capsize=4,
        color="#6366F1", edgecolor="#312E81", linewidth=0.8, error_kw={"elinewidth": 1.1, "ecolor": "#1E293B"},
        label="Validation ROC-AUC (5-Fold CV ± 1 SD)",
    )
    b4 = axes[1].bar(
        x + width / 2, te_auc_vals, width,
        color="#D97706", edgecolor="#92400E", linewidth=0.8,
        label="Unseen Test ROC-AUC (20% Holdout)",
    )
    axes[1].axhline(0.50, color="#DC2626", linestyle="--", lw=1.2, label="Random Chance (AUC = 0.500)")
    axes[1].set_ylim(0.45, 0.82)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_names, fontsize=10)
    axes[1].set_ylabel("ROC-AUC Score", fontsize=10.5)
    axes[1].set_title("Validation vs. Unseen Test ROC-AUC (3 Algorithms)", pad=12, fontweight="bold")
    axes[1].legend(loc="upper left", fontsize=8.8, frameon=True)
    axes[1].grid(axis="y", alpha=0.3)
    for bar, val, err in zip(b3, cv_auc_vals, cv_auc_stds):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + err + 0.008, f"{val:.3f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#312E81")
    for bar, val in zip(b4, te_auc_vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.008, f"{val:.3f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#92400E")

    plt.tight_layout()
    plt.savefig(os.path.join(RES_DIR, "fig7_validation_vs_test_accuracy.png"), dpi=180, bbox_inches="tight")
    plt.close()

    print(f"\nAll 6 CSV tables, 7 figures, and models_v2.joblib saved inside '{RES_DIR}'!")


if __name__ == "__main__":
    main()
