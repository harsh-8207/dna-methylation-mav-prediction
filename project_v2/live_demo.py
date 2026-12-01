import argparse
import os
import time
import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, r2_score, roc_auc_score, root_mean_squared_error

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MASTER_PATH = os.path.join(BASE_DIR, "data", "master_dataset_v2.csv")
MODELS_PATH = os.path.join(BASE_DIR, "results", "models_v2.joblib")


def load_artifacts():
    if not os.path.exists(MASTER_PATH) or not os.path.exists(MODELS_PATH):
        raise FileNotFoundError("Missing master_dataset_v2.csv or models_v2.joblib. Run src/05_train_and_analyze.py first.")
    df = pd.read_csv(MASTER_PATH)
    bundle = joblib.load(MODELS_PATH)
    return df, bundle


def classify_mav_level(val, q25, q75):
    if val >= q75:
        return "HIGH"
    if val <= q25:
        return "LOW"
    return "MOD"


def predict_rows(sub_df, bundle):
    """Run live inference on saved Random Forest Regressor & Classifier."""
    feats = bundle["selected_features"]
    X = sub_df[feats]
    pred_mav = bundle["rf_regressor"].predict(X)
    var_prob = bundle["rf_classifier"].predict_proba(X)[:, 1]
    q25, q75 = bundle["q25_train"], bundle["q75_train"]

    out = sub_df[["gene_name", "gene_id", "split", "nme_500", "mml_500", "cpg_density_500", "mav"]].copy()
    out = out.rename(columns={"mav": "actual_mav"})
    out["pred_mav"] = pred_mav
    out["var_prob_pct"] = var_prob * 100.0
    out["pred_regime"] = np.where(var_prob >= 0.5, "Variable", "Stable")
    out["pred_level"] = [classify_mav_level(v, q25, q75) for v in pred_mav]
    out["actual_level"] = [classify_mav_level(v, q25, q75) for v in out["actual_mav"]]
    return out


def print_gene_table(res_df, title):
    print("\n" + "=" * 106)
    print(f" {title}")
    print("=" * 106)
    header = (
        f"{'Gene':10s} | {'Split':11s} | {'NME_500':>7s} | {'MML_500':>7s} | {'CpG_Den':>7s} | "
        f"{'Vary? (Prob)':>15s} | {'Pred_MAV':>9s} | {'Actual_MAV':>10s} | {'Actual_Regime':13s}"
    )
    print(header)
    print("-" * 106)
    for row in res_df.itertuples(index=False):
        vary_str = f"{row.pred_regime:8s} ({row.var_prob_pct:4.1f}%)"
        act_reg = "Variable (High)" if row.actual_level == "HIGH" else ("Stable (Low)" if row.actual_level == "LOW" else "Moderate")
        print(
            f"{str(row.gene_name)[:10]:10s} | {row.split:11s} | {row.nme_500:7.3f} | {row.mml_500:7.3f} | "
            f"{row.cpg_density_500:7.3f} | {vary_str:15s} | {row.pred_mav:+9.4f} | {row.actual_mav:+10.4f} | {act_reg:13s}"
        )
    print("=" * 106)


def main():
    parser = argparse.ArgumentParser(description="Live Testing Tool for Genomics ML Project v2.0")
    parser.add_argument("--random", type=int, default=0, help="Predict N randomly sampled UNSEEN TEST genes live")
    parser.add_argument("--seed", type=int, default=None, help="Optional random seed for --random")
    parser.add_argument("--genes", nargs="+", default=None, help="Specific gene symbols (e.g., CD79A GZMH COPE)")
    parser.add_argument("--evaluate-all", action="store_true", help="Re-evaluate entire 20%% unseen test set live")
    args = parser.parse_args()

    t0 = time.time()
    df, bundle = load_artifacts()

    if args.genes:
        wanted = [g.upper() for g in args.genes]
        sub = df[df["gene_name"].str.upper().isin(wanted)].copy()
        missing = sorted(set(wanted) - set(sub["gene_name"].str.upper()))
        if sub.empty:
            print(f"None of the requested genes were found in master_dataset_v2.csv: {missing}")
            return
        res = predict_rows(sub, bundle)
        print_gene_table(res, f"LIVE TEST FOR PROFESSOR-SELECTED GENES (Runtime: {time.time() - t0:.2f}s)")
        if missing:
            print(f"Note: Not present in filtered expressed protein-coding dataset: {missing}")
        return

    if args.evaluate_all:
        test_df = df[df["split"] == "UNSEEN_TEST"].copy()
        res = predict_rows(test_df, bundle)
        r, p_r = pearsonr(res["actual_mav"], res["pred_mav"])
        rho, p_rho = spearmanr(res["actual_mav"], res["pred_mav"])
        r2 = r2_score(res["actual_mav"], res["pred_mav"])
        rmse = root_mean_squared_error(res["actual_mav"], res["pred_mav"])

        q25, q75 = bundle["q25_train"], bundle["q75_train"]
        ext = res[(res["actual_mav"] <= q25) | (res["actual_mav"] >= q75)].copy()
        y_ext = (ext["actual_mav"] >= q75).astype(int)
        auc = roc_auc_score(y_ext, ext["var_prob_pct"] / 100.0)
        acc = accuracy_score(y_ext, (ext["var_prob_pct"] >= 50.0).astype(int))

        print("\n" + "=" * 68)
        print(f" LIVE FULL 20% UNSEEN TEST SET EVALUATION (n = {len(res):,} genes)")
        print("=" * 68)
        print(f"  Regression  -> Pearson r = {r:+.4f} (p = {p_r:.2e}) | Spearman rho = {rho:+.4f}")
        print(f"  Regression  -> Test R2   = {r2:+.4f} | RMSE = {rmse:.5f}")
        print(f"  Q4 vs Q1    -> ROC-AUC   = {auc:.4f} | Accuracy = {acc*100:.2f}% (n = {len(ext):,} extremes)")
        print(f"  Completed live inference in {time.time() - t0:.2f}s")
        print("=" * 68)
        return

    n_rand = args.random if args.random > 0 else 10
    unseen = df[df["split"] == "UNSEEN_TEST"]
    sample = unseen.sample(n=min(n_rand, len(unseen)), random_state=args.seed)
    res = predict_rows(sample, bundle)
    print_gene_table(res, f"LIVE RANDOM DRAW: {len(res)} UNSEEN TEST GENES (Runtime: {time.time() - t0:.2f}s)")


if __name__ == "__main__":
    main()
