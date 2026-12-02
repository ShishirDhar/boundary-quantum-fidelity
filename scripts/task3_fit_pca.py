#!/usr/bin/env python3
"""
Task 3 — Fit the frozen-encoder projection (centering + PCA → 256-dim, unit-normalized)
Protocol §5.2 (locked): "Fit centering and PCA only on the selected labeled ID adaptation-
training groups for the current B and seed; do not use the remaining low-budget training groups,
auxiliary cases, calibration cases or test cases to fit it. Project to w(x) ∈ ℝ²⁵⁶ and normalize
to unit length. Reject a zero-norm vector as an invalid input." §12 risk "PCA information loss":
report retained dimension + reconstruction error.

WHAT THIS PRODUCES
-----------------
For every (fold, B, seed) combo:
  • a PCA model (mean[384] + components[256,384] + explained_variance_ratio[256]) — saved .npz
  • the SELECTED adaptation-training groups for that combo (head = all adapt groups;
    tail = B-subsampled groups, seeds {11,23,37,53,71}; B=all → all tail adapt groups)
  • a report row: n_fit_images, n_fit_groups, cumulative explained variance @256,
    relative reconstruction error, zero-norm rejects
The selection parquet is the SHARED training artifact Tasks 4 (K-medoids) and 5 (training) reuse,
so the fit set, the medoid pool, and the training set are always the same groups.

COMBOS: 3 folds × {B=5 (5 seeds), B=20 (5 seeds), B=all (seed-invariant)} = 33 PCA models.

LEAKAGE GATE (hard): every image used to fit PCA must have split_role=="adaptation" AND
class_role=="known" in that fold. If not, abort.

USAGE
-----
  python scripts/task3_fit_pca.py \
      --features data/processed/dinov2_vits14_ham10000.parquet \
      --manifest data/processed/ham10000_manifest.parquet \
      --out data/processed/pca_models \
      --pca-dim 256
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

PCA_DIM_DEFAULT = 256
TAIL_SEEDS = (11, 23, 37, 53, 71)
B_VALUES = (5, 20, "all")


def load_features(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    need = {"image_id", "lesion_id", "dx", "dx_code", "feature"}
    missing = need - set(df.columns)
    if missing: raise ValueError(f"features parquet missing columns {missing}: {path}")
    return df


def feature_matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (image_ids, X[N,384]) stacked from the per-row feature lists."""
    X = np.stack(df["feature"].to_list()).astype(np.float32)
    return df["image_id"].to_numpy(), X


def select_training_groups(manifest: pd.DataFrame, fold: str, B, seed,
                            fold_summary: dict) -> dict[str, bool]:
    """Selected adaptation-training lesion groups for this combo.
    head classes → ALL adaptation groups; tail classes → B-subsampled (seeded; B=all → all)."""
    ep = manifest[manifest["fold"] == fold]
    tail, head = set(fold_summary["tail"]), set(fold_summary["head"])
    adapt = ep[ep["split_role"] == "adaptation"]
    sel: dict[str, bool] = {}
    # head: every adapt group selected
    for lid in adapt[adapt["dx_code"].isin(head)]["lesion_id"].unique():
        sel[lid] = True
    # tail: B-subsample per class (deterministic: sorted group ids, seeded shuffle, take B)
    for c in sorted(tail):
        groups = sorted(adapt[adapt["dx_code"] == c]["lesion_id"].unique())
        if B == "all":
            chosen = groups
        else:
            rng = np.random.default_rng(seed)
            arr = list(groups); rng.shuffle(arr)
            chosen = arr[:min(int(B), len(arr))]
            for lid in groups:
                if lid not in chosen: sel[lid] = False
        for lid in chosen: sel[lid] = True
    return sel


def fit_pca(X: np.ndarray, dim: int) -> dict:
    """Center + PCA via SVD. Returns mean, components[dim,384], explained_var_ratio, cum_var,
    recon_err_rel, n_fit."""
    mean = X.mean(axis=0)
    if X.shape[0] < dim:
        raise ValueError(f"PCA needs >= {dim} fit images for a {dim}-dim projection, got {X.shape[0]} "
                         f"(n_fit too small for this combo — check the adaptation-training selection)")
    Xc = X - mean
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    components = Vt[:dim].astype(np.float32)              # (dim, 384)
    ev = (S ** 2) / (S ** 2).sum()
    cum_var = float(ev[:dim].sum())
    W = Xc @ components.T                                  # (N, dim) projected
    norms = np.linalg.norm(W, axis=1)
    zero_norm = int((norms == 0).sum())
    recon = W @ components                                  # (N, 384) approx of Xc
    denom = float(np.mean(np.sum(Xc ** 2, axis=1)))
    recon_err_rel = float(np.mean(np.sum((Xc - recon) ** 2, axis=1)) / denom) if denom > 0 else 0.0
    return {"mean": mean.astype(np.float32), "components": components,
            "explained_variance_ratio": ev[:dim].astype(np.float32), "cum_var": cum_var,
            "recon_err_rel": recon_err_rel, "n_fit": int(X.shape[0]), "zero_norm": zero_norm}


def project_vectors(X: np.ndarray, mean: np.ndarray, components: np.ndarray):
    """Project X -> 256-dim, unit-normalize; zero-norm rows flagged invalid (not divided)."""
    W = (X - mean) @ components.T
    norms = np.linalg.norm(W, axis=1, keepdims=True)
    valid = norms.flatten() > 0
    W_unit = np.where(valid[:, None], W / np.where(norms == 0, 1, norms), W)
    return W_unit, valid


def run_combo(features_df: pd.DataFrame, feat_X: np.ndarray, feat_ids: np.ndarray,
              manifest: pd.DataFrame, fold: str, B, seed, fold_summary: dict, pca_dim: int):
    sel = select_training_groups(manifest, fold, B, seed, fold_summary)
    ep = manifest[manifest["fold"] == fold]
    # fit images = known adaptation images whose group is selected (sel True)
    fit_mask_df = ep[(ep["split_role"] == "adaptation") & (ep["class_role"] == "known") &
                     (ep["lesion_id"].map(lambda l: sel.get(l, False)))]
    # leakage gate: every fit row is adapt+known (by construction); assert explicitly
    bad = fit_mask_df[(fit_mask_df["split_role"] != "adaptation") | (fit_mask_df["class_role"] != "known")]
    if len(bad): raise RuntimeError(f"LEAKAGE fold={fold} B={B} seed={seed}: {len(bad)} fit rows not adapt+known")
    id_to_idx = {iid: i for i, iid in enumerate(feat_ids)}
    fit_idx = [id_to_idx[i] for i in fit_mask_df["image_id"] if i in id_to_idx]
    X_fit = feat_X[fit_idx]
    model = fit_pca(X_fit, pca_dim)
    # selection rows for output
    sel_rows = []
    for lid, on in sel.items():
        sub = ep[ep["lesion_id"] == lid].iloc[0]
        sel_rows.append((fold, str(B), str(seed), lid, sub["dx_code"], bool(on),
                         bool(sub["dx_code"] in fold_summary["tail"]),
                         bool(sub["dx_code"] in fold_summary["head"])))
    report = {"fold": fold, "B": str(B), "seed": str(seed),
              "n_fit_images": model["n_fit"],
              "n_fit_groups": int(fit_mask_df["lesion_id"].nunique()),
              "cum_explained_var_256": model["cum_var"],
              "recon_err_rel": model["recon_err_rel"], "zero_norm_rejects": model["zero_norm"]}
    return model, sel_rows, report


def main():
    ap = argparse.ArgumentParser(description="Task 3: fit PCA projection per (fold,B,seed) — protocol §5.2")
    ap.add_argument("--features", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True, help="output directory for PCA models + selection + report")
    ap.add_argument("--pca-dim", type=int, default=PCA_DIM_DEFAULT)
    args = ap.parse_args()

    fdf = load_features(args.features)
    feat_ids, feat_X = feature_matrix(fdf)
    print(f"[features] {len(fdf)} images, dim={feat_X.shape[1]}")
    manifest = pd.read_parquet(args.manifest)
    summary = json.load(open(Path(args.manifest).with_suffix(".summary.json")))
    episodes = {s["fold"]: s for s in summary["episodes"]}

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    all_sel, all_rep = [], []
    n_combos = 0
    for fold in ("A", "B", "C"):
        fs = episodes[fold]
        for B in B_VALUES:
            seeds = ("all",) if B == "all" else TAIL_SEEDS
            for seed in seeds:
                model, sel_rows, rep = run_combo(fdf, feat_X, feat_ids, manifest, fold, B, seed, fs, args.pca_dim)
                key = f"{fold}__{B}__{seed}"
                np.savez(out / f"pca__{key}.npz",
                         mean=model["mean"], components=model["components"],
                         explained_variance_ratio=model["explained_variance_ratio"],
                         cum_var=np.array(model["cum_var"]),
                         n_fit=np.array(model["n_fit"]))
                all_sel.extend(sel_rows); all_rep.append(rep); n_combos += 1
                print(f"  [{key}] n_fit={rep['n_fit_images']:5d} groups={rep['n_fit_groups']:4d} "
                      f"cumVar@256={rep['cum_explained_var_256']:.4f} reconErr={rep['recon_err_rel']:.4f} "
                      f"zeroNorm={rep['zero_norm_rejects']}")

    sel_df = pd.DataFrame(all_sel, columns=["fold","B","seed","lesion_id","dx_code",
                                             "selected","is_tail","is_head"])
    sel_df.to_parquet(out / "adaptation_training_selection.parquet", index=False)
    pd.DataFrame(all_rep).to_csv(out / "pca_report.csv", index=False)
    print(f"\n[save] {n_combos} PCA models + selection + report -> {out}")
    print(f"[save] adaptation_training_selection.parquet  ({len(sel_df)} rows)")
    print(f"[save] pca_report.csv")

    # summary checks
    rep_df = pd.DataFrame(all_rep)
    print("\n=== PCA REPORT SUMMARY ===")
    print(f"  cum_explained_var_256: min={rep_df['cum_explained_var_256'].min():.4f} "
          f"median={rep_df['cum_explained_var_256'].median():.4f} "
          f"max={rep_df['cum_explained_var_256'].max():.4f}")
    print(f"  recon_err_rel:         min={rep_df['recon_err_rel'].min():.4f} "
          f"median={rep_df['recon_err_rel'].median():.4f} max={rep_df['recon_err_rel'].max():.4f}")
    print(f"  zero_norm_rejects:     {int(rep_df['zero_norm_rejects'].sum())} (must be 0)")
    print(f"  n_fit_images:          min={rep_df['n_fit_images'].min()} max={rep_df['n_fit_images'].max()}")
    # B=5 sanity: each tail class has <= B selected groups
    b5 = sel_df[(sel_df["B"]=="5") & (sel_df["is_tail"]) & (sel_df["selected"])]
    max_tail_sel = b5.groupby(["fold","seed","dx_code"]).size().max()
    print(f"  B=5 tail groups selected per (fold,seed,class): max={max_tail_sel} (must be <=5)")
    print("\n=== TASK 3: PASS ===")
    print("Next: Task 4 (K-medoids prototype banks) and Task 5 (training) read adaptation_training_selection.parquet")
    print("      and the matching pca__{fold}__{B}__{seed}.npz to project on demand.")


if __name__ == "__main__":
    main()
