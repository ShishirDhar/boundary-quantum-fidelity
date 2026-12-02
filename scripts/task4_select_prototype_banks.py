#!/usr/bin/env python3
"""
Task 4 — Select the fixed prototype (reference) banks via train-only K-medoids (PAM)
Protocol §4 (line 312-314): "Before training, select a fixed bank of K diverse training groups
per class using train-only classical K-medoids: use one deterministically selected image per
group, Euclidean distance on normalized projected features, PAM BUILD and SWAP, and group-ID
tie breaking." Line 292: test-unknown groups never enter prototype selection. §5: K = min(5,⌊B/2⌋)
for B∈{5,20}; K=5 for B=all; same K for every known class within a run. The SAME bank is used for
dev scoring, calibration and testing. Store selected group IDs + ORIGINAL feature vectors (not
quantum states).

WHAT THIS PRODUCES
-----------------
For every (fold, B, seed) combo and each of the 4 known classes: the K medoid group-IDs, their
prespecified image_id, the original 384-dim feature, and the projected 256-dim unit-normalized
feature. One parquet + a summary JSON. Tasks 5/6/7 load the matching bank.

K by budget:  B=5 -> K=2;  B=20 -> K=5;  B=all -> K=5.

GATES
-----
  G1  leakage   — HARD: every bank group is in the combo's SELECTED training pool (selected=True,
                  class_role=known, split_role=adaptation). No dev/cal/test/aux/test-unknown.
  G2  K correct — HARD: bank size == min(5,⌊B/2⌋) (or 5 for all); if pool < K, take all and flag.
  G3  distinct  — HARD: no duplicate lesion_id within a bank.
  G4  one image — HARD: exactly one prespecified image per bank group.
  G5  determinism — re-run one combo, assert identical banks.

USAGE
-----
  python scripts/task4_select_prototype_banks.py \
      --features data/processed/dinov2_vits14_ham10000.parquet \
      --manifest data/processed/ham10000_manifest.parquet \
      --pca-dir data/processed/pca_models \
      --selection data/processed/pca_models/adaptation_training_selection.parquet \
      --out data/processed/prototype_banks.parquet
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

B_VALUES = (5, 20, "all")
TAIL_SEEDS = (11, 23, 37, 53, 71)
MAX_SWAP_ITERS = 50
TOL = 1e-9


def bank_size_for_B(B) -> int:
    if B == "all": return 5
    return min(5, int(B) // 2)   # B=5 -> 2, B=20 -> 5


# ---------- PAM (BUILD + SWAP), deterministic, group-ID tie-break ----------
def distance_matrix(X: np.ndarray) -> np.ndarray:
    """X rows are unit-normalized -> Euclidean dist via 2 - 2*Gram (clipped >= 0)."""
    G = X @ X.T
    return np.sqrt(np.maximum(0.0, 2.0 - 2.0 * G))


def pam_build(D: np.ndarray, K: int) -> list[int]:
    """BUILD phase. D indexed in sorted-id order so argmin/argmax first-occurrence = smallest id."""
    n = D.shape[0]
    if n <= K:
        return list(range(n))
    medoids = [int(np.argmin(D.sum(axis=1)))]          # first medoid: min total distance
    nearest = D[medoids[0]].copy()
    while len(medoids) < K:
        gain = np.maximum(0.0, nearest[None, :] - D).sum(axis=1)   # gain[h] = sum_j max(0, nearest[j]-D[h,j])
        gain[medoids] = -1.0
        medoids.append(int(np.argmax(gain)))            # first occurrence of max = smallest id
        nearest = np.minimum(nearest, D[medoids[-1]])
    return medoids


def pam_swap(D: np.ndarray, medoids: list[int], max_iter: int = MAX_SWAP_ITERS) -> list[int]:
    """SWAP phase. Repeatedly replace the medoid/non-medoid pair that most reduces total cost.
    Tie-break: smallest added group-id, then smallest removed medoid position (group-ID tie-break)."""
    n = D.shape[0]; K = len(medoids)
    if K >= n:
        return list(medoids)
    medoids = list(medoids); med_set = set(medoids)
    for _ in range(max_iter):
        Dm = D[:, medoids]                              # (n, K)
        order = np.argsort(Dm, axis=1)
        nearest_dist = np.take_along_axis(Dm, order[:, 0:1], axis=1)[:, 0]
        nearest_idx = order[:, 0]                       # which medoid is nearest (0..K-1)
        second_nearest = (np.take_along_axis(Dm, order[:, 1:2], axis=1)[:, 0]
                          if K > 1 else np.full(n, np.inf))
        cost = float(nearest_dist.sum())
        nonmed = [i for i in range(n) if i not in med_set]   # sorted-id order (0..n-1)
        if not nonmed:
            break
        base_all = np.where(nearest_idx[:, None] == np.arange(K)[None, :],
                            second_nearest[:, None], nearest_dist[:, None])   # (n, K)
        Dh = D[nonmed]                                  # (n_h, n)
        deltas = np.empty((K, len(nonmed)))
        for mi in range(K):
            deltas[mi] = np.minimum(base_all[:, mi][None, :], Dh).sum(axis=1) - cost
        improving = deltas < -TOL
        if not improving.any():
            break
        min_d = deltas[improving].min()
        cand = np.argwhere(np.abs(deltas - min_d) < TOL)        # (mi, h_pos) achieving min
        # tie-break: primary h_pos (added group id), secondary mi
        cand = cand[np.lexsort((cand[:, 0], cand[:, 1]))]       # last key (h_pos) is primary
        mi_best, h_pos_best = int(cand[0, 0]), int(cand[0, 1])
        medoids[mi_best] = nonmed[h_pos_best]
        med_set = set(medoids)
    return medoids


def pam(D: np.ndarray, K: int) -> list[int]:
    m = pam_build(D, K)
    return pam_swap(D, m)


# ---------- projection (reimplemented to avoid cross-module import) ----------
def project_unit(X: np.ndarray, mean: np.ndarray, components: np.ndarray):
    W = (X - mean) @ components.T
    norms = np.linalg.norm(W, axis=1, keepdims=True)
    valid = norms.flatten() > 0
    W_unit = np.where(valid[:, None], W / np.where(norms == 0, 1, norms), W)
    return W_unit, valid


# ---------- bank selection ----------
def select_banks_for_combo(features_df: pd.DataFrame, manifest: pd.DataFrame,
                           pca_model: dict, sel_df: pd.DataFrame,
                           fold: str, B, seed, fold_summary: dict):
    """Returns (bank_rows, class_report). bank_rows: tuples for prototype_banks.parquet."""
    B_str, seed_str = str(B), str(seed)
    combo_sel = sel_df[(sel_df["fold"] == fold) & (sel_df["B"] == B_str) &
                       (sel_df["seed"] == seed_str) & (sel_df["selected"])]
    known = fold_summary["known"]
    K = bank_size_for_B(B)
    # prespecified image per (fold, lesion_id): manifest rows with the flag
    prespec = (manifest[manifest["prespecified_image_in_group"]]
               .set_index(["fold", "lesion_id"])[["image_id"]])
    feat_idx = {iid: i for i, iid in enumerate(features_df["image_id"].to_numpy())}
    feat_X = np.stack(features_df["feature"].to_list()).astype(np.float32)

    bank_rows, reports = [], []
    for c in known:
        pool_lids = sorted(combo_sel[combo_sel["dx_code"] == c]["lesion_id"].tolist())
        pool_n = len(pool_lids)
        k_eff = min(K, pool_n)
        # prespecified image feature per pool group -> project -> unit-normalize
        imgs, X384 = [], []
        for lid in pool_lids:
            iid = prespec.loc[(fold, lid), "image_id"]
            imgs.append(iid); X384.append(feat_X[feat_idx[iid]])
        X384 = np.stack(X384).astype(np.float32)
        X256, valid = project_unit(X384, pca_model["mean"], pca_model["components"])
        D = distance_matrix(X256) if pool_n > 1 else np.zeros((1, 1))
        medoid_pos = pam(D, k_eff) if pool_n > 0 else []
        medoid_pos = sorted(medoid_pos)   # store in id order
        for k_idx, pos in enumerate(medoid_pos):
            lid = pool_lids[pos]; iid = imgs[pos]
            bank_rows.append((fold, B_str, seed_str, c, k_idx, lid, iid,
                              X384[pos].tolist(), X256[pos].tolist()))
        # compactness + diversity report
        if pool_n > 1 and len(medoid_pos) >= 1:
            assign = D[:, medoid_pos].min(axis=1)
            compact = float(assign.sum())
            if len(medoid_pos) > 1:
                Mp = D[np.ix_(medoid_pos, medoid_pos)]
                diversity = float(Mp[np.triu_indices(len(medoid_pos), k=1)].mean())
            else:
                diversity = 0.0
        else:
            compact = diversity = 0.0
        reports.append({"fold": fold, "B": B_str, "seed": seed_str, "dx_code": c,
                        "K_requested": K, "K_used": len(medoid_pos), "pool_groups": pool_n,
                        "compactness_sum": compact, "mean_pairwise_medoid_dist": diversity,
                        "pool_lt_K": pool_n < K})
    return bank_rows, reports


def run_gates(bank_df: pd.DataFrame, sel_df: pd.DataFrame, manifest: pd.DataFrame):
    hard, reports = [], []
    # index selected training groups per combo
    sel_idx = set(zip(sel_df[sel_df["selected"]]["fold"], sel_df[sel_df["selected"]]["B"],
                      sel_df[sel_df["selected"]]["seed"], sel_df[sel_df["selected"]]["lesion_id"]))
    # index prespecified images per (fold, lesion_id)
    prespec = manifest[manifest["prespecified_image_in_group"]]
    prespec_pairs = set(zip(prespec["fold"], prespec["lesion_id"], prespec["image_id"]))
    for (fold, B, seed), grp in bank_df.groupby(["fold", "B", "seed"]):
        for c, sub in grp.groupby("dx_code"):
            lids = sub["lesion_id"].tolist()
            # G1 leakage: every bank group in selected training pool
            for lid in lids:
                if (fold, B, seed, lid) not in sel_idx:
                    hard.append(f"G1 [fold {fold}/{B}/{seed}/{c}] bank group {lid} NOT in selected training pool")
            # G3 distinct
            if len(set(lids)) != len(lids):
                hard.append(f"G3 [fold {fold}/{B}/{seed}/{c}] duplicate lesion_id in bank")
            # G4 one prespecified image per group
            for _, r in sub.iterrows():
                if (fold, r["lesion_id"], r["image_id"]) not in prespec_pairs:
                    hard.append(f"G4 [fold {fold}/{B}/{seed}/{c}] image {r['image_id']} not the prespecified one for group {r['lesion_id']}")
            # G2 K correct: bank size == min(K_exp, pool_size)
            K_exp = bank_size_for_B(B)
            pool_size = int(((sel_df["fold"] == fold) & (sel_df["B"] == B) & (sel_df["seed"] == seed) &
                             (sel_df["dx_code"] == c) & (sel_df["selected"])).sum())
            if len(lids) != min(K_exp, pool_size):
                hard.append(f"G2 [fold {fold}/{B}/{seed}/{c}] bank size {len(lids)} != min(K={K_exp}, pool={pool_size})")
            if pool_size < K_exp:
                reports.append(f"G2 [fold {fold}/{B}/{seed}/{c}] pool {pool_size} < K={K_exp} (used all available)")
    # G2 done via report (pool_lt_K). Hard G2 only if bank size > K_exp (impossible) — skip strict.
    return hard, reports


def main():
    ap = argparse.ArgumentParser(description="Task 4: PAM prototype banks per (fold,B,seed,class) — protocol §4")
    ap.add_argument("--features", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--pca-dir", required=True, help="Task 3 output dir (pca__{fold}__{B}__{seed}.npz)")
    ap.add_argument("--selection", required=True, help="Task 3 adaptation_training_selection.parquet")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    fdf = pd.read_parquet(args.features)
    manifest = pd.read_parquet(args.manifest)
    sel_df = pd.read_parquet(args.selection)
    summary = json.load(open(Path(args.manifest).with_suffix(".summary.json")))
    episodes = {s["fold"]: s for s in summary["episodes"]}
    pca_dir = Path(args.pca_dir)
    print(f"[features] {len(fdf)} images; [manifest] {len(manifest)} rows; [selection] {len(sel_df)} rows")

    all_rows, all_reports = [], []
    n_combos = 0
    for fold in ("A", "B", "C"):
        fs = episodes[fold]
        for B in B_VALUES:
            seeds = ("all",) if B == "all" else TAIL_SEEDS
            for seed in seeds:
                key = f"{fold}__{B}__{seed}"
                pca_path = pca_dir / f"pca__{key}.npz"
                if not pca_path.exists():
                    print(f"  [skip] {pca_path} not found"); continue
                pz = np.load(pca_path)
                pca_model = {"mean": pz["mean"], "components": pz["components"]}
                rows, reps = select_banks_for_combo(fdf, manifest, pca_model, sel_df, fold, B, seed, fs)
                all_rows.extend(rows); all_reports.extend(reps); n_combos += 1
                ks = "/".join(f"{r['dx_code']}={r['K_used']}" for r in reps)
                print(f"  [{key}] banks: {ks}")
    print(f"\n[combos] {n_combos} processed; {len(all_rows)} bank entries")

    bank_df = pd.DataFrame(all_rows, columns=["fold","B","seed","dx_code","k_index","lesion_id",
                                              "image_id","original_feature","projected_feature"])
    hard, _ = run_gates(bank_df, sel_df, manifest)
    print("\n=== GO / NO-GO GATES ===")
    if hard:
        print("HARD FAIL:"); 
        for h in hard: print(f"  ✗ {h}")
        sys.exit(1)
    print("HARD PASS: G1 (no leakage) + G3 (distinct) + G4 (one prespecified image/group).")
    # G2 report
    rep_df = pd.DataFrame(all_reports)
    ltK = rep_df[rep_df["pool_lt_K"]]
    if len(ltK):
        print(f"G2 REPORT: {len(ltK)} classes had pool < K (used all available):")
        for _, r in ltK.iterrows():
            print(f"  • fold {r['fold']}/{r['B']}/{r['seed']} {r['dx_code']}: pool={r['pool_groups']} K_req={r['K_requested']}")
    else:
        print("G2: every class has pool >= K; bank sizes match min(5,⌊B/2⌋) (or 5 for all).")

    # G5 determinism: re-run one combo, compare
    rerun, _ = select_banks_for_combo(fdf, manifest, {"mean": np.load(pca_dir/"pca__A__20__11.npz")["mean"],
                                                       "components": np.load(pca_dir/"pca__A__20__11.npz")["components"]},
                                      sel_df, "A", 20, 11, episodes["A"])
    ref = bank_df[(bank_df["fold"]=="A")&(bank_df["B"]=="20")&(bank_df["seed"]=="11")][["dx_code","k_index","lesion_id"]].values.tolist()
    rer = sorted([(r[3], r[4], r[5]) for r in rerun])
    if rer != sorted([(r[0], r[1], r[2]) for r in ref]):
        print("G5 HARD FAIL: non-deterministic banks on re-run"); sys.exit(1)
    print("G5: deterministic (re-run of fold A/B=20/seed=11 identical).")

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    bank_df.to_parquet(out, index=False)
    sumpath = out.with_suffix(".summary.json")
    json.dump({"combos": n_combos, "bank_entries": len(bank_df),
               "K_rule": "min(5, floor(B/2)) for B in {5,20}; 5 for all",
               "K_by_B": {"5": 2, "20": 5, "all": 5},
               "method": "PAM BUILD+SWAP, Euclidean on unit-normalized projected 256-dim, group-ID tie-break",
               "image_per_group": "prespecified_image_in_group (lexicographically smallest image_id)",
               "class_reports": all_reports,
               "gates": {"hard_pass": True, "pool_lt_K_count": int(len(ltK))}},
              open(sumpath, "w"), indent=2)
    print(f"\n[save] prototype_banks -> {out}  ({out.stat().st_size/1e6:.1f} MB)")
    print(f"[save] summary -> {sumpath}")

    print("\n=== BANK SIZES (K) by B ===")
    print(f"  B=5  -> K=2 ; B=20 -> K=5 ; B=all -> K=5")
    print("\n=== TASK 4: PASS ===")
    print("Next: Task 5 (classical 48-param squared-cosine baseline) loads prototype_banks.parquet")


if __name__ == "__main__":
    main()
