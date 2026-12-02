#!/usr/bin/env python3
"""Task 6 — class-wise (Mondrian) conformal threshold layer.

For every (fold, B, seed, variant) combo trained in Task 5, fit a per-class score threshold θ_c on
the CALIBRATION split (the prespecified image of each calibration group — disjoint from
adaptation / dev / test), at miscoverage α = 0.10. At test time a point conforms to class c iff
S_c(x) ≥ θ_c; if no class conforms the point is VACUOUS (open-set rejection / "unknown").

Nonconformity (per class c):  a_c(x) = 1 - S_c(x),   S_c = Task-5 squared-cosine score ∈ [0,1].
Split-conformal quantile:     τ_c = ⌈(1-α)(n_c+1)⌉-th smallest of {a_c(x) : x cal, true label c}
                              (+∞ if that index exceeds n_c — every point then conforms to c).
Score threshold:              θ_c = 1 - τ_c   (test conforms to c ⇔ S_c(x) ≥ θ_c).

The scorer is REUSED EXACTLY from Task 5 (make_V, score_all, the (X-mean)@comps.T unit projection)
by importing task5_train_classical — so the scores being thresholded are identical to the scores
that were trained.

HARD GATES
  G1 leakage    — calibration lesion_ids disjoint from adaptation AND dev, per fold.
  G2 quantile   — τ_c is the ⌈(1-α)(n_c+1)⌉-th ORDER STATISTIC (not np.quantile); index capped at n_c.
  G3 coverage   — per-class empirical calibration coverage ≥ 1-α (construction sanity check).
  G4 validity   — θ_c finite-or-(-inf); n_c ≥ 1 for every known class; exactly C thresholds/combo.
  G5 score path — S computed via task5.score_all with the same PCA projection as Task 5.

Inputs
  --features data/processed/dinov2_vits14_ham10000.parquet
  --manifest  data/processed/ham10000_manifest.parquet   (+ sibling ham10000_manifest.summary.json)
  --pca-dir   data/processed/pca_models
  --banks     data/processed/prototype_banks.parquet
  --classical-models data/processed/classical_control/classical_models.npz
  --alpha 0.10   --out-dir data/processed/conformal
"""
from __future__ import annotations
import argparse, json, sys, time, importlib.util
from pathlib import Path
import numpy as np, pandas as pd

ALPHA_DEFAULT = 0.10
TAIL_SEEDS = (11, 23, 37, 53, 71)
VARIANTS = ("boundary", "no_margin")


def load_t5():
    for cand in [Path("scripts/task5_train_classical.py"), Path("download/task5_train_classical.py"),
                 Path("/home/z/my-project/scripts/task5_train_classical.py"),
                 Path("/home/z/my-project/download/task5_train_classical.py")]:
        if cand.exists():
            spec = importlib.util.spec_from_file_location("t5", cand)
            m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
    raise FileNotFoundError("task5_train_classical.py not found in scripts/ or download/")


def conformal_tau(nonconf: np.ndarray, alpha: float) -> float:
    """Split-conformal threshold on nonconformity scores: ⌈(1-α)(n+1)⌉-th smallest; +∞ if k>n."""
    n = len(nonconf)
    if n == 0:
        return float("inf")
    k = int(np.ceil((1.0 - alpha) * (n + 1)))
    if k > n:                      # not enough points → every test point conforms to this class
        return float("inf")
    return float(np.sort(nonconf)[k - 1])


def project(feat_row, mean, comps):
    w = (feat_row - mean) @ comps.T
    n = np.linalg.norm(w)
    return (w / n).astype(np.float32) if n > 0 else w.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--pca-dir", required=True)
    ap.add_argument("--banks", required=True)
    ap.add_argument("--classical-models", required=True)
    ap.add_argument("--summary", default=None, help="manifest summary.json (default: sibling of --manifest)")
    ap.add_argument("--alpha", type=float, default=ALPHA_DEFAULT)
    ap.add_argument("--out-dir", default="data/processed/conformal")
    args = ap.parse_args()
    alpha = float(args.alpha)
    t0_all = time.time()

    t5 = load_t5()
    feats = pd.read_parquet(args.features)
    feat_idx = {iid: i for i, iid in enumerate(feats["image_id"].values)}
    feat_X = np.stack(feats["feature"].to_list()).astype(np.float32)
    manifest = pd.read_parquet(args.manifest)
    banks = pd.read_parquet(args.banks)
    summ_path = Path(args.summary) if args.summary else Path(args.manifest).with_suffix(".summary.json")
    episodes = {e["fold"]: e for e in json.load(open(summ_path))["episodes"]}
    cm = np.load(args.classical_models)
    V = cm["V"].astype(np.float32)
    budgets = [b for b in ("20", "all") if b in set(banks["B"].astype(str).unique())] or sorted(banks["B"].astype(str).unique())

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    thr_out, theta_out, report, combo_summary, gates = {}, {}, [], [], []
    n_combos = 0

    for fold in ("A", "B", "C"):
        fs = episodes[fold]
        known = fs["known"]
        C = len(known)
        ep = manifest[manifest["fold"] == fold]
        # --- G1 leakage: calibration must be disjoint from adaptation and dev ---
        cal_lids = set(ep[(ep["split_role"] == "calibration") & (ep["class_role"] == "known")]["lesion_id"])
        adapt_lids = set(ep[ep["split_role"] == "adaptation"]["lesion_id"])
        dev_lids = set(ep[ep["split_role"] == "dev"]["lesion_id"])
        leak = cal_lids & (adapt_lids | dev_lids)
        if leak:
            gates.append(f"G1 FAIL [fold {fold}] calibration overlaps adaptation/dev: {sorted(leak)[:5]}")
        else:
            gates.append(f"G1 PASS [fold {fold}] calibration disjoint from adaptation+dev ({len(cal_lids)} groups)")
        # calibration prespecified rows (one image per calibration group)
        cal = ep[(ep["split_role"] == "calibration") & (ep["class_role"] == "known") & (ep["prespecified_image_in_group"])]
        cal_by_class = {c: cal[cal["dx_code"] == c] for c in known}

        for B in budgets:
            seeds = ("all",) if B == "all" else TAIL_SEEDS
            for seed in seeds:
                pz = np.load(Path(args.pca_dir) / f"pca__{fold}__{B}__{seed}.npz")
                mean, comps = pz["mean"].astype(np.float32), pz["components"].astype(np.float32)
                bk = banks[(banks["fold"] == fold) & (banks["B"] == str(B)) & (banks["seed"] == str(seed))]
                # Wpc:(C,K,256) ordered by `known` (matches Task 5 exactly)
                Wpc = np.stack([np.stack(bk[bk["dx_code"] == c]["projected_feature"].to_list()) for c in known]).astype(np.float32)
                # project calibration images → Wx:(Ncal,256), labels:(Ncal,)
                Wx, labels, cal_iids = [], [], []
                for ci, c in enumerate(known):
                    for iid in cal_by_class[c]["image_id"].values:
                        Wx.append(project(feat_X[feat_idx[iid]], mean, comps))
                        labels.append(ci); cal_iids.append(iid)
                if not Wx:
                    gates.append(f"G4 FAIL [fold {fold}/{B}/{seed}] no calibration prespecified images")
                    continue
                Wx = np.stack(Wx).astype(np.float32); labels = np.array(labels)
                for vname in VARIANTS:
                    key = f"{fold}__{B}__{seed}__{vname}"
                    if key not in cm.files:
                        gates.append(f"G4 FAIL [{key}] missing phi in classical_models.npz"); continue
                    phi = cm[key].astype(np.float32)
                    S = t5.score_all(phi, V, Wx, Wpc)               # (Ncal, C) — G5 score path
                    nonconf_full = 1.0 - S                           # (Ncal, C) float64 — canonical nonconformity
                    tau = np.empty(C, dtype=np.float64)              # τ_c : nonconformity threshold (canonical, saved)
                    theta = np.empty(C, dtype=np.float64)            # θ_c = 1-τ_c : score threshold (display only)
                    per_class_cov = np.empty(C)
                    for ci in range(C):
                        nonconf_c = nonconf_full[labels == ci, ci]   # class-c cal samples' nonconformity vs c
                        n_c = len(nonconf_c)
                        t = conformal_tau(nonconf_c, alpha)          # G2 order-statistic quantile
                        tau[ci] = t
                        theta[ci] = -np.inf if t == float("inf") else 1.0 - t
                        # coverage in NONCONFORMITY form — exact, because t is an element of nonconf_c
                        # (x<=x is True in IEEE754). The s>=(1-τ) double-negation loses a ULP for small
                        # scores and wrongly drops the boundary sample → cov=(k-1)/n < 1-α. (BCC, n=49.)
                        cov = float(np.mean(nonconf_c <= t)) if n_c else 1.0
                        per_class_cov[ci] = cov
                        if n_c == 0:
                            gates.append(f"G4 FAIL [{key}] class {known[ci]} has 0 calibration samples")
                        elif cov < 1.0 - alpha - 1e-9:
                            gates.append(f"G3 FAIL [{key}] class {known[ci]} coverage {cov:.3f} < 1-α={1-alpha:.2f}")
                        s_c = S[labels == ci, ci]
                        report.append(dict(fold=fold, B=str(B), seed=str(seed), variant=vname,
                                           dx_code=known[ci], class_idx=ci, n_cal=int(n_c),
                                           tau=float(t) if np.isfinite(t) else float("inf"),
                                           theta=float(theta[ci]) if np.isfinite(theta[ci]) else float("-inf"),
                                           coverage=round(cov, 4), mean_score=round(float(s_c.mean()) if n_c else 0.0, 4)))
                    # conformal decision in nonconformity form (consistent with Task 7; avoids double-negation)
                    conforms = nonconf_full <= tau[None, :]         # (Ncal, C); τ=+inf → all conform
                    set_sizes = conforms.sum(axis=1)
                    vac = float(np.mean(set_sizes == 0))
                    mean_set = float(set_sizes.mean())
                    if not np.all(np.isfinite(theta) | (theta == -np.inf)):
                        gates.append(f"G4 FAIL [{key}] a θ_c is NaN")
                    combo_summary.append(dict(key=key, fold=fold, B=str(B), seed=str(seed), variant=vname,
                                              vacuity_cal=round(vac, 4), mean_set_size=round(mean_set, 3),
                                              mean_coverage=round(float(per_class_cov.mean()), 4),
                                              n_cal=int(len(labels))))
                    thr_out[key] = tau.astype(np.float32)            # canonical τ_c — Task 7 loads `tau__{combo}`
                    theta_out[key] = theta.astype(np.float32)        # θ_c = 1-τ_c — display convenience
                    n_combos += 1
                    print(f"  [{key}] vac={vac:.3f} meanSet={mean_set:.2f} cov={per_class_cov.mean():.3f} "
                          f"θ∈[{np.nanmin(np.where(np.isfinite(theta),theta,np.nan)):.3f},"
                          f"{np.nanmax(np.where(np.isfinite(theta),theta,np.nan)):.3f}]")

    # --- save ---
    np.savez(out / "conformal_thresholds.npz", alpha=np.array(alpha),
             known_classes=np.array([";".join(episodes[f]["known"]) for f in "ABC"]),
             **{f"tau__{k}": v for k, v in thr_out.items()},        # canonical nonconformity threshold (Task 7 loads this)
             **{f"theta__{k}": v for k, v in theta_out.items()})    # θ_c = 1-τ_c score threshold (display)
    pd.DataFrame(report).to_csv(out / "conformal_report.csv", index=False)
    fails = [g for g in gates if "FAIL" in g]
    summary = dict(alpha=alpha, n_combos=n_combos, n_thresholds=sum(len(v) for v in thr_out.values()),
                   budgets=budgets, variants=list(VARIANTS), gates=gates,
                   gate_pass=int(len(fails) == 0),
                   mean_vacuity_cal=round(float(np.mean([c["vacuity_cal"] for c in combo_summary])), 4),
                   mean_set_size_cal=round(float(np.mean([c["mean_set_size"] for c in combo_summary])), 3),
                   nonconformity="1 - S_c(x); S_c = task5 squared-cosine score (reused)",
                   threshold_rule="τ_c = ⌈(1-α)(n_c+1)⌉-th order stat of class-c nonconformity; "
                                  "saved as tau__{combo} (canonical); θ_c=1-τ_c saved as theta__{combo} (display)",
                   decision_rule="conforms to c ⇔ (1-S_c(x)) ≤ τ_c  [nonconformity form — exact; avoids 1-(1-s) ULP loss]",
                   seconds=round(time.time() - t0_all, 1))
    json.dump(summary, open(out / "conformal_summary.json", "w"), indent=2)
    print(f"\n[save] {n_combos} combos × thresholds -> {out/'conformal_thresholds.npz'}")
    print(f"[save] conformal_report.csv ; conformal_summary.json")
    print(f"\n=== CALIBRATION DIAGNOSTICS (mean over seeds) by fold×B×variant ===")
    if combo_summary:
        cs = pd.DataFrame(combo_summary)
        print(cs.groupby(["fold", "B", "variant"])[["mean_coverage", "vacuity_cal", "mean_set_size"]].mean().round(3))
    print("\n".join(gates))
    if fails:
        print(f"\n=== TASK 6: FAIL ({len(fails)} gate failures) ===")
        sys.exit(1)
    print(f"\n=== TASK 6: PASS ===  ({n_combos} combos, α={alpha}, mean vacuity_cal={summary['mean_vacuity_cal']:.3f})")
    print("Next: Task 7 (held-out-unknown eval) loads conformal_thresholds.npz + classical_models.npz + banks;")


if __name__ == "__main__":
    main()
