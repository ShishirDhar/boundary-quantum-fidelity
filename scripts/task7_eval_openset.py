#!/usr/bin/env python3
"""Task 7 — held-out-unknown evaluation + primary endpoint + paired bootstrap CI.

Evaluates the full open-set classifier (Task-5 scorer + Task-6 conformal thresholds) on the HELD-OUT
test split, which contains both known test images and held-out UNKNOWN images (the 2 test_unknown
classes + the auxiliary-unknown class's test-split images). Produces the study's primary endpoint.

For every (fold, B, seed, variant) combo, and for BOTH the trained φ and the untrained φ=0 kernel
(conformal thresholds refit on calibration for φ=0, so the comparison is apples-to-apples):

  Known test   → macro-F1 (vacuous = wrong), coverage (true class in set), vacuity, mean set size.
  Unknown test → REJECTION RATE = fraction vacuous (empty prediction set).  ← primary endpoint.

Decision rule (matches Task 6's fix exactly): conforms to c ⇔ (1 - S_c(x)) ≤ τ_c  [nonconformity
form — no 1-(1-s) double-negation]. Trained τ loaded from Task 6's conformal_thresholds.npz
(`tau__{combo}`); untrained τ computed on-the-fly via task6.conformal_tau on the φ=0 calibration
scores.

PAIRED BOOTSTRAP (n_boot resamples of the test images, 95% percentile CI):
  A. boundary-trained  vs  no_margin-trained   (unknown rejection, paired by image)
  B. boundary-trained  vs  boundary-untrained  (unknown rejection, paired by image)  — the key question

HARD GATES
  G1 leakage   — test lesion_ids disjoint from adaptation + dev + calibration, per fold.
  G2 thresholds— trained τ loaded from Task 6 tau__ keys; untrained τ via conformal_tau order statistic.
  G3 decision  — nonconformity form (1-S) ≤ τ (exact; consistent with Task 6's fix).
  G4 score path— S via task5.score_all with the same PCA projection as Tasks 5/6.
  (soft) known-test coverage reported; warned if < 0.80 (NOT guaranteed on test — only calibration is).

Inputs
  --features data/processed/dinov2_vits14_ham10000.parquet
  --manifest  data/processed/ham10000_manifest.parquet  (+ sibling .summary.json)
  --pca-dir   data/processed/pca_models
  --banks     data/processed/prototype_banks.parquet
  --classical-models data/processed/classical_control/classical_models.npz
  --conformal-thresholds data/processed/conformal/conformal_thresholds.npz
  --alpha 0.10  --n-boot 2000  --out-dir data/processed/eval_openset
"""
from __future__ import annotations
import argparse, json, sys, time, importlib.util
from pathlib import Path
import numpy as np, pandas as pd

ALPHA_DEFAULT = 0.10
TAIL_SEEDS = (11, 23, 37, 53, 71)
VARIANTS = ("boundary", "no_margin")


def load_module(name, *candidates):
    for cand in candidates:
        p = Path(cand)
        if p.exists():
            spec = importlib.util.spec_from_file_location(name, p)
            m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
    raise FileNotFoundError(f"{name} not found in scripts/ or download/")


def project(feat_row, mean, comps):
    w = (feat_row - mean) @ comps.T
    n = np.linalg.norm(w)
    return (w / n).astype(np.float32) if n > 0 else w.astype(np.float32)


def macro_f1(preds, labels, C):
    """Vacuous (pred==-1) counts as wrong (FN for true class, no FP). Macro over C known classes."""
    f1s = []
    for c in range(C):
        tp = int(((preds == c) & (labels == c)).sum())
        fp = int(((preds == c) & (labels != c)).sum())
        fn = int(((preds != c) & (labels == c)).sum())
        prec = tp / (tp + fp) if tp + fp > 0 else 0.0
        rec = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0)
    return float(np.mean(f1s))


def decision(S, tau):
    """conforms[n,c] = (1 - S[n,c]) <= tau[c]; preds = argmax over set, -1 if vacuous."""
    nonconf = 1.0 - S
    conforms = nonconf <= tau[None, :]                  # (N, C) — nonconformity form (G3)
    set_sizes = conforms.sum(axis=1)
    # prediction = best-scoring conforming class; -1 if none
    masked_S = np.where(conforms, S, -np.inf)
    preds = np.argmax(masked_S, axis=1)
    preds[set_sizes == 0] = -1
    return preds, set_sizes


def paired_bootstrap_ci(r_a, r_b, n_boot, rng):
    """95% percentile CI on mean(r_a)-mean(r_b), paired by index. r_a, r_b: 0/1 arrays."""
    n = len(r_a)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), 0
    diffs = np.empty(n_boot)
    idx_all = np.arange(n)
    for b in range(n_boot):
        idx = rng.choice(idx_all, size=n, replace=True)
        diffs[b] = r_a[idx].mean() - r_b[idx].mean()
    delta = float(r_a.mean() - r_b.mean())
    return delta, float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--pca-dir", required=True)
    ap.add_argument("--banks", required=True)
    ap.add_argument("--classical-models", required=True)
    ap.add_argument("--conformal-thresholds", required=True)
    ap.add_argument("--summary", default=None)
    ap.add_argument("--alpha", type=float, default=ALPHA_DEFAULT)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out-dir", default="data/processed/eval_openset")
    args = ap.parse_args()
    alpha = float(args.alpha); n_boot = int(args.n_boot)
    t0 = time.time()

    t5 = load_module("t5", "scripts/task5_train_classical.py", "download/task5_train_classical.py",
                     "/home/z/my-project/scripts/task5_train_classical.py", "/home/z/my-project/download/task5_train_classical.py")
    t6 = load_module("t6", "scripts/task6_fit_conformal.py", "download/task6_fit_conformal.py",
                     "/home/z/my-project/scripts/task6_fit_conformal.py", "/home/z/my-project/download/task6_fit_conformal.py")

    feats = pd.read_parquet(args.features)
    feat_idx = {iid: i for i, iid in enumerate(feats["image_id"].values)}
    feat_X = np.stack(feats["feature"].to_list()).astype(np.float32)
    manifest = pd.read_parquet(args.manifest)
    banks = pd.read_parquet(args.banks)
    summ_path = Path(args.summary) if args.summary else Path(args.manifest).with_suffix(".summary.json")
    episodes = {e["fold"]: e for e in json.load(open(summ_path))["episodes"]}
    cm = np.load(args.classical_models); V = cm["V"].astype(np.float32)
    ct = np.load(args.conformal_thresholds)
    if abs(alpha - float(ct["alpha"])) > 1e-9:
        sys.exit(f"alpha mismatch: --alpha={alpha} but Task 6 used {float(ct['alpha'])}")
    budgets = [b for b in ("20", "all") if b in set(banks["B"].astype(str).unique())] or sorted(banks["B"].astype(str).unique())
    boot_rng = np.random.default_rng(2024)

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    report, boot_rows, gates, diag_rows = [], [], [], []
    prim_boundary_rates = []   # for the headline

    for fold in ("A", "B", "C"):
        fs = episodes[fold]; known = fs["known"]; C = len(known)
        ep = manifest[manifest["fold"] == fold]
        # --- G1 leakage: test (test_known + test_unknown) disjoint from adaptation + dev + calibration ---
        # Task 2 labels the known test split "test_known" (KNOWN_ROLES) and the held-out unknown
        # classes "test_unknown"; the aux class is split into auxiliary_train/auxiliary_dev (no test role).
        test_lids = set(ep[ep["split_role"].isin(["test_known", "test_unknown"])]["lesion_id"])
        other_lids = set(ep[ep["split_role"].isin(["adaptation", "dev", "calibration",
                                                    "auxiliary_train", "auxiliary_dev"])]["lesion_id"])
        leak = test_lids & other_lids
        gates.append((f"G1 {'FAIL' if leak else 'PASS'} [fold {fold}] test {'OVERLAPS' if leak else 'disjoint from'} "
                      f"adapt+dev+cal+aux ({len(test_lids)} test groups)" + (f": {sorted(leak)[:5]}" if leak else "")))
        # calibration prespecified (known) — for untrained threshold refit
        cal = ep[(ep["split_role"] == "calibration") & (ep["class_role"] == "known") & (ep["prespecified_image_in_group"])]
        # known test prespecified (Task 2 role = "test_known")
        kt = ep[(ep["split_role"] == "test_known") & (ep["class_role"] == "known") & (ep["prespecified_image_in_group"])]
        # unknown test prespecified: the 2 held-out test_unknown classes (aux has no test split)
        ut = ep[(ep["split_role"] == "test_unknown") & (ep["prespecified_image_in_group"])]

        for B in budgets:
            seeds = ("all",) if B == "all" else TAIL_SEEDS
            for seed in seeds:
                pz = np.load(Path(args.pca_dir) / f"pca__{fold}__{B}__{seed}.npz")
                mean, comps = pz["mean"].astype(np.float32), pz["components"].astype(np.float32)
                bk = banks[(banks["fold"] == fold) & (banks["B"] == str(B)) & (banks["seed"] == str(seed))]
                Wpc = np.stack([np.stack(bk[bk["dx_code"] == c]["projected_feature"].to_list()) for c in known]).astype(np.float32)

                def proj_rows(df):
                    W, lab = [], []
                    for iid in df["image_id"].values:
                        W.append(project(feat_X[feat_idx[iid]], mean, comps))
                    return np.stack(W).astype(np.float32) if W else np.empty((0, 256), dtype=np.float32)

                Wx_cal = proj_rows(cal)
                cal_lab = np.array([known.index(c) for c in cal["dx_code"].values])
                Wx_kt = proj_rows(kt)
                kt_lab = np.array([known.index(c) for c in kt["dx_code"].values])
                Wx_ut = proj_rows(ut)
                n_k, n_u = len(Wx_kt), len(Wx_ut)

                # --- untrained φ=0: refit conformal thresholds on calibration (same procedure as Task 6) ---
                phi0 = np.zeros(V.shape[1], dtype=np.float32)
                S_cal0 = t5.score_all(phi0, V, Wx_cal, Wpc)
                nonconf_cal0 = 1.0 - S_cal0
                tau0 = np.array([t6.conformal_tau(nonconf_cal0[cal_lab == ci, ci], alpha) for ci in range(C)], dtype=np.float64)
                S_kt0 = t5.score_all(phi0, V, Wx_kt, Wpc) if n_k else np.empty((0, C))
                S_ut0 = t5.score_all(phi0, V, Wx_ut, Wpc) if n_u else np.empty((0, C))
                preds0_k, ss0_k = decision(S_kt0, tau0)
                _, ss0_u = decision(S_ut0, tau0)

                # helpers: coverage + rejection in the nonconformity form (matches Task 6's fix — no ULP loss)
                def coverage(S, tau, labels):
                    if len(labels) == 0: return 0.0
                    nonconf = 1.0 - S
                    return float(np.mean(nonconf[np.arange(len(labels)), labels] <= tau[labels]))
                def reject(S, tau):
                    if len(S) == 0: return 0.0, 0.0
                    _, ss = decision(S, tau)
                    return float(np.mean(ss == 0)), float(ss.mean())
                f1_0 = macro_f1(preds0_k, kt_lab, C) if n_k else 0.0
                untr_rej, untr_setu = reject(S_ut0, tau0)
                untr_cov = coverage(S_kt0, tau0, kt_lab)
                untr_vac = float(np.mean(ss0_k == 0)) if n_k else 0.0
                report.append(dict(fold=fold, B=str(B), seed=str(seed), condition="untrained", variant="phi0",
                                   n_known=n_k, known_macro_f1=round(f1_0, 4), known_coverage=round(untr_cov, 4),
                                   known_vacuity=round(untr_vac, 4), known_set_size=round(float(ss0_k.mean()) if n_k else 0.0, 3),
                                   n_unknown=n_u, unknown_rejection=round(untr_rej, 4), unknown_set_size=round(untr_setu, 3)))

                # --- trained φ per variant ---
                trained_metrics = {}
                for vname in VARIANTS:
                    key = f"{fold}__{B}__{seed}__{vname}"
                    if key not in cm.files or f"tau__{key}" not in ct.files:
                        gates.append(f"G2 FAIL [{key}] missing phi or tau__ key"); continue
                    phi = cm[key].astype(np.float32)
                    tau = ct[f"tau__{key}"].astype(np.float64)
                    S_kt = t5.score_all(phi, V, Wx_kt, Wpc) if n_k else np.empty((0, C))
                    S_ut = t5.score_all(phi, V, Wx_ut, Wpc) if n_u else np.empty((0, C))
                    preds_k, ss_k = decision(S_kt, tau)
                    rej, setu = reject(S_ut, tau)
                    cov = coverage(S_kt, tau, kt_lab)
                    vac = float(np.mean(ss_k == 0)) if n_k else 0.0
                    f1 = macro_f1(preds_k, kt_lab, C) if n_k else 0.0
                    report.append(dict(fold=fold, B=str(B), seed=str(seed), condition="trained", variant=vname,
                                       n_known=n_k, known_macro_f1=round(f1, 4), known_coverage=round(cov, 4),
                                       known_vacuity=round(vac, 4), known_set_size=round(float(ss_k.mean()) if n_k else 0.0, 3),
                                       n_unknown=n_u, unknown_rejection=round(rej, 4), unknown_set_size=round(setu, 3)))
                    trained_metrics[vname] = dict(rej=rej, S_ut=S_ut, tau=tau, f1=f1)
                    if vname == "boundary":
                        prim_boundary_rates.append(dict(fold=fold, B=str(B), seed=str(seed), rej=rej, n_u=n_u, S_ut=S_ut, tau=tau))
                        # --- score-distribution diagnostic: WHY is rejection low/high? ---
                        # known own-class scores vs unknown max-over-classes score vs the threshold θ_c=1-τ_c.
                        # If unknown max-scores sit above θ_c, unknowns conform → low rejection is REAL
                        # (weak control + correlated skin-lesion features), not a bug.
                        own = S_kt[np.arange(n_k), kt_lab] if n_k else np.empty(0)
                        umax = S_ut.max(axis=1) if n_u else np.empty(0)
                        theta = 1.0 - tau
                        diag_rows.append(dict(fold=fold, B=str(B), seed=str(seed),
                            n_known=n_k, known_own_p50=float(np.percentile(own, 50)) if n_k else 0.0,
                            known_own_p90=float(np.percentile(own, 90)) if n_k else 0.0,
                            n_unknown=n_u, unknown_max_p50=float(np.percentile(umax, 50)) if n_u else 0.0,
                            unknown_max_p90=float(np.percentile(umax, 90)) if n_u else 0.0,
                            theta_min=float(theta.min()), theta_med=float(np.median(theta)),
                            theta_max=float(theta.max()),
                            unknown_above_theta=float(np.mean(umax >= theta.max())) if n_u else 0.0))

                # --- paired bootstrap: A) boundary vs no_margin  B) boundary-trained vs untrained ---
                if n_u > 0 and "boundary" in trained_metrics and "no_margin" in trained_metrics:
                    r_b = (decision(trained_metrics["boundary"]["S_ut"], trained_metrics["boundary"]["tau"])[1] == 0).astype(float)
                    r_n = (decision(trained_metrics["no_margin"]["S_ut"], trained_metrics["no_margin"]["tau"])[1] == 0).astype(float)
                    d, lo, hi, nn = paired_bootstrap_ci(r_b, r_n, n_boot, boot_rng)
                    boot_rows.append(dict(fold=fold, B=str(B), seed=str(seed), comparison="boundary_vs_nomargin",
                                          metric="unknown_rejection", delta=round(d, 4), ci_lo=round(lo, 4),
                                          ci_hi=round(hi, 4), n_boot=n_boot, n_unknown=nn))
                    r_u = (decision(S_ut0, tau0)[1] == 0).astype(float)
                    d2, lo2, hi2, _ = paired_bootstrap_ci(r_b, r_u, n_boot, boot_rng)
                    boot_rows.append(dict(fold=fold, B=str(B), seed=str(seed), comparison="trained_vs_untrained",
                                          metric="unknown_rejection", delta=round(d2, 4), ci_lo=round(lo2, 4),
                                          ci_hi=round(hi2, 4), n_boot=n_boot, n_unknown=nn))
                if n_u == 0:
                    gates.append(f"G4 WARN [fold {fold}/{B}/{seed}] no unknown test images — bootstrap skipped")
                print(f"  [{fold}/{B}/{seed}] bnd-trained: F1={trained_metrics.get('boundary',{}).get('f1',0):.3f} "
                      f"rej={trained_metrics.get('boundary',{}).get('rej',0):.3f} | untr: F1={f1_0:.3f} rej={untr_rej:.3f} "
                      f"(n_k={n_k} n_u={n_u})")

    # --- G3/G4 gate checks (decision form + score path enforced by construction) ---
    gates.append("G3 PASS decision in nonconformity form (1-S)≤τ (matches Task 6 fix)")
    gates.append("G4 PASS score via task5.score_all + same PCA projection (G5 in Task 6 guide)")
    # soft known-test coverage warning
    df_rep = pd.DataFrame(report)
    if len(df_rep):
        bnd_tr = df_rep[(df_rep["condition"] == "trained") & (df_rep["variant"] == "boundary")]
        low_cov = bnd_tr[bnd_tr["known_coverage"] < 0.80]
        for _, r in low_cov.iterrows():
            gates.append(f"G4 WARN [{r['fold']}/{r['B']}/{r['seed']}] known-test coverage {r['known_coverage']:.3f} < 0.80 "
                         f"(test coverage is NOT conformal-guaranteed; low value signals exchangeability drift)")

    # --- save ---
    pd.DataFrame(report).to_csv(out / "task7_test_report.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(out / "task7_bootstrap_cis.csv", index=False)
    pd.DataFrame(diag_rows).to_csv(out / "task7_score_diagnostics.csv", index=False)

    # primary endpoint: boundary-trained unknown rejection, mean over seeds per fold×B
    prim = {}
    if prim_boundary_rates:
        pb = pd.DataFrame([{k: v for k, v in r.items() if k in ("fold", "B", "seed", "rej", "n_u")} for r in prim_boundary_rates])
        agg = pb.groupby(["fold", "B"])["rej"].agg(["mean", "std", "min", "max"]).reset_index()
        prim["boundary_trained_unknown_rejection"] = agg.to_dict(orient="records")
        prim["mean_over_all"] = round(float(pb["rej"].mean()), 4)
        # trained-vs-untrained delta, mean over seeds per fold×B
        bt = pd.DataFrame(boot_rows)
        if len(bt):
            tu = bt[bt["comparison"] == "trained_vs_untrained"]
            prim["trained_vs_untrained_delta_mean"] = round(float(tu["delta"].mean()), 4)
            prim["trained_vs_untrained_ci_lo_mean"] = round(float(tu["ci_lo"].mean()), 4)
            prim["trained_vs_untrained_ci_hi_mean"] = round(float(tu["ci_hi"].mean()), 4)
            bv = bt[bt["comparison"] == "boundary_vs_nomargin"]
            prim["boundary_vs_nomargin_delta_mean"] = round(float(bv["delta"].mean()), 4)
            prim["boundary_vs_nomargin_ci_lo_mean"] = round(float(bv["ci_lo"].mean()), 4)
            prim["boundary_vs_nomargin_ci_hi_mean"] = round(float(bv["ci_hi"].mean()), 4)
    prim["alpha"] = alpha; prim["n_boot"] = n_boot
    json.dump(prim, open(out / "task7_primary_endpoint.json", "w"), indent=2)

    fails = [g for g in gates if "FAIL" in g]
    summary = dict(alpha=alpha, n_boot=n_boot, n_report_rows=len(report), n_bootstrap_cis=len(boot_rows),
                   gates=gates, gate_pass=int(len(fails) == 0),
                   primary_endpoint="boundary-trained unknown rejection rate (mean over seeds)",
                   primary_value=prim.get("mean_over_all"),
                   trained_vs_untrained_delta=prim.get("trained_vs_untrained_delta_mean"),
                   boundary_vs_nomargin_delta=prim.get("boundary_vs_nomargin_delta_mean"),
                   seconds=round(time.time() - t0, 1))
    json.dump(summary, open(out / "task7_summary.json", "w"), indent=2)

    print(f"\n[save] task7_test_report.csv ({len(report)} rows); task7_bootstrap_cis.csv ({len(boot_rows)} rows)")
    print(f"[save] task7_primary_endpoint.json ; task7_summary.json")
    if prim_boundary_rates:
        print(f"\n=== PRIMARY ENDPOINT: boundary-trained unknown rejection rate (mean over seeds) ===")
        agg = pd.DataFrame([{k:v for k,v in r.items() if k in ('fold','B','seed','rej','n_u')} for r in prim_boundary_rates]).groupby(['fold','B'])['rej'].agg(['mean','std']).reset_index()
        print(agg.to_string(index=False))
        print(f"\noverall mean = {prim.get('mean_over_all')}")
        print(f"trained-vs-untrained Δ (mean) = {prim.get('trained_vs_untrained_delta_mean')}  "
              f"CI=[{prim.get('trained_vs_untrained_ci_lo_mean')}, {prim.get('trained_vs_untrained_ci_hi_mean')}]")
        print(f"boundary-vs-no_margin Δ (mean) = {prim.get('boundary_vs_nomargin_delta_mean')}  "
              f"CI=[{prim.get('boundary_vs_nomargin_ci_lo_mean')}, {prim.get('boundary_vs_nomargin_ci_hi_mean')}]")
    if diag_rows:
        dg = pd.DataFrame(diag_rows)
        print(f"\n=== SCORE DIAGNOSTICS (boundary-trained, mean over seeds) — why rejection is what it is ===")
        print("  known own-class score  vs  unknown max-over-classes score  vs  threshold θ_c=1-τ_c")
        agg = dg.groupby(["fold","B"]).agg(known_own_p50=("known_own_p50","mean"), known_own_p90=("known_own_p90","mean"),
            unknown_max_p50=("unknown_max_p50","mean"), unknown_max_p90=("unknown_max_p90","mean"),
            theta_med=("theta_med","mean"), theta_max=("theta_max","mean"),
            unknown_above_theta_max=("unknown_above_theta","mean")).reset_index()
        print(agg.round(4).to_string(index=False))
        print("  → if unknown_max_p50 ≥ theta_max, most unknowns conform to ≥1 class → low rejection is REAL")
        print("    (weak control: known own-class scores are tiny ⇒ θ_c tiny ⇒ correlated skin-lesion unknowns conform).")
    print("\n".join(gates))
    if fails:
        print(f"\n=== TASK 7: FAIL ({len(fails)} gate failures) ==="); sys.exit(1)
    print(f"\n=== TASK 7: PASS ===  (primary endpoint = {prim.get('mean_over_all')}, α={alpha}, n_boot={n_boot})")


if __name__ == "__main__":
    main()
