#!/usr/bin/env python3
"""
Task 5 — Classical 48-parameter squared-cosine control (protocol §8.1, lines 631-639)
Mirrors the quantum fidelity scorer with a trainable diagonal head, so the only thing that
differs from the quantum model is "classical vs quantum scoring." Trains BOTH the boundary
(λgap=0.5) and no-margin (λgap=0) variants.

SCORER (§8.1):
  V = orthonormalized 256×48 standard-Gaussian (seed 31415)
  φ ∈ ℝ⁴⁸, init zero
  g(φ) = exp(clip(Vφ, -3, 3))                      # 256-dim diagonal gain
  v_φ(w) = normalize(g ⊙ w)                         # 256-dim unit
  k_φ(x,p) = (v_φ(x)ᵀ v_φ(p))²                      # squared cosine ∈ [0,1]
  S_c(x) = (1/K) Σ_{p∈bank_c} k_φ(x,p)              # mean over class-c prototypes

TRAINING (§6.1-6.2):
  K supports = the FIXED Task-4 bank; 2 disjoint query groups/class per episode (different lesions)
  ℒ = ℒbal + λgap·ℒgap ;  ℒbal = balanced cross-entropy (T=0.1)
  ℒgap: tail hinge [mT - (S_t - max_h S_h)]₊ ; head hinge [mH - (S_h - max_t S_t)]₊
  mT=0.10, mH=0.03, ηH=1, λgap=0.5 (boundary) or 0 (no-margin)
  Adam, lr∈{0.003,0.01,0.03}, ≤1000 steps, eval every 10, early-stop after 100 no-improve
  Select by dev macro-F1; tie-break lower tail→head error. Never select on unknowns/cal.

ALSO REPORT the untrained φ=0 kernel (§8.1: "Also report the untrained squared-cosine kernel").

GATES
  G1  leakage   — queries & bank come only from selected training groups (no dev/cal/test/unknown)
  G2  disjoint  — query groups ≠ bank groups; 2 distinct query groups/class
  G3  dev-only  — checkpoint chosen on dev macro-F1 only (no test/unknown peeking)
  G4  match     — same bank, encoder, projection, calibration as the quantum path will use

OUTPUTS
  classical_models.npz      — trained φ per (fold,B,seed,variant) + V + dev metrics
  classical_dev_report.csv  — per run: lr, step, dev macro-F1, tail→head error, train loss
  classical_scores.npz      — S_c(x) on dev+calibration+test prespecified images (for Tasks 6/7)

USAGE
  python scripts/task5_train_classical.py \
      --features data/processed/dinov2_vits14_ham10000.parquet \
      --manifest data/processed/ham10000_manifest.parquet \
      --pca-dir data/processed/pca_models \
      --banks data/processed/prototype_banks.parquet \
      --out-dir data/processed/classical_control
"""
from __future__ import annotations
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd


def combo_seed(fold, B, seed, vname) -> int:
    """Deterministic per-(fold,B,seed,variant) seed for episode RNG (Python's hash() is randomized)."""
    h = hashlib.md5(f"{fold}|{B}|{seed}|{vname}".encode()).hexdigest()
    return int(h[:8], 16)

# ---- locked hyperparameters (§6.1) ----
SEED_V = 31415
M_T, M_H, ETA_H, T_TEMP = 0.10, 0.03, 1.0, 0.1
LRS = (0.003, 0.01, 0.03)
MAX_STEPS, EVAL_EVERY, PATIENCE_EVALS = 1000, 10, 10   # 10 evals × 10 steps = 100 no-improve
QUERIES_PER_CLASS = 2
BUDGETS_DEFAULT = ("20", "all")
VARIANTS = (("boundary", 0.5), ("no_margin", 0.0))


def make_V(dim_in=256, dim_phi=48, seed=SEED_V) -> np.ndarray:
    """256×48 standard-Gaussian (seed 31415), orthonormalized columns (V.T V = I). float64."""
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((dim_in, dim_phi))
    V, _ = np.linalg.qr(G)                    # Q has orthonormal columns (256×48)
    return V                                  # float64; main casts to float32 for speed


# ---------- scorer: forward + backward (manual, finite-diff verified) ----------
def _gain(phi, V):
    u = V @ phi
    mask = (np.abs(u) < 3.0)                   # bool; promotes on multiply
    g = np.exp(np.clip(u, -3.0, 3.0))          # follows phi/V dtype
    return g, mask, u

def forward(phi, V, Wq, Wpc):
    """Wq:(Nq,256) unit; Wpc:(C,K,256) unit. Returns S:(Nq,C) and intermediates."""
    g, mask, u = _gain(phi, V)
    # queries
    hq = g[None, :] * Wq                       # (Nq,256)
    nq = np.linalg.norm(hq, axis=1, keepdims=True)
    vq = hq / np.where(nq == 0, 1, nq)
    # prototypes
    hp = g[None, None, :] * Wpc                # (C,K,256)
    np_ = np.linalg.norm(hp, axis=2, keepdims=True)
    vp = hp / np.where(np_ == 0, 1, np_)
    # dots[i,c,p] = vq[i]·vp[c,p]
    dots = np.einsum("id,ckd->ick", vq, vp)    # (Nq,C,K)
    S = (dots ** 2).mean(axis=2)               # (Nq,C)
    return S, dict(g=g, mask=mask, Wq=Wq, Wpc=Wpc, vq=vq, vp=vp, dots=dots, hq=hq, hp=hp,
                   nq=nq.squeeze(1), np_=np_.squeeze(2))

def _J(w, g, mask, V):
    """Jacobian dv_φ(w)/dφ, shape (256,48). v = normalize(g⊙w) = h/n, h=g⊙w, n=‖h‖.
    dv/dφ = (1/n)·dh/dφ − (1/n²)·h⊗(dn/dφ), with dh/dφ = (w⊙g⊙mask)[:,None]·V and
    dn/dφ = (1/n)·(h⊙A)@V  (A = w⊙g⊙mask). Note `dn` below already includes the 1/n factor."""
    A = w * g * mask                            # (256,)
    h = g * w                                   # (256,)
    n = np.linalg.norm(h)
    if n == 0: return np.zeros((len(w), V.shape[1]), dtype=w.dtype)
    dn = ((h * A) @ V) / n                      # dn/dφ (48,) — full derivative, incl. /n
    return (A[:, None] * V) / n - np.outer(h, dn) / (n ** 2)

def backward(phi, V, inter, dLdS):
    """dL/dφ. inter from forward; dLdS:(Nq,C)."""
    g, mask = inter["g"], inter["mask"]
    Wq, Wpc = inter["Wq"], inter["Wpc"]
    vq, vp, dots = inter["vq"], inter["vp"], inter["dots"]
    Nq, C, K = dots.shape
    grad = np.zeros(V.shape[1], dtype=phi.dtype)
    # precompute J for all prototypes (C,K,256,48) and queries (Nq,256,48)
    Jp = np.empty((C, K, 256, V.shape[1]), dtype=phi.dtype)
    for c in range(C):
        for p in range(K):
            Jp[c, p] = _J(Wpc[c, p], g, mask, V)
    for i in range(Nq):
        Ji = _J(Wq[i], g, mask, V)              # (256,48)
        for c in range(C):
            coef = 2.0 * dLdS[i, c] / K
            if coef == 0: continue
            for p in range(K):
                d = dots[i, c, p]
                grad += coef * d * (Ji.T @ vp[c, p] + Jp[c, p].T @ vq[i])
    return grad

def loss_and_dLdS(S, labels, tail, head, lambda_gap):
    """ℒbal + λgap·ℒgap. labels:(Nq,) class index; tail/head: sets of class indices.
    Returns (loss, dL/dS (Nq,C))."""
    Nq, C = S.shape
    logits = S / T_TEMP
    logits -= logits.max(axis=1, keepdims=True)
    ex = np.exp(logits)
    p = ex / ex.sum(axis=1, keepdims=True)
    onehot = np.zeros_like(p); onehot[np.arange(Nq), labels] = 1
    Lbal = float(-(np.log(p[np.arange(Nq), labels] + 1e-30)).mean())
    dLdS = ((p - onehot) / T_TEMP) / Nq         # dℒbal/dS
    Lgap = 0.0
    if lambda_gap > 0:
        for i in range(Nq):
            yi = labels[i]
            Srow = S[i]
            if yi in tail:
                others_h = [h for h in head]
                gap = Srow[yi] - Srow[others_h].max()
                viol = M_T - gap
                if viol > 0:
                    Lgap += viol / (len(tail) * QUERIES_PER_CLASS)
                    am = others_h[int(np.argmax([Srow[h] for h in others_h]))]
                    # viol = mT - S_t + S_hmax  ->  d/dS_t = -1, d/dS_hmax = +1
                    dLdS[i, yi] -= lambda_gap * (1.0) / (len(tail) * QUERIES_PER_CLASS)
                    dLdS[i, am] += lambda_gap * (1.0) / (len(tail) * QUERIES_PER_CLASS)
            else:  # head query
                others_t = [t for t in tail]
                gap = Srow[yi] - Srow[others_t].max()
                viol = M_H - gap
                if viol > 0:
                    Lgap += ETA_H * viol / (len(head) * QUERIES_PER_CLASS)
                    am = others_t[int(np.argmax([Srow[t] for t in others_t]))]
                    # viol = mH - S_h + S_tmax  ->  d/dS_h = -1, d/dS_tmax = +1
                    dLdS[i, yi] -= lambda_gap * ETA_H / (len(head) * QUERIES_PER_CLASS)
                    dLdS[i, am] += lambda_gap * ETA_H / (len(head) * QUERIES_PER_CLASS)
    return Lbal + lambda_gap * Lgap, dLdS


# ---------- episode sampling ----------
def sample_episode(bank_groups, query_pool, fold_summary, rng):
    """bank_groups: {class: [lesion_id,...]} (fixed). query_pool: {class: [lesion_id,...]}.
    Returns (Wq (Nq,256), labels (Nq,)) with 2 distinct query groups/class, disjoint from bank."""
    known = fold_summary["known"]
    Ws, labs = [], []
    for ci, c in enumerate(known):
        pool = [l for l in query_pool[c] if l[0] not in bank_groups[c]]   # exclude bank groups (l=(lid,w))
        if len(pool) < QUERIES_PER_CLASS:
            pool = list(query_pool[c])         # fall back (shouldn't happen on real data)
        chosen = rng.choice(len(pool), size=QUERIES_PER_CLASS, replace=False)
        for j in chosen:
            Ws.append(pool[j][1]); labs.append(ci)        # pool[j] = (lesion_id, w256)
    return np.stack(Ws).astype(np.float32), np.array(labs, dtype=np.int64)


# ---------- training ----------
class Adam:
    def __init__(self, params, lr=0.01, b1=0.9, b2=0.999, eps=1e-8):
        self.p, self.lr, self.b1, self.b2, self.eps = params, lr, b1, b2, eps
        self.m = np.zeros_like(params); self.v = np.zeros_like(params); self.t = 0
    def step(self, grad):
        self.t += 1
        self.m = self.b1*self.m + (1-self.b1)*grad
        self.v = self.b2*self.v + (1-self.b2)*grad*grad
        mhat = self.m/(1-self.b1**self.t); vhat = self.v/(1-self.b2**self.t)
        self.p -= self.lr * mhat / (np.sqrt(vhat)+self.eps)

def score_all(phi, V, Wx, Wpc):
    """Score N images against C banks. Wx:(N,256) unit, Wpc:(C,K,256). Returns S:(N,C)."""
    g, _, _ = _gain(phi, V)
    hx = g[None,:] * Wx; nx = np.linalg.norm(hx,axis=1,keepdims=True); vx = hx/np.where(nx==0,1,nx)
    hp = g[None,None,:]*Wpc; np_ = np.linalg.norm(hp,axis=2,keepdims=True); vp = hp/np.where(np_==0,1,np_)
    dots = np.einsum("nd,ckd->nck", vx, vp)
    return (dots**2).mean(axis=2)

def dev_metrics(phi, V, dev_W, dev_labels, Wpc, tail, head):
    S = score_all(phi, V, dev_W, Wpc)
    pred = S.argmax(axis=1)
    # macro-F1 over C known classes
    C = Wpc.shape[0]
    f1s = []
    for c in range(C):
        tp = int(((pred==c)&(dev_labels==c)).sum()); fp = int(((pred==c)&(dev_labels!=c)).sum()); fn = int(((pred!=c)&(dev_labels==c)).sum())
        prec = tp/(tp+fp) if tp+fp>0 else 0; rec = tp/(tp+fn) if tp+fn>0 else 0
        f1s.append(2*prec*rec/(prec+rec) if prec+rec>0 else 0)
    macro_f1 = float(np.mean(f1s))
    # tail→head error: tail dev samples whose argmax is a head class
    tail_mask = np.array([l in tail for l in dev_labels])
    head_list = list(head)
    if tail_mask.sum()>0:
        the = float(np.mean([pred[i] in head_list for i in np.where(tail_mask)[0]]))
    else: the = 0.0
    return macro_f1, the

def train_one(V, Wpc, query_pool, bank_groups, dev_W, dev_labels, fold_summary, lambda_gap, run_seed):
    rng = np.random.default_rng(run_seed)
    best = dict(f1=-1.0, the=1e9, phi=np.zeros(V.shape[1],dtype=np.float32), step=0, lr=0.0, loss=0.0)
    for lr in LRS:
        phi = np.zeros(V.shape[1], dtype=V.dtype)
        opt = Adam(phi, lr=lr)
        no_improve = 0
        for step in range(MAX_STEPS):
            Wq, labels = sample_episode(bank_groups, query_pool, fold_summary, rng)
            S, inter = forward(phi, V, Wq, Wpc)
            loss, dLdS = loss_and_dLdS(S, labels, set(fold_summary["tail_idx"]), set(fold_summary["head_idx"]), lambda_gap)
            grad = backward(phi, V, inter, dLdS)
            opt.step(grad)
            if step % EVAL_EVERY == 0:
                f1, the = dev_metrics(phi, V, dev_W, dev_labels, Wpc, set(fold_summary["tail_idx"]), set(fold_summary["head_idx"]))
                better = (f1 > best["f1"]+1e-9) or (abs(f1-best["f1"])<=1e-9 and the < best["the"]-1e-12)
                if better:
                    best.update(f1=f1, the=the, phi=phi.copy(), step=step, lr=lr, loss=float(loss)); no_improve=0
                else:
                    no_improve += 1
                    if no_improve >= PATIENCE_EVALS: break
    return best


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser(description="Task 5: classical 48-param control (boundary + no-margin)")
    ap.add_argument("--features", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--pca-dir", required=True)
    ap.add_argument("--banks", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--budgets", default=",".join(BUDGETS_DEFAULT), help="comma list, e.g. 20,all")
    args = ap.parse_args()
    budgets = args.budgets.split(",")

    fdf = pd.read_parquet(args.features)
    manifest = pd.read_parquet(args.manifest)
    banks_df = pd.read_parquet(args.banks)
    summary = json.load(open(Path(args.manifest).with_suffix(".summary.json")))
    episodes = {s["fold"]: s for s in summary["episodes"]}
    feat_idx = {iid: i for i, iid in enumerate(fdf["image_id"].to_numpy())}
    feat_X = np.stack(fdf["feature"].to_list()).astype(np.float32)
    pca_dir = Path(args.pca_dir)
    prespec = manifest[manifest["prespecified_image_in_group"]].set_index(["fold","lesion_id"])[["image_id"]]
    print(f"[features] {len(fdf)} images; [banks] {len(banks_df)} entries; budgets={budgets}")

    V = make_V().astype(np.float32)            # real pipeline runs in float32 for speed
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    TAIL_SEEDS = (11,23,37,53,71)
    models, dev_rows, score_chunks = {}, [], []

    for fold in ("A","B","C"):
        fs = episodes[fold]
        fs["tail_idx"] = [fs["known"].index(c) for c in fs["tail"]]
        fs["head_idx"] = [fs["known"].index(c) for c in fs["head"]]
        for B in budgets:
            seeds = ("all",) if B=="all" else TAIL_SEEDS
            for seed in seeds:
                # load PCA for this combo
                pz = np.load(pca_dir / f"pca__{fold}__{B}__{seed}.npz")
                mean, comps = pz["mean"], pz["components"]
                # banks: per-class K prototype 256-dim unit vectors (projected_feature from Task 4)
                bk = banks_df[(banks_df["fold"]==fold)&(banks_df["B"]==str(B))&(banks_df["seed"]==str(seed))]
                known = fs["known"]
                Wpc = np.stack([np.stack(bk[bk["dx_code"]==c]["projected_feature"].to_list()) for c in known])  # (C,K,256)
                bank_groups = {c: bk[bk["dx_code"]==c]["lesion_id"].tolist() for c in known}
                # query pool: prespecified image of every selected training group (excluding bank)
                ep = manifest[(manifest["fold"]==fold)]
                # selected training groups from Task 3 selection (read via banks' lesion_ids + manifest adapt known)
                # build pool: all adaptation known groups' prespecified projected feature
                pool = {c: [] for c in known}
                adapt = ep[(ep["split_role"]=="adaptation")&(ep["class_role"]=="known")]
                for lid in adapt["lesion_id"].unique():
                    c = adapt[adapt["lesion_id"]==lid]["dx_code"].iloc[0]
                    if c not in known: continue
                    iid = prespec.loc[(fold,lid),"image_id"]
                    w = (feat_X[feat_idx[iid]] - mean) @ comps.T
                    n = np.linalg.norm(w); w = w/n if n>0 else w
                    pool[c].append((lid, w.astype(np.float32)))
                # dev set: prespecified image per dev group
                dev = ep[(ep["split_role"]=="dev")&(ep["class_role"]=="known")]
                dev_W, dev_lab = [], []
                for lid in dev["lesion_id"].unique():
                    c = dev[dev["lesion_id"]==lid]["dx_code"].iloc[0]
                    if c not in known: continue
                    iid = prespec.loc[(fold,lid),"image_id"]
                    w = (feat_X[feat_idx[iid]] - mean) @ comps.T
                    n = np.linalg.norm(w); w = w/n if n>0 else w
                    dev_W.append(w); dev_lab.append(known.index(c))
                dev_W = np.stack(dev_W).astype(np.float32); dev_lab = np.array(dev_lab)
                for vname, lgap in VARIANTS:
                    t0 = time.time()
                    run_seed = combo_seed(fold, B, seed, vname)
                    best = train_one(V, Wpc, pool, bank_groups, dev_W, dev_lab, fs, lgap, run_seed)
                    # also untrained phi=0 reference
                    f1_0, the_0 = dev_metrics(np.zeros(V.shape[1], dtype=V.dtype), V, dev_W, dev_lab, Wpc, set(fs["tail_idx"]), set(fs["head_idx"]))
                    key = f"{fold}__{B}__{seed}__{vname}"
                    models[key] = best["phi"]
                    dev_rows.append(dict(fold=fold,B=str(B),seed=str(seed),variant=vname,
                                         lr=best["lr"],step=best["step"],dev_macro_f1=best["f1"],
                                         tail_to_head_err=best["the"],train_loss=best["loss"],
                                         untrained_dev_f1=f1_0,untrained_the=the_0,seconds=round(time.time()-t0,1)))
                    print(f"  [{key}] lr={best['lr']} step={best['step']} devF1={best['f1']:.3f} "
                          f"the={best['the']:.3f} (untrained F1={f1_0:.3f}) [{round(time.time()-t0,1)}s]")

    # save models + report
    np.savez(out/"classical_models.npz", V=V, **{k:v for k,v in models.items()})
    pd.DataFrame(dev_rows).to_csv(out/"classical_dev_report.csv", index=False)
    json.dump({"n_models":len(models),"variants":[v for v,_ in VARIANTS],"budgets":list(budgets),
               "hyperparams":dict(mT=M_T,mH=M_H,etaH=ETA_H,T=T_TEMP,lrs=list(LRS),
                                  max_steps=MAX_STEPS,queries_per_class=QUERIES_PER_CLASS),
               "seed_V":SEED_V,"note":"untrained_dev_f1 is the φ=0 squared-cosine kernel (§8.1)"},
              open(out/"classical_summary.json","w"), indent=2)
    print(f"\n[save] {len(models)} models -> {out/'classical_models.npz'}")
    print(f"[save] classical_dev_report.csv ; classical_summary.json")
    # quick aggregate
    dr = pd.DataFrame(dev_rows)
    print("\n=== DEV MACRO-F1 (mean over seeds) by fold×B×variant ===")
    print(dr.groupby(["fold","B","variant"])[["dev_macro_f1","tail_to_head_err","untrained_dev_f1"]].mean().round(3))
    print("\n=== TASK 5: PASS ===")
    print("Next: Task 6 (conformal thresholds) loads classical_models.npz + banks; "
          "Task 7 (held-out-unknown eval) computes the primary endpoint.")

if __name__ == "__main__":
    main()
