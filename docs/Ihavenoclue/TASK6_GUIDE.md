# Task 6 — Class-wise conformal threshold layer

## What it does

For every `(fold, B, seed, variant)` combo trained in Task 5, Task 6 fits a **per-class score
threshold θ_c** on the **calibration split** (the prespecified image of each calibration group —
disjoint from adaptation / dev / test) at miscoverage **α = 0.10**.

At test time a point **conforms** to class `c` iff `S_c(x) ≥ θ_c`. If **no** class conforms, the
point is **vacuous** — that is the open-set rejection ("unknown"). This is the layer that turns the
Task-5 similarity scores into an open-set classifier with a finite-sample coverage guarantee.

**Nonconformity (per class c):** `a_c(x) = 1 - S_c(x)`, where `S_c` is the Task-5 squared-cosine
score ∈ [0,1].
**Split-conformal quantile:** `τ_c = ⌈(1-α)(n_c+1)⌉`-th smallest of `{a_c(x) : x cal, true label c}`
(`+∞` if that index exceeds `n_c` — then every point conforms to `c`).
**Score threshold:** `θ_c = 1 - τ_c` (display only).
**Decision rule:** conforms to `c` ⇔ `a_c(x) ≤ τ_c` ⇔ `S_c(x) ≥ θ_c`.

> **Numerical note (a real bug, now fixed):** the conformal decision and the coverage check are
> computed in the **nonconformity form** `a_c ≤ τ_c`, where `τ_c` is an element of the calibration
> nonconformity array — so the boundary sample's self-comparison `x ≤ x` is exact. An earlier version
> used the double-negation `S_c ≥ 1 - τ_c`; for **small** scores (minority classes such as BCC, where
> `S_c ≈ 0.02–0.06`) the float64 round-trip `1 - (1 - s)` loses a ULP and wrongly drops the boundary
> sample, turning coverage `k/n_c` into `(k-1)/n_c` and pushing it just below `1-α` (BCC, `n_c=49`:
> 0.918 → 0.898). The fix is why `τ_c` is saved directly as `tau__{combo}` (canonical) rather than
> recovered from `θ_c`. Task 7 must use the same `a_c ≤ τ_c` form.

The scorer is **reused exactly from Task 5** (`make_V`, `score_all`, the `(X-mean)@comps.T` unit
projection) by importing `task5_train_classical` — so the scores being thresholded are identical to
the scores that were trained. No re-training, no second scorer.

## Run it

```bash
python scripts/task6_fit_conformal.py \
    --features data/processed/dinov2_vits14_ham10000.parquet \
    --manifest  data/processed/ham10000_manifest.parquet \
    --pca-dir   data/processed/pca_models \
    --banks     data/processed/prototype_banks.parquet \
    --classical-models data/processed/classical_control/classical_models.npz \
    --alpha 0.10 \
    --out-dir  data/processed/conformal
```

(Place `task6_fit_conformal.py` in `scripts/` next to the other builders, and keep
`task5_train_classical.py` findable in `scripts/` or `download/` — Task 6 imports it.)

## Reads / writes

**Reads**
- `dinov2_vits14_ham10000.parquet` (Task 1) — to project calibration images.
- `ham10000_manifest.parquet` + sibling `.summary.json` (Task 2) — the calibration split + fold design.
- `pca_models/pca__{fold}__{B}__{seed}.npz` (Task 3) — mean/components per combo.
- `prototype_banks.parquet` (Task 4) — `projected_feature` → `Wpc`, ordered by `known`.
- `classical_control/classical_models.npz` (Task 5) — `V` + trained `φ` per combo.

**Writes** (in `--out-dir`)
- `conformal_thresholds.npz` — per combo, **two** vectors: `tau__{combo}` (canonical nonconformity
  threshold τ_c, **what Task 7 loads and applies**) and `theta__{combo}` (θ_c = 1−τ_c, display),
  plus `alpha` and the known-class list per fold.
- `conformal_report.csv` — per combo × class: `n_cal, tau, theta, coverage, mean_score`.
- `conformal_summary.json` — α, n_combos, gates, aggregate vacuity / set-size, decision rule.

## Hard gates (all must pass)

| gate | rule |
| --- | --- |
| **G1 leakage** | calibration `lesion_id`s disjoint from adaptation **and** dev, per fold. |
| **G2 quantile** | `τ_c` is the `⌈(1-α)(n_c+1)⌉`-th **order statistic** (not `np.quantile`); index capped at `n_c`. |
| **G3 coverage** | per-class empirical calibration coverage ≥ `1-α` (construction sanity check). |
| **G4 validity** | `θ_c` finite-or-`-inf`; `n_c ≥ 1` for every known class; exactly C thresholds per combo. |
| **G5 score path** | `S` computed via `task5.score_all` with the same PCA projection as Task 5. |

The script prints `=== TASK 6: PASS ===` and exits 0 only if every gate holds.

## How to read the output

- **`mean_coverage`** — per-class calibration coverage. By construction ≥ 0.90 (G3). If it dips below
  0.90, the quantile formula is wrong — that's a bug, not a data property.
- **`vacuity_cal`** — fraction of calibration samples that conform to **no** class (empty prediction
  set). On calibration (which is all *known* classes) this should be low; a high value means even
  known samples can't clear their own threshold. **Note:** because the Task-5 classical control
  barely learned (~+1 F1 point over the untrained kernel), the thresholds mostly reflect the
  untrained-kernel score distribution — so vacuity here is a property of the *kernel*, not of
  training. The number that matters for the study is **test-set** vacuity, which Task 7 computes.
- **`mean_set_size`** — mean prediction-set size on calibration. 1.0 = every sample is a confident
  singleton; >1 = ambiguous (conforms to several classes).

## Sanity check

The classical control is the **baseline**, so its conformal layer is not expected to be brilliant —
it just needs to be **valid** (gates green, coverage ≥ 0.90). The interesting comparison is
deferred to Task 7 (test-set rejection / primary endpoint) and Task 8 (the quantum scorer's
conformal layer, fit the same way, beats this baseline).

## Smoke test (already passing)

`python scripts/smoke_task6.py` generates schema-correct synthetic data (including a synthetic
`classical_models.npz`) and runs Task 6 end-to-end: 36 combos, all gates green, 144 report rows,
outputs well-formed. Run it if you change the conformal logic.
