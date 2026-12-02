# Task 7 — Held-out-unknown evaluation + primary endpoint + paired bootstrap CI

## What it does

Evaluates the full open-set classifier (Task-5 scorer + Task-6 conformal thresholds) on the
**held-out test split**, and produces the study's **primary endpoint** with a paired bootstrap CI.

For every `(fold, B, seed, variant)` combo, and for **both** the trained φ and the untrained φ=0
kernel (conformal thresholds refit on calibration for φ=0, so the comparison is apples-to-apples),
it scores the test set and applies the Task-6 decision rule:

> conforms to `c` ⇔ `(1 − S_c(x)) ≤ τ_c`   (nonconformity form — exact, matches Task 6's fix)

### Test set (prespecified image per test group, per fold)
- **Known test** — `split_role=="test_known" & class_role=="known"` (Task 2 labels the known test
  split `"test_known"`, not `"test"`): measures closed-set performance.
- **Unknown test** — the 2 held-out `test_unknown` classes (`split_role=="test_unknown"`). These are
  images whose true class the model never saw: measures **open-set rejection**. (The auxiliary-unknown
  class is split into `auxiliary_train`/`auxiliary_dev` by Task 2 — it is **not** held-out for test, so
  it is not in the test set; it is available for dev-time open-set evaluation if desired later.)

### Metrics
| group | metric | meaning |
| --- | --- | --- |
| known test | `known_macro_f1` | macro-F1 over C known classes; a vacuous prediction counts as wrong |
| known test | `known_coverage` | fraction whose true class is in the prediction set (≈1−α if exchangeable) |
| known test | `known_vacuity` | fraction of known images wrongly rejected (should be low) |
| unknown test | **`unknown_rejection`** | **fraction vacuous = correctly rejected as unknown ← PRIMARY ENDPOINT** |

### Comparisons (paired bootstrap, n_boot resamples of the test images, 95% percentile CI)
- **A. boundary-trained vs no_margin-trained** — does the head/tail margin help open-set rejection?
- **B. boundary-trained vs boundary-untrained** — does learning φ beat the untrained kernel on the
  open-set endpoint? **This is the study's key question.**

## Run it

```bash
python scripts/task7_eval_openset.py \
    --features data/processed/dinov2_vits14_ham10000.parquet \
    --manifest  data/processed/ham10000_manifest.parquet \
    --pca-dir   data/processed/pca_models \
    --banks     data/processed/prototype_banks.parquet \
    --classical-models data/processed/classical_control/classical_models.npz \
    --conformal-thresholds data/processed/conformal/conformal_thresholds.npz \
    --alpha 0.10 --n-boot 2000 --out-dir data/processed/eval_openset
```

`--alpha` must match Task 6 (the script checks). `--n-boot 2000` gives stable 95% CIs; drop to 500
for a quick check.

## Reads / writes

**Reads** — the Task 1 features, Task 2 manifest (+`.summary.json`), Task 3 PCA models, Task 4 banks,
Task 5 `classical_models.npz` (V + trained φ), and **Task 6 `conformal_thresholds.npz`** (`tau__{combo}`).

**Writes** (in `--out-dir`)
- `task7_test_report.csv` — per `(fold, B, seed, condition, variant)` × all metrics (54 rows: 18
  untrained + 36 trained).
- `task7_bootstrap_cis.csv` — per `(fold, B, seed, comparison)` × `delta, ci_lo, ci_hi` (36 rows).
- `task7_primary_endpoint.json` — headline: boundary-trained unknown rejection (mean over seeds per
  fold×B) + overall mean + the two Δ-CIs.
- `task7_score_diagnostics.csv` — per combo (boundary-trained): known own-class score percentiles,
  unknown max-over-classes score percentiles, threshold θ_c stats, and `unknown_above_theta` (fraction
  of unknowns whose best score clears the largest threshold). **This is how you tell whether a low
  rejection rate is real (unknowns genuinely scoring above θ_c) versus a bug.**
- `task7_summary.json` — gates + aggregates.

## Hard gates

| gate | rule |
| --- | --- |
| **G1 leakage** | test `lesion_id`s disjoint from adaptation + dev + calibration, per fold. |
| **G2 thresholds** | trained τ loaded from Task 6 `tau__` keys; untrained τ via `conformal_tau` order statistic. |
| **G3 decision** | nonconformity form `(1−S) ≤ τ` (exact — the Task-6 fix; no `1−(1−s)` ULP loss). |
| **G4 score path** | S via `task5.score_all` with the same PCA projection as Tasks 5/6. |
| (soft) | known-test coverage **warned** if < 0.80 — NOT conformal-guaranteed on test (only calibration is); a low value signals exchangeability drift between calibration and test, worth noting but not a hard fail. |

Prints `=== TASK 7: PASS ===` and exits 0 only if every hard gate holds.

## How to read the output

- **Primary endpoint = `unknown_rejection` (boundary-trained, mean over seeds).** Higher = better
  open-set rejection. Because the classical control barely learned (Task 5: ~+1 F1 point over the
  untrained kernel), expect the **trained-vs-untrained Δ to be small with a CI crossing ~0** — that
  is the study's expected null result for the classical baseline, and exactly the bar the quantum
  scorer (Task 8) must beat.
- **`known_coverage`** should sit near 1−α = 0.90 if the calibration/test exchangeability holds; the
  soft gate flags large drops.
- **`known_vacuity`** is the false-rejection rate on knowns — the error cost of being aggressive on
  unknowns. The conformal α=0.10 caps the *calibration* coverage, but test vacuity can be higher if
  the test knowns drift from calibration.
- **The Δ-CIs** are the inferential result: if `trained_vs_untrained` CI excludes 0, learning φ
  significantly moves the open-set endpoint; if it crosses 0, the classical control does not
  significantly beat the untrained kernel on rejection (the expected baseline finding).
- **Expect a LOW rejection rate (~a few %) for the classical baseline.** The control's known
  own-class scores are tiny (Task 6: θ_c ∈ [0.003, 0.064]), so the conformal thresholds are very
  permissive, and skin-lesion unknowns — being visually correlated with the known classes in DINOv2
  space — score above those thresholds and conform. The **`task7_score_diagnostics.csv`** block
  confirms this: if `unknown_max_p50 ≥ theta_max`, the low rejection is the honest consequence of a
  weak, non-discriminative scorer, **not a bug**. This is the null result the quantum scorer (Task 8)
  is designed to beat.

## Smoke test (already passing)

`python scripts/smoke_task7.py` generates schema-correct synthetic data (with a real held-out test
split), runs Task 6 then Task 7 end-to-end: gates green, 54 report rows, 36 bootstrap CIs, primary
endpoint + CIs well-formed. (Synthetic data is clean — orthogonal class centers — so rejection=1.0
and Δ=0.0; the real data will show meaningful values.)
