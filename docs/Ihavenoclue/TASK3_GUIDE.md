# Task 3 — Compressing the fingerprints (PCA to 256 numbers)

You run this locally. I wrote the tool and tested it on fake data. This step is short and
mostly automatic, but it has one locked rule that matters a lot.

## What this step does (plain English)

Each photo currently has a **384-number fingerprint** from the AI vision model (Task 1).
The study needs those compressed down to **256 numbers** — partly because the quantum circuit
takes 256 inputs, partly to drop noise. This is the second compression: 384 → 256.

The compression method (PCA — "find the 256 most informative directions") has to be **learned
from the learning photos only**, for one specific combination of choices at a time:
- which fold (A / B / C),
- which label budget **B** (5 / 20 / all — see below),
- which subsample seed (one of 11, 23, 37, 53, 71).

**The locked rule:** the compression must never be fit on tuning, calibration, test, or hidden
photos. If it were, information from the final test would leak into the representation and
silently inflate the results. My tool checks this and aborts if any non-learning photo sneaks in.

## The label budget (B), in plain terms

For the minority ("tail") conditions, the study simulates having very few labeled examples:
- **B = 5** → pretend only 5 photo-groups per minority condition are available for learning.
- **B = 20** → 20 groups. (This is the main, confirmatory setting.)
- **B = all** → use all available learning groups (no budget limit).

The common ("head") conditions always use all their learning groups. The B-subsample is drawn
with the locked seeds {11, 23, 37, 53, 71}, so it's reproducible.

## What this produces

For every **combination** of (fold × B × seed) — 33 combinations total — the tool saves:

1. **A PCA model** (the 256 directions + the centering) — one small file per combo.
2. **The shared "learning set" file** (`adaptation_training_selection.parquet`) — which
   photo-groups are in the learning set for each combo. This is reused by Task 4 (picking
   reference photos) and Task 5 (training), so all three steps agree on what the model
   actually saw.
3. **A report** (`pca_report.csv`) — for each combo: how many photos fit the compression,
   how much variance the 256 numbers retain, the reconstruction error, and zero-norm rejects.

## Run it

```bash
python scripts/task3_fit_pca.py \
    --features data/processed/dinov2_vits14_ham10000.parquet \
    --manifest data/processed/ham10000_manifest.parquet \
    --out data/processed/pca_models \
    --pca-dim 256
```

## What to paste back to me

1. The `=== TASK 3: PASS ===` line (or any error).
2. The **PCA report summary** block it prints (the min/median/max of cumulative explained
   variance and reconstruction error).
3. The `B=5 tail groups selected ... max=` line (must be ≤ 5).
4. The `zero_norm_rejects` total (must be 0).
5. `n_fit_images` min and max — I want to confirm the smallest fit set (B=5) is still well
   above 256, so the 256-dim compression is sound.

## Honest notes

- **On your real data, B=5 is fine.** The smallest fit set is fold A with B=5: NV + MEL
  learning photos alone are ~3,900 images, far above the 256 needed. (My fake-data test was
  tiny and tripped that limit at first; I added a guard that now refuses to run if a fit set
  is too small, rather than silently producing a broken compression.)
- **Why 33 models, not 1:** the compression depends on which photos are in the learning set,
  and that changes with fold, B, and seed — so each combo gets its own. Tasks 4–7 load the
  matching one.
- **One thing I deferred:** the protocol also asks to compare this 256-dim compression against
  using all 384 numbers (an "information loss" check). That's a secondary ablation — I'll fold
  it into Task 5's classical baseline, where the comparison is meaningful, rather than run it
  here for its own sake. Tell me if you'd rather see it now.
