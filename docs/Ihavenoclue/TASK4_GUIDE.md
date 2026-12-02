# Task 4 — Picking the reference photos (prototype banks)

You run this locally. I wrote the tool, verified the math on a hand-computed example, and
tested the full pipeline on synthetic data.

## What this step does (plain English)

The model works by comparing a new photo against a small set of **reference photos** for each
condition — like a doctor keeping a few textbook examples of each disease and asking "which set
does this new photo resemble most?" This step picks those reference photos.

The number of references per condition, **K**, depends on the label budget:
- **B = 5** → **2** reference photos per condition.
- **B = 20** → **5** references. (Main setting.)
- **B = all** → **5** references.

Same K for every condition within a run.

**How it picks them:** a clustering method called K-medoids (specifically the PAM algorithm —
"build" then "swap") that finds the **most spread-out, diverse** reference photos within the
learning set. The point is to represent each condition's *variety*, not grab a cluster of
near-duplicates. Distances are measured on the 256-number compressed fingerprints from Task 3.
One **official photo per lesion group** is used (the same "prespecified" one from Task 2), and
ties are broken by group ID so the result is fully reproducible.

## The locked rule (and the check that enforces it)

References must come **only from the learning photos** for that exact combination of
(fold, B, seed) — never from tuning, calibration, test, or hidden photos. If anything leaks in,
the tool aborts and writes nothing. The reference set is **fixed** once picked: the same set is
used for tuning, calibration, *and* final testing — it does not change.

## What it produces

One file, `prototype_banks.parquet` — for every (fold × B × seed) combo and each of the 4 known
conditions, the K reference photo-groups, their official image, and both fingerprints (the
original 384-number and the compressed 256-number). Plus a summary JSON with a diversity report
per condition.

Tasks 5 (training), 6 (thresholds), and 7 (final test) all load this same reference set.

## Run it

```bash
python scripts/task4_select_prototype_banks.py \
    --features data/processed/dinov2_vits14_ham10000.parquet \
    --manifest data/processed/ham10000_manifest.parquet \
    --pca-dir data/processed/pca_models \
    --selection data/processed/pca_models/adaptation_training_selection.parquet \
    --out data/processed/prototype_banks.parquet
```

Expect roughly 1–3 minutes: the common condition NV has ~2,700 learning groups, and PAM runs on
it 33 times (once per combo). The minority conditions are tiny and finish instantly.

## What to paste back to me

1. The `=== TASK 4: PASS ===` line (or any hard fail).
2. The bank-size line it prints per combo (e.g. `banks: NV=5 MEL=5 BCC=5 AKIEC=5`).
3. Any **G2 report** lines (a condition whose learning pool was smaller than K — shouldn't
   happen on your data, but tell me if it does).
4. The `G5: deterministic` line.
5. From `summary.json`: the diversity numbers (mean pairwise medoid distance) for one fold's
   tail classes at B=20 — I want to confirm the references are genuinely spread out, not
   collapsing.

## Honest notes

- **I verified the PAM math by hand.** Before trusting it on your data, I ran it on a tiny
  known case: five points on a line at positions 0, 1, 2, 3, 10, asking for 2 references. PAM
  correctly picked positions 2 and 10 — the spread that minimizes total distance — exactly
  matching the hand-computed answer. The full pipeline test (480 banks across 33 combos) then
  confirmed no leakage, distinct references, the prespecified-image rule, determinism, and
  spread-out medoids.
- **No quantum here.** The protocol is explicit that references are stored as plain feature
  vectors, not quantum states. The quantum part (Task 8) comes much later and reuses these same
  references.
- **The "two query groups per class" rule** (for training episodes) is a Task 5 concern, not
  Task 4. Task 4 only fixes the support/reference bank; Task 5 will sample the queries and make
  sure a query never comes from the same lesion as a reference.
