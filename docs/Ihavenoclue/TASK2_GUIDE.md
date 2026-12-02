# Task 2 — Splitting the data into folds (the manifest)

You run this locally. I wrote the tool and the automatic checks. This is the step where
mistakes quietly creep in, so it's built to **yell loudly and write nothing** if anything leaks.

## What this step actually does (plain English)

Your dataset has 10,015 skin photos across 7 condition types. The study needs each photo
assigned to a job: **learning**, **tuning**, **calibrating**, or **final testing** — and some
conditions are deliberately hidden entirely, to test the "I don't recognize this" skill.

The protocol locks this into **3 folds (A, B, C)**. Each fold divides the 7 types into:

- **4 "known" types** the model is allowed to learn.
- **1 "auxiliary" type** held back for optional side experiments (the main method never sees it).
- **2 "test-unknown" types** completely hidden until the very end, used only to test rejection.

| Fold | Known (learn) | Aux (side) | Test unknowns (hidden) |
|---|---|---|---|
| A | NV, MEL, BCC, AKIEC | BKL | DF, VASC |
| B | NV, MEL, BCC, DF | VASC | AKIEC, BKL |
| C | NV, MEL, AKIEC, VASC | DF | BCC, BKL |

Within each **known** type, the photo-groups are split **50/15/15/20** into
learning / tuning / calibrating / final-testing. Splits are done by **lesion group**
(every photo of the same lesion stays together), using the locked seed `20261117`.

The 2 rarest of the 4 known types in each fold are called **tail** (the minorities we care
about); the other 2 are **head**. That assignment is figured out from the *learning* counts
only, before any sub-sampling.

## What you produce

One file, `ham10000_manifest.parquet` — a table with one row **per photo per fold**
(10,015 × 3 = 30,045 rows). Each row says, for that photo in that fold:

- which photo (`image_id`), which lesion (`lesion_id`), which condition (`dx`, `dx_code`)
- which fold (A/B/C)
- the condition's role that fold: `known` / `aux_unknown` / `test_unknown`
- the photo's job: `adaptation` / `dev` / `calibration` / `test_known` / `auxiliary_train` / `auxiliary_dev` / `test_unknown`
- whether its condition is tail or head that fold (`is_tail`, `is_head`)
- a flag picking one "official" photo per group for calibrating/testing (`prespecified_image_in_group`)

Plus `ham10000_manifest.summary.json` — the tail/head sets per fold and the check results.

Later steps (3–7) read this file to know what's what. They never re-split.

## The automatic checks

| Check | What it catches | If it trips |
|---|---|---|
| **G1** group overlap | a lesion's photos split across two jobs in one fold | **STOP — write nothing** |
| **G2** test-unknown leak | a hidden condition's photos appear anywhere they shouldn't | **STOP — write nothing** |
| **G3** cross-fold aux leak | a side-experiment condition leaks into a fold where it's supposed to be hidden | **STOP — write nothing** |
| **G4** ratios | per-type job fractions vs 50/15/15/20 (and aux 70/30) | report only |
| **G5** calibration too thin | a known type with fewer than 9 calibrating groups (a future-step risk) | report only |

G1, G2, G3 are the protocol's hard stop-the-line gates. If any fires, **stop and tell me** —
don't patch around it.

## Run it

```bash
python scripts/task2_build_manifest.py \
    --features data/processed/dinov2_vits14_ham10000.parquet \
    --out data/processed/ham10000_manifest.parquet \
    --seed 20261117
```

## What to paste back to me

1. The `=== TASK 2: PASS ===` line (or any hard fail).
2. The **role-counts table** it prints (photos per fold × job).
3. The **tail/head per fold** block it prints.
4. Any **G4/G5 reports** (especially G5 — tell me which known types have fewer than 9
   calibrating groups).
5. From `summary.json`: the tail/head sets for one fold, so I can confirm they match the
   protocol's "2 rarest known types" rule.

## Honest notes

- **Patient-level independence is unverified.** HAM10000's metadata has only a partial patient
  ID, so I grouped by `lesion_id` (each lesion is its own group). The protocol allows this but
  requires stating it openly — which this does, in the summary file and here.
- **No B-subsampling here.** The "label budget" step (B = 5 / 20 / all, picking a few examples
  per minority type) happens later at training time, using its own locked seeds. This manifest
  only carries the full learning role, so B can be drawn reproducibly later.
- **One correction I owe you:** my first version of this tool got the fold structure wrong
  (it held out one type at a time and kept six known, instead of 4 known + 1 aux + 2 hidden).
  I rebuilt it from the actual protocol (§4.1) and smoke-tested it on synthetic data: the
  gates pass, the splits land at 50/15/15/20 and 70/30, and tail/head follows the
  "2 rarest known" rule.
- **Remaining audit (needs the raw images, not just the fingerprints):** a near-duplicate scan
  across partitions — the protocol asks to catch visually similar photos that slipped into both
  the learning and hidden sets. That's a separate small step we can do next if you want.
