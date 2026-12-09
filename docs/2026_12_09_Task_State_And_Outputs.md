## Merged Files List
- 1. requirements_task1.txt (410 B)
- 2. TASK1_GUIDE.md (5.5 KB)
- 3. TASK2_GUIDE.md (5.1 KB)
- 4. TASK3_GUIDE.md (3.9 KB)
- 5. TASK4_GUIDE.md (4.1 KB)
- 6. TASK5_GUIDE.md (5.9 KB)
- 7. TASK6_GUIDE.md (5.8 KB)
- 8. TASK7_GUIDE.md (6.6 KB)
- 9. Terminal output.md (26.2 KB)


## 1. requirements_task1.txt

```txt
# Task 1 runtime dependencies
# You very likely already have torch/torchvision/pillow/pandas/numpy from your ResNet18 run.
# Install whatever you are missing, e.g.:
#   pip install -r requirements_task1.txt
#
# CPU-only is fine for extraction; a GPU just makes it ~10x faster.

torch>=2.1
torchvision>=0.16
transformers>=4.36
huggingface_hub>=0.20
pillow>=10.0
pandas>=2.0
pyarrow>=14.0
numpy>=1.24
tqdm>=4.66
```

## 2. TASK1_GUIDE.md

```md
# Task 1 — DINOv2 ViT-S/14 frozen feature extraction

You run this locally; I wrote the code and the verification gate. This is the first real
deliverable of the locked protocol (§5.2). **Do not touch the quantum circuit** — Tasks 1–7
(the classical pipeline) come first; the protocol's own attribution test (RQ4) depends on the
classical baseline being matched before any quantum run.

## What you are producing
A single parquet where each row is one HAM10000 image with:
- `image_id`, `lesion_id`, `dx` (source label, lowercase), `dx_code` (uppercase, e.g. NV/MEL — matches the protocol fold table), `dx_type` (ground-truth provenance: histo / follow_up / consensus / confocal)
- `feature` — the **raw 384-dim DINOv2 ViT-S/14 class token** (`last_hidden_state[:, 0]`). NOT L2-normalized; unit-norm happens in the projection step (Task 3, §5.3).

Plus two companions next to the parquet:
- `.provenance.json` — model commit hash + safetensors sha256 → the encoder is auditably frozen.
- `.resolution_audit.csv` — clinical-detail-loss proxy (§5.2 "audit whether resizing removes detail").

## Files (in `download/`)
- `task1_extract_dinov2_features.py` — the extractor + built-in verification gate
- `requirements_task1.txt` — deps (you likely already have torch/torchvision/pillow/pandas from your ResNet18 run; you may need to add `transformers` + `pyarrow`)

## Setup
You already have the data unpacked and the deps installed. Your layout (from your `tree` dump):

```
data/raw/HAM10000_images_part_1/   (ISIC_*.jpg)
data/raw/HAM10000_images_part_2/   (ISIC_*.jpg)
data/raw/HAM10000_metadata         (NOTE: no file extension)
```

The extractor **auto-detects the metadata delimiter** (tab / CSV / extensionless), so the
extensionless `HAM10000_metadata` file works as-is — no renaming needed. (`dx_type` is treated
as optional; if your metadata lacks it, it's filled with NaN and flagged.)

Assuming you saved the script into your `scripts/` dir, run from your project root:

```bash
python scripts/task1_extract_dinov2_features.py \
    --metadata data/raw/HAM10000_metadata \
    --image-dirs data/raw/HAM10000_images_part_1 data/raw/HAM10000_images_part_2 \
    --out data/processed/dinov2_vits14_ham10000.parquet \
    --batch-size 64
```

From a Jupyter cell, prefix with `!` (one line) or use `subprocess.run([...])`.
Device is auto-detected (CUDA → MPS → CPU). ~2–3 min on one GPU; ~20–40 min on CPU.

## Locking the encoder (already done by default)
The script pins DINOv2 ViT-S/14 to commit `ed25f3a31f01632728cabb09d1542f84ab7b0056` of
`facebook/dinov2-small` by default — the encoder is frozen from the first run, no extra step
needed. The run writes `dinov2_vits14_ham10000.provenance.json` recording
`revision_resolved_commit` + `weights_sha256` (sha256 of `model.safetensors`); that sha256 is
the auditable lock. Keep `provenance.json` next to the parquet for the whole study.

To override (e.g. fall back to latest main):
`DINOV2_REVISION=main python scripts/task1_extract_dinov2_features.py ...`

## Done signal + verification gate
The script ends by printing `=== VERIFY: PASS ===` and a feature-matrix sha256 fingerprint.
Re-check any time without re-extracting:

```bash
python task1_extract_dinov2_features.py --verify --out /path/to/...parquet
```

The gate checks: row count = 10015 · feature dim = 384 · no NaN/Inf · no zero-norm rows ·
no duplicate `image_id` · dx distribution sane · provenance complete (commit + sha256).

## What to paste back to me
1. The `=== VERIFY: PASS ===` block (or any FAIL lines).
2. The contents of `provenance.json` (commit + sha256).
3. The feature-matrix sha256 fingerprint line.
4. The dx distribution + unique `lesion_id` count (should be ~7470).
5. The resolution-audit summary: `short_side_to_224_ratio` min / median / max — so we can
   decide whether the resizing-detail-loss audit needs a clinical eyeball before proceeding.

## Notes / decisions I made (flag any you want changed)
- **Encoder repo-id correction (important):** the script uses `facebook/dinov2-small` — the HF publish name for DINOv2 ViT-S/14 (384-dim, patch 14). The literal id `facebook/dinov2-vits14` does **not exist** on HF and returns a misleading `401 Invalid username or password` (HF masks non-existent repos as auth-required rather than 404). Pinned to commit `ed25f3a31f01632728cabb09d1542f84ab7b0056` by default. The config's `image_size=518` is DINOv2's max training resolution and is **ignored** — preprocessing is locked to 224×224 per §5.2.
- **Fold-role / split-role are NOT assigned here.** They are joined in Task 2 (the manifest). Task 1's job is the feature cache + provenance. This matches the protocol's sequencing (splitting is §4.1, a separate step).
- `dx` stored lowercase (source-faithful); `dx_code` = uppercase to match the protocol's fold table (NV, MEL, BCC, AKIEC, BKL, DF, VASC).
- Preprocessing is done with a **deterministic torchvision pipeline** (RGB → resize 224×224 bilinear → ImageNet mean/std), matching §5.2's "resize 224×224, ImageNet channel normalization" literally. I deliberately did NOT use the HF `AutoImageProcessor`'s resize-and-crop, because that would center-crop and diverge from the locked spec.
- No augmentation, `model.eval()`, `requires_grad_(False)`, `torch.no_grad()` — the encoder is frozen by construction.
- `feature` stored as `float32` (raw class token). If you want a ~50% smaller file I can switch to `float16`, but that changes the fingerprint and slightly perturbs downstream PCA; I kept `float32` for reproducibility unless you say otherwise.
```

## 3. TASK2_GUIDE.md

```md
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

| Fold | Known (learn)        | Aux (side) | Test unknowns (hidden) |
| ---- | -------------------- | ---------- | ---------------------- |
| A    | NV, MEL, BCC, AKIEC  | BKL        | DF, VASC               |
| B    | NV, MEL, BCC, DF     | VASC       | AKIEC, BKL             |
| C    | NV, MEL, AKIEC, VASC | DF         | BCC, BKL               |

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
```

## 4. TASK3_GUIDE.md

```md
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
```

## 5. TASK4_GUIDE.md

```md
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
```

## 6. TASK5_GUIDE.md

```md
# Task 5 — Training the classical control model

This is the first step that actually *trains* something. It's the most involved task so far, so
read this carefully. I wrote the tool, **verified the math against finite-differences to
~1e-8 precision** (which caught and fixed two real bugs), and tested the full pipeline.

## What this step does (plain English)

You're testing whether the study's *boundary-aware* idea actually helps. To know that, you need a
**control**: a simpler, non-quantum model that's identical to the quantum model in every way
*except* it uses a classical scoring rule instead of a quantum circuit. If the quantum model
beats this classical control, you can claim the benefit is specifically quantum — not just "we
trained a model." This step builds and trains that classical control.

**The model (48 trainable parameters):**
- Take a photo's 256-number fingerprint (from Task 3).
- Apply a learnable "diagonal scaling" — the only thing that's trained — controlled by 48 numbers
  (φ), starting at zero (no scaling).
- Compare the scaled fingerprint against the **reference photos** from Task 4 using
  squared-cosine similarity. The closer a photo is to a condition's references, the higher its
  score for that condition.
- The same 48-parameter scaling is applied to both the new photo and the references.

**Two variants, trained separately:**
- **Boundary** (λgap = 0.5): the loss includes the head-vs-tail margin — the study's main idea.
  It pushes the model to tell minority conditions apart from majority ones.
- **No-margin** (λgap = 0): the same model minus the margin. Comparing the two answers
  *"what does the boundary training actually add?"*

## The training procedure (protocol §6)

Each training step shows the model a mini-batch called an **episode**:
- The **fixed reference set** from Task 4 (K photos per condition — the model always sees these).
- Plus **2 "quiz" photos per condition**, freshly sampled each step from the *other* learning
  photos (never the same lesion as a reference — I enforce this).
- The model scores the quiz photos; the loss measures error (+ the margin, for the boundary
  variant). The 48 parameters update via the Adam optimizer.

**Development / checkpoint selection (no peeking at hidden data):**
- Try three learning rates; for each, train up to 1,000 steps, checking accuracy on the **dev
  set** every 10 steps, stopping early after 100 steps with no improvement.
- Pick the best checkpoint by **dev macro-F1**, with a tie-break that favors fewer
  minority→majority errors.
- The hidden/test conditions are **never** used in training or selection.

## What it produces

~36 trained models: 3 folds × {B=20, B=all} × 5 seeds × {boundary, no-margin}. For each: the
trained 48 parameters, the chosen learning rate, dev macro-F1, and tail→head error. It also
reports the **untrained** (φ=0) model — the protocol's "what if we didn't train at all?"
baseline — so you can confirm training actually helps.

Outputs (in `data/processed/classical_control/`):
- `classical_models.npz` — the 48 trained parameters per run, plus the fixed V matrix.
- `classical_dev_report.csv` — per run: lr, step, dev macro-F1, tail→head error, train loss,
  untrained-dev-F1.
- `classical_summary.json` — hyperparameters and config.

Tasks 6 (thresholds) and 7 (final test) load these trained models and score new photos with them.

## Run it

```bash
python scripts/task5_train_classical.py \
    --features data/processed/dinov2_vits14_ham10000.parquet \
    --manifest data/processed/ham10000_manifest.parquet \
    --pca-dir data/processed/pca_models \
    --banks data/processed/prototype_banks.parquet \
    --out-dir data/processed/classical_control
```

Expect ~5–15 minutes for the 36 models. To also run the B=5 budget (secondary), add
`--budgets 5,20,all`.

## What to paste back to me

1. The `=== TASK 5: PASS ===` line (or any error).
2. The **dev macro-F1 aggregate table** it prints (mean over seeds, by fold × B × variant).
3. Whether **trained > untrained** dev F1 (the `untrained_dev_f1` column) — confirms training helps.
4. Whether **boundary dev F1 ≥ no-margin** dev F1 (a first hint at the study's question — though
   the real test is Task 7's held-out-unknown endpoint, not dev F1).
5. Roughly how long it took.

## Honest notes

- **I verified the gradient two ways.** The model's 48 parameters update by gradient descent, and
  I derived that gradient by hand (it's non-trivial — the scaling is applied to both query and
  reference, then renormalized). I checked it against a numerical finite-difference, and the two
  agreed to **~1e-8 relative error**. That check caught **two real bugs** I'd otherwise have
  shipped: (1) the Jacobian divided by `n` one time too many, and (2) the query/reference
  disjointness filter was silently doing nothing (a tuple-vs-string comparison), which would have
  let a quiz photo come from the same lesion as a reference. Both fixed and now covered by tests.
- **Pure numpy, no PyTorch.** Keeps your environment dependency-light and the math fully auditable.
  I implemented Adam and the gradients from scratch. The training scaffold (episodes, dev
  selection, learning-rate search) is written so the **quantum model in Task 8 can reuse it** —
  only the scoring function changes.
- **Reproducibility.** Every run uses deterministic seeds (the V matrix from seed 31415; episode
  sampling from a fixed per-combo seed). Re-running gives identical results.
- **One deliberate scope choice:** the primary endpoint is B=20, and the ablation table needs
  B=20 and B=all, so the default trains those two budgets (36 models). B=5 is optional via the
  flag. Tell me if you want B=5 included by default.
- **The "is it quantum?" question isn't answered here.** This task only trains the classical
  control. The quantum model comes in Task 8, and the actual comparison happens in Task 7's
  held-out-unknown evaluation. Dev F1 here is just for checkpoint selection.
```

## 7. TASK6_GUIDE.md

```md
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
```

## 8. TASK7_GUIDE.md

```md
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
```

## 9. Terminal output.md

```md
python scripts/task1_extract_dinov2_features.py \
    --metadata data/raw/HAM10000_metadata \
    --image-dirs data/raw/HAM10000_images_part_1 data/raw/HAM10000_images_part_2 \
    --out data/processed/dinov2_vits14_ham10000.parquet \
    --batch-size 64
[device] cuda
[metadata] data/raw/HAM10000_metadata
  delimiter detected: auto  shape=(10015, 8)
  rows=10015  unique_lesions=7470  unique_images=10015
[images] scanning ['data/raw/HAM10000_images_part_1', 'data/raw/HAM10000_images_part_2']
  found 10015 image files on disk
  matched=10015  missing=0
[model] facebook/dinov2-small @ revision=ed25f3a31f01632728cabb09d1542f84ab7b0056
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
config.json: 100%|█████████████████████████████████████████████████████████████| 547/547 [00:00<00:00, 2.43MB/s]
model.safetensors: downloading bytes: ██████████████████████████████████████████████████████| 83.7MB, 5.32MB/s  
model.safetensors: reconstructing file: 100%|██████████████████████████████████████| 88.2MB / 88.2MB, 7.16MB/s  
Loading weights: 100%|█████████████████████████████████████████████████████| 223/223 [00:00<00:00, 18374.75it/s]
extract: 100%|██████████████████████████████████████████████████████████| 10015/10015 [01:13<00:00, 135.53img/s]
[save] parquet -> data/processed/dinov2_vits14_ham10000.parquet  (24.0 MB)
[save] provenance -> data/processed/dinov2_vits14_ham10000.provenance.json
[save] resolution audit -> data/processed/dinov2_vits14_ham10000.resolution_audit.csv
[fingerprint] feature-matrix sha256 = 69eb8a95f9099c87bf5b197f28b498e2ff4e8c39ca3a5ad87d1fd9a6c88709ee
[fingerprint] n_rows=10015  n_present=10015  dim=384

 boundary-quantum-fidelity   master !? 
❯ python scripts/task1_extract_dinov2_features.py --verify --out data/processed/dinov2_vits14_ham10000.parquet
[verify] data/processed/dinov2_vits14_ham10000.parquet
  rows = 10015  (expected 10015)
  feature dim = 384  rows-with-NaN/Inf = 0
  feature norm: min=45.651 median=48.947 max=51.635
  duplicate image_id = 0
  dx distribution:
    nv        6705
    mel       1113
    bkl       1099
    bcc        514
    akiec      327
    vasc       142
    df         115
  provenance: commit=None  weights_files=['model.safetensors']
  unique lesion_ids = 7470  (expected ~7470)

=== VERIFY: FAIL ===
  - provenance incomplete (no commit hash or sha256)

==New==

boundary-quantum-fidelity   master !? 
❯ python scripts/task1_extract_dinov2_features.py --fix-provenance --out data/processed/dinov2_vits14_ham10000.parquet
python scripts/task1_extract_dinov2_features.py --verify --out data/processed/dinov2_vits14_ham10000.parquet
[fix-provenance] data/processed/dinov2_vits14_ham10000.provenance.json
  revision_resolved_commit: None -> ed25f3a31f01632728cabb09d1542f84ab7b0056
  weights_sha256 unchanged: model.safetensors = ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1
  [done] now re-run `--verify` to confirm PASS.
[verify] data/processed/dinov2_vits14_ham10000.parquet
  rows = 10015  (expected 10015)
  feature dim = 384  rows-with-NaN/Inf = 0
  feature norm: min=45.651 median=48.947 max=51.635
  duplicate image_id = 0
  dx distribution:
    nv        6705
    mel       1113
    bkl       1099
    bcc        514
    akiec      327
    vasc       142
    df         115
  provenance: resolved_commit=ed25f3a31f01632728cabb09d1542f84ab7b0056  revision_requested=ed25f3a31f01632728cabb09d1542f84ab7b0056
    weights_sha256[model.safetensors] = ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1
  unique lesion_ids = 7470  (expected ~7470)

=== VERIFY: PASS ===
Done signal met: single parquet with (feature[384], image_id, lesion_id, dx, dx_code, dx_type).
Fold-role / split-role are JOINED in Task 2 (the manifest), not here.

==Task 2==
❯ python scripts/task2_build_manifest.py \
    --features data/processed/dinov2_vits14_ham10000.parquet \
    --out data/processed/ham10000_manifest.parquet \
    --seed 20261117
[features] data/processed/dinov2_vits14_ham10000.parquet
  images=10015  lesions=7470  classes=['AKIEC', 'BCC', 'BKL', 'DF', 'MEL', 'NV', 'VASC']
[groups] 7470 lesion-groups across 7 classes
  per-class (groups / images):
    AKIEC   akiec     groups=  228  images=  327
    BCC     bcc       groups=  327  images=  514
    BKL     bkl       groups=  727  images= 1099
    DF      df        groups=   73  images=  115
    MEL     mel       groups=  614  images= 1113
    NV      nv        groups= 5403  images= 6705
    VASC    vasc      groups=   98  images=  142
[manifest] rows=30045  (= 10015 images × 3 folds)

=== GO / NO-GO GATES ===
HARD PASS: G1 (no group overlap) + G2 (no test-unknown leak) + G3 (no cross-fold aux leak).
G4 (ratios) + G5 (cal vacuity): no warnings.

[save] manifest -> data/processed/ham10000_manifest.parquet  (0.2 MB)
[save] summary -> data/processed/ham10000_manifest.summary.json

=== ROLE COUNTS (images) per fold × split_role ===
split_role  adaptation   dev  calibration  test_known  auxiliary_train  auxiliary_dev  test_unknown
fold                                                                                               
A                 4320  1337         1287        1715              770            329           257
B                 4214  1305         1257        1671              101             41          1426
C                 4131  1267         1241        1648               82             33          1613

=== TAIL / HEAD per fold ===
  fold A: tail(𝒯)=['AKIEC', 'BCC']  head(ℋ)=['MEL', 'NV']  test_unknown=['DF', 'VASC']
  fold B: tail(𝒯)=['DF', 'BCC']  head(ℋ)=['MEL', 'NV']  test_unknown=['AKIEC', 'BKL']
  fold C: tail(𝒯)=['VASC', 'AKIEC']  head(ℋ)=['MEL', 'NV']  test_unknown=['BCC', 'BKL']

=== TASK 2: PASS ===
REMAINING AUDIT (recommended follow-up, needs raw images): perceptual-hash near-duplicate scan across partitions (protocol §4.1 'visually similar duplicates across partitions').


===


 boundary-quantum-fidelity   master !? 
❯ python scripts/task3_fit_pca.py \
    --features data/processed/dinov2_vits14_ham10000.parquet \
    --manifest data/processed/ham10000_manifest.parquet \
    --out data/processed/pca_models \
    --pca-dim 256
[features] 10015 images, dim=384
  [A__5__11] n_fit= 3912 groups=3019 cumVar@256=0.9883 reconErr=0.0117 zeroNorm=0
  [A__5__23] n_fit= 3914 groups=3019 cumVar@256=0.9883 reconErr=0.0117 zeroNorm=0
  [A__5__37] n_fit= 3915 groups=3019 cumVar@256=0.9883 reconErr=0.0117 zeroNorm=0
  [A__5__53] n_fit= 3910 groups=3019 cumVar@256=0.9883 reconErr=0.0117 zeroNorm=0
  [A__5__71] n_fit= 3914 groups=3019 cumVar@256=0.9883 reconErr=0.0117 zeroNorm=0
  [A__20__11] n_fit= 3955 groups=3049 cumVar@256=0.9882 reconErr=0.0118 zeroNorm=0
  [A__20__23] n_fit= 3961 groups=3049 cumVar@256=0.9882 reconErr=0.0118 zeroNorm=0
  [A__20__37] n_fit= 3959 groups=3049 cumVar@256=0.9882 reconErr=0.0118 zeroNorm=0
  [A__20__53] n_fit= 3953 groups=3049 cumVar@256=0.9882 reconErr=0.0118 zeroNorm=0
  [A__20__71] n_fit= 3961 groups=3049 cumVar@256=0.9882 reconErr=0.0118 zeroNorm=0
  [A__all__all] n_fit= 4320 groups=3287 cumVar@256=0.9878 reconErr=0.0122 zeroNorm=0
  [B__5__11] n_fit= 3910 groups=3019 cumVar@256=0.9883 reconErr=0.0117 zeroNorm=0
  [B__5__23] n_fit= 3915 groups=3019 cumVar@256=0.9883 reconErr=0.0117 zeroNorm=0
  [B__5__37] n_fit= 3915 groups=3019 cumVar@256=0.9883 reconErr=0.0117 zeroNorm=0
  [B__5__53] n_fit= 3911 groups=3019 cumVar@256=0.9883 reconErr=0.0117 zeroNorm=0
  [B__5__71] n_fit= 3915 groups=3019 cumVar@256=0.9883 reconErr=0.0117 zeroNorm=0
  [B__20__11] n_fit= 3957 groups=3049 cumVar@256=0.9882 reconErr=0.0118 zeroNorm=0
  [B__20__23] n_fit= 3963 groups=3049 cumVar@256=0.9882 reconErr=0.0118 zeroNorm=0
  [B__20__37] n_fit= 3962 groups=3049 cumVar@256=0.9882 reconErr=0.0118 zeroNorm=0
  [B__20__53] n_fit= 3963 groups=3049 cumVar@256=0.9882 reconErr=0.0118 zeroNorm=0
  [B__20__71] n_fit= 3962 groups=3049 cumVar@256=0.9882 reconErr=0.0118 zeroNorm=0
  [B__all__all] n_fit= 4214 groups=3209 cumVar@256=0.9879 reconErr=0.0121 zeroNorm=0
  [C__5__11] n_fit= 3912 groups=3019 cumVar@256=0.9883 reconErr=0.0117 zeroNorm=0
  [C__5__23] n_fit= 3916 groups=3019 cumVar@256=0.9883 reconErr=0.0117 zeroNorm=0
  [C__5__37] n_fit= 3915 groups=3019 cumVar@256=0.9883 reconErr=0.0117 zeroNorm=0
  [C__5__53] n_fit= 3911 groups=3019 cumVar@256=0.9883 reconErr=0.0117 zeroNorm=0
  [C__5__71] n_fit= 3911 groups=3019 cumVar@256=0.9883 reconErr=0.0117 zeroNorm=0
  [C__20__11] n_fit= 3953 groups=3049 cumVar@256=0.9882 reconErr=0.0118 zeroNorm=0
  [C__20__23] n_fit= 3965 groups=3049 cumVar@256=0.9882 reconErr=0.0118 zeroNorm=0
  [C__20__37] n_fit= 3956 groups=3049 cumVar@256=0.9882 reconErr=0.0118 zeroNorm=0
  [C__20__53] n_fit= 3948 groups=3049 cumVar@256=0.9882 reconErr=0.0118 zeroNorm=0
  [C__20__71] n_fit= 3955 groups=3049 cumVar@256=0.9882 reconErr=0.0118 zeroNorm=0
  [C__all__all] n_fit= 4131 groups=3172 cumVar@256=0.9880 reconErr=0.0120 zeroNorm=0

[save] 33 PCA models + selection + report -> data/processed/pca_models
[save] adaptation_training_selection.parquet  (106348 rows)
[save] pca_report.csv

=== PCA REPORT SUMMARY ===
  cum_explained_var_256: min=0.9878 median=0.9882 max=0.9883
  recon_err_rel:         min=0.0117 median=0.0118 max=0.0122
  zero_norm_rejects:     0 (must be 0)
  n_fit_images:          min=3910 max=4320
  B=5 tail groups selected per (fold,seed,class): max=5 (must be <=5)

=== TASK 3: PASS ===
Next: Task 4 (K-medoids prototype banks) and Task 5 (training) read adaptation_training_selection.parquet
      and the matching pca__{fold}__{B}__{seed}.npz to project on demand.

=======

 boundary-quantum-fidelity   master !? 
❯ python scripts/task4_select_prototype_banks.py \
    --features data/processed/dinov2_vits14_ham10000.parquet \
    --manifest data/processed/ham10000_manifest.parquet \
    --pca-dir data/processed/pca_models \
    --selection data/processed/pca_models/adaptation_training_selection.parquet \
    --out data/processed/prototype_banks.parquet
[features] 10015 images; [manifest] 30045 rows; [selection] 106348 rows
  [A__5__11] banks: NV=2/MEL=2/BCC=2/AKIEC=2
  [A__5__23] banks: NV=2/MEL=2/BCC=2/AKIEC=2
  [A__5__37] banks: NV=2/MEL=2/BCC=2/AKIEC=2
  [A__5__53] banks: NV=2/MEL=2/BCC=2/AKIEC=2
  [A__5__71] banks: NV=2/MEL=2/BCC=2/AKIEC=2
  [A__20__11] banks: NV=5/MEL=5/BCC=5/AKIEC=5
  [A__20__23] banks: NV=5/MEL=5/BCC=5/AKIEC=5
  [A__20__37] banks: NV=5/MEL=5/BCC=5/AKIEC=5
  [A__20__53] banks: NV=5/MEL=5/BCC=5/AKIEC=5
  [A__20__71] banks: NV=5/MEL=5/BCC=5/AKIEC=5
  [A__all__all] banks: NV=5/MEL=5/BCC=5/AKIEC=5
  [B__5__11] banks: NV=2/MEL=2/BCC=2/DF=2
  [B__5__23] banks: NV=2/MEL=2/BCC=2/DF=2
  [B__5__37] banks: NV=2/MEL=2/BCC=2/DF=2
  [B__5__53] banks: NV=2/MEL=2/BCC=2/DF=2
  [B__5__71] banks: NV=2/MEL=2/BCC=2/DF=2
  [B__20__11] banks: NV=5/MEL=5/BCC=5/DF=5
  [B__20__23] banks: NV=5/MEL=5/BCC=5/DF=5
  [B__20__37] banks: NV=5/MEL=5/BCC=5/DF=5
  [B__20__53] banks: NV=5/MEL=5/BCC=5/DF=5
  [B__20__71] banks: NV=5/MEL=5/BCC=5/DF=5
  [B__all__all] banks: NV=5/MEL=5/BCC=5/DF=5
  [C__5__11] banks: NV=2/MEL=2/AKIEC=2/VASC=2
  [C__5__23] banks: NV=2/MEL=2/AKIEC=2/VASC=2
  [C__5__37] banks: NV=2/MEL=2/AKIEC=2/VASC=2
  [C__5__53] banks: NV=2/MEL=2/AKIEC=2/VASC=2
  [C__5__71] banks: NV=2/MEL=2/AKIEC=2/VASC=2
  [C__20__11] banks: NV=5/MEL=5/AKIEC=5/VASC=5
  [C__20__23] banks: NV=5/MEL=5/AKIEC=5/VASC=5
  [C__20__37] banks: NV=5/MEL=5/AKIEC=5/VASC=5
  [C__20__53] banks: NV=5/MEL=5/AKIEC=5/VASC=5
  [C__20__71] banks: NV=5/MEL=5/AKIEC=5/VASC=5
  [C__all__all] banks: NV=5/MEL=5/AKIEC=5/VASC=5

[combos] 33 processed; 480 bank entries

=== GO / NO-GO GATES ===
HARD PASS: G1 (no leakage) + G3 (distinct) + G4 (one prespecified image/group).
G2: every class has pool >= K; bank sizes match min(5,⌊B/2⌋) (or 5 for all).
G5: deterministic (re-run of fold A/B=20/seed=11 identical).

[save] prototype_banks -> data/processed/prototype_banks.parquet  (1.7 MB)
[save] summary -> data/processed/prototype_banks.summary.json

=== BANK SIZES (K) by B ===
  B=5  -> K=2 ; B=20 -> K=5 ; B=all -> K=5

=== TASK 4: PASS ===
Next: Task 5 (classical 48-param squared-cosine baseline) loads prototype_banks.parquet


=========

 boundary-quantum-fidelity   master !? 
❯ python scripts/task5_train_classical.py \
    --features data/processed/dinov2_vits14_ham10000.parquet \
    --manifest data/processed/ham10000_manifest.parquet \
    --pca-dir data/processed/pca_models \
    --banks data/processed/prototype_banks.parquet \
    --out-dir data/processed/classical_control
[features] 10015 images; [banks] 480 entries; budgets=['20', 'all']
  [A__20__11__boundary] lr=0.03 step=30 devF1=0.355 the=0.217 (untrained F1=0.347) [1.3s]
  [A__20__11__no_margin] lr=0.01 step=30 devF1=0.351 the=0.337 (untrained F1=0.347) [1.1s]
  [A__20__23__boundary] lr=0.003 step=30 devF1=0.372 the=0.289 (untrained F1=0.360) [0.9s]
  [A__20__23__no_margin] lr=0.003 step=50 devF1=0.367 the=0.289 (untrained F1=0.360) [0.9s]
  [A__20__37__boundary] lr=0.03 step=0 devF1=0.367 the=0.434 (untrained F1=0.364) [0.8s]
  [A__20__37__no_margin] lr=0.003 step=10 devF1=0.366 the=0.434 (untrained F1=0.364) [0.8s]
  [A__20__53__boundary] lr=0.003 step=0 devF1=0.362 the=0.301 (untrained F1=0.362) [0.8s]
  [A__20__53__no_margin] lr=0.01 step=10 devF1=0.363 the=0.301 (untrained F1=0.362) [0.8s]
  [A__20__71__boundary] lr=0.003 step=0 devF1=0.389 the=0.386 (untrained F1=0.389) [0.8s]
  [A__20__71__no_margin] lr=0.003 step=0 devF1=0.389 the=0.386 (untrained F1=0.389) [0.8s]
  [A__all__all__boundary] lr=0.003 step=110 devF1=0.329 the=0.301 (untrained F1=0.310) [1.1s]
  [A__all__all__no_margin] lr=0.01 step=40 devF1=0.325 the=0.325 (untrained F1=0.310) [1.3s]
  [B__20__11__boundary] lr=0.003 step=60 devF1=0.320 the=0.433 (untrained F1=0.315) [1.0s]
  [B__20__11__no_margin] lr=0.03 step=10 devF1=0.332 the=0.433 (untrained F1=0.315) [1.1s]
  [B__20__23__boundary] lr=0.01 step=40 devF1=0.330 the=0.483 (untrained F1=0.320) [1.3s]
  [B__20__23__no_margin] lr=0.003 step=150 devF1=0.327 the=0.500 (untrained F1=0.320) [1.2s]
  [B__20__37__boundary] lr=0.003 step=90 devF1=0.338 the=0.517 (untrained F1=0.315) [1.0s]
  [B__20__37__no_margin] lr=0.003 step=120 devF1=0.333 the=0.517 (untrained F1=0.315) [1.1s]
  [B__20__53__boundary] lr=0.003 step=100 devF1=0.335 the=0.500 (untrained F1=0.328) [1.1s]
  [B__20__53__no_margin] lr=0.003 step=80 devF1=0.334 the=0.517 (untrained F1=0.328) [1.0s]
  [B__20__71__boundary] lr=0.003 step=90 devF1=0.368 the=0.517 (untrained F1=0.355) [1.0s]
  [B__20__71__no_margin] lr=0.003 step=120 devF1=0.368 the=0.483 (untrained F1=0.355) [1.1s]
  [B__all__all__boundary] lr=0.003 step=0 devF1=0.326 the=0.533 (untrained F1=0.326) [0.8s]
  [B__all__all__no_margin] lr=0.003 step=10 devF1=0.327 the=0.517 (untrained F1=0.326) [0.8s]
  [C__20__11__boundary] lr=0.003 step=0 devF1=0.366 the=0.306 (untrained F1=0.366) [0.8s]
  [C__20__11__no_margin] lr=0.003 step=10 devF1=0.366 the=0.306 (untrained F1=0.366) [0.8s]
  [C__20__23__boundary] lr=0.01 step=10 devF1=0.343 the=0.224 (untrained F1=0.325) [1.1s]
  [C__20__23__no_margin] lr=0.01 step=30 devF1=0.345 the=0.184 (untrained F1=0.325) [1.0s]
  [C__20__37__boundary] lr=0.003 step=60 devF1=0.386 the=0.306 (untrained F1=0.385) [1.0s]
  [C__20__37__no_margin] lr=0.01 step=10 devF1=0.384 the=0.306 (untrained F1=0.385) [0.9s]
  [C__20__53__boundary] lr=0.03 step=0 devF1=0.352 the=0.286 (untrained F1=0.343) [0.8s]
  [C__20__53__no_margin] lr=0.01 step=0 devF1=0.352 the=0.286 (untrained F1=0.343) [0.8s]
  [C__20__71__boundary] lr=0.03 step=0 devF1=0.358 the=0.306 (untrained F1=0.355) [0.9s]
  [C__20__71__no_margin] lr=0.03 step=0 devF1=0.354 the=0.306 (untrained F1=0.355) [0.8s]
  [C__all__all__boundary] lr=0.03 step=0 devF1=0.344 the=0.224 (untrained F1=0.341) [0.8s]
  [C__all__all__no_margin] lr=0.01 step=0 devF1=0.342 the=0.224 (untrained F1=0.341) [0.8s]

[save] 36 models -> data/processed/classical_control/classical_models.npz
[save] classical_dev_report.csv ; classical_summary.json

=== DEV MACRO-F1 (mean over seeds) by fold×B×variant ===
                    dev_macro_f1  tail_to_head_err  untrained_dev_f1
fold B   variant                                                    
A    20  boundary          0.369             0.325             0.364
         no_margin         0.367             0.349             0.364
     all boundary          0.329             0.301             0.310
         no_margin         0.325             0.325             0.310
B    20  boundary          0.338             0.490             0.327
         no_margin         0.339             0.490             0.327
     all boundary          0.326             0.533             0.326
         no_margin         0.327             0.517             0.326
C    20  boundary          0.361             0.286             0.355
         no_margin         0.360             0.278             0.355
     all boundary          0.344             0.224             0.341
         no_margin         0.342             0.224             0.341

=== TASK 5: PASS ===
Next: Task 6 (conformal thresholds) loads classical_models.npz + banks; Task 7 (held-out-unknown eval) computes the primary endpoint.


==========


❯ python scripts/task6_fit_conformal.py \
    --features data/processed/dinov2_vits14_ham10000.parquet \
    --manifest  data/processed/ham10000_manifest.parquet \
    --pca-dir   data/processed/pca_models \
    --banks     data/processed/prototype_banks.parquet \
    --classical-models data/processed/classical_control/classical_models.npz \
    --alpha 0.10 --out-dir data/processed/conformal
  [A__20__11__boundary] vac=0.015 meanSet=2.70 cov=0.918 θ∈[0.026,0.060]
  [A__20__11__no_margin] vac=0.026 meanSet=2.90 cov=0.918 θ∈[0.019,0.056]
  [A__20__23__boundary] vac=0.017 meanSet=3.17 cov=0.918 θ∈[0.018,0.035]
  [A__20__23__no_margin] vac=0.017 meanSet=3.13 cov=0.918 θ∈[0.017,0.038]
  [A__20__37__boundary] vac=0.036 meanSet=3.17 cov=0.918 θ∈[0.020,0.042]
  [A__20__37__no_margin] vac=0.035 meanSet=3.19 cov=0.918 θ∈[0.020,0.042]
  [A__20__53__boundary] vac=0.030 meanSet=3.13 cov=0.918 θ∈[0.020,0.060]
  [A__20__53__no_margin] vac=0.027 meanSet=3.12 cov=0.918 θ∈[0.019,0.064]
  [A__20__71__boundary] vac=0.020 meanSet=3.16 cov=0.918 θ∈[0.020,0.043]
  [A__20__71__no_margin] vac=0.020 meanSet=3.16 cov=0.918 θ∈[0.020,0.043]
  [A__all__all__boundary] vac=0.018 meanSet=3.14 cov=0.918 θ∈[0.018,0.052]
  [A__all__all__no_margin] vac=0.021 meanSet=3.18 cov=0.918 θ∈[0.021,0.063]
  [B__20__11__boundary] vac=0.012 meanSet=3.05 cov=0.933 θ∈[0.016,0.036]
  [B__20__11__no_margin] vac=0.016 meanSet=3.06 cov=0.933 θ∈[0.016,0.026]
  [B__20__23__boundary] vac=0.001 meanSet=3.27 cov=0.933 θ∈[0.006,0.025]
  [B__20__23__no_margin] vac=0.000 meanSet=3.35 cov=0.933 θ∈[0.007,0.025]
  [B__20__37__boundary] vac=0.002 meanSet=3.39 cov=0.933 θ∈[0.010,0.030]
  [B__20__37__no_margin] vac=0.005 meanSet=3.40 cov=0.933 θ∈[0.010,0.031]
  [B__20__53__boundary] vac=0.018 meanSet=3.37 cov=0.933 θ∈[0.017,0.033]
  [B__20__53__no_margin] vac=0.015 meanSet=3.39 cov=0.933 θ∈[0.017,0.035]
  [B__20__71__boundary] vac=0.017 meanSet=3.06 cov=0.933 θ∈[0.016,0.035]
  [B__20__71__no_margin] vac=0.016 meanSet=2.97 cov=0.933 θ∈[0.016,0.035]
  [B__all__all__boundary] vac=0.027 meanSet=3.42 cov=0.933 θ∈[0.019,0.032]
  [B__all__all__no_margin] vac=0.022 meanSet=3.40 cov=0.933 θ∈[0.018,0.033]
  [C__20__11__boundary] vac=0.000 meanSet=3.32 cov=0.939 θ∈[0.003,0.049]
  [C__20__11__no_margin] vac=0.000 meanSet=3.32 cov=0.939 θ∈[0.003,0.050]
  [C__20__23__boundary] vac=0.009 meanSet=3.49 cov=0.939 θ∈[0.017,0.030]
  [C__20__23__no_margin] vac=0.008 meanSet=3.25 cov=0.939 θ∈[0.016,0.032]
  [C__20__37__boundary] vac=0.027 meanSet=2.78 cov=0.939 θ∈[0.018,0.048]
  [C__20__37__no_margin] vac=0.033 meanSet=2.85 cov=0.939 θ∈[0.019,0.046]
  [C__20__53__boundary] vac=0.015 meanSet=3.19 cov=0.939 θ∈[0.017,0.063]
  [C__20__53__no_margin] vac=0.013 meanSet=3.24 cov=0.939 θ∈[0.017,0.063]
  [C__20__71__boundary] vac=0.024 meanSet=3.12 cov=0.939 θ∈[0.020,0.055]
  [C__20__71__no_margin] vac=0.024 meanSet=3.10 cov=0.939 θ∈[0.020,0.059]
  [C__all__all__boundary] vac=0.028 meanSet=3.04 cov=0.939 θ∈[0.020,0.051]
  [C__all__all__no_margin] vac=0.030 meanSet=3.01 cov=0.939 θ∈[0.019,0.058]

[save] 36 combos × thresholds -> data/processed/conformal/conformal_thresholds.npz
[save] conformal_report.csv ; conformal_summary.json

=== CALIBRATION DIAGNOSTICS (mean over seeds) by fold×B×variant ===
                    mean_coverage  vacuity_cal  mean_set_size
fold B   variant                                             
A    20  boundary           0.919        0.024          3.067
         no_margin          0.919        0.025          3.102
     all boundary           0.918        0.018          3.135
         no_margin          0.918        0.021          3.177
B    20  boundary           0.933        0.010          3.229
         no_margin          0.933        0.010          3.234
     all boundary           0.933        0.027          3.422
         no_margin          0.933        0.022          3.399
C    20  boundary           0.939        0.015          3.182
         no_margin          0.939        0.016          3.150
     all boundary           0.939        0.028          3.039
         no_margin          0.939        0.030          3.011
G1 PASS [fold A] calibration disjoint from adaptation+dev (985 groups)
G1 PASS [fold B] calibration disjoint from adaptation+dev (962 groups)
G1 PASS [fold C] calibration disjoint from adaptation+dev (951 groups)

=== TASK 6: PASS ===  (36 combos, α=0.1, mean vacuity_cal=0.018)
Next: Task 7 (held-out-unknown eval) loads conformal_thresholds.npz + classical_models.npz + banks;


================


 boundary-quantum-fidelity   master !? 
❯ python scripts/task7_eval_openset.py \
    --features data/processed/dinov2_vits14_ham10000.parquet \
    --manifest  data/processed/ham10000_manifest.parquet \
    --pca-dir   data/processed/pca_models \
    --banks     data/processed/prototype_banks.parquet \
    --classical-models data/processed/classical_control/classical_models.npz \
    --conformal-thresholds data/processed/conformal/conformal_thresholds.npz \
    --alpha 0.10 --n-boot 2000 --out-dir data/processed/eval_openset
  [A/20/11] bnd-trained: F1=0.384 rej=0.047 | untr: F1=0.348 rej=0.058 (n_k=1315 n_u=171)
  [A/20/23] bnd-trained: F1=0.367 rej=0.035 | untr: F1=0.358 rej=0.047 (n_k=1315 n_u=171)
  [A/20/37] bnd-trained: F1=0.370 rej=0.094 | untr: F1=0.360 rej=0.082 (n_k=1315 n_u=171)
  [A/20/53] bnd-trained: F1=0.375 rej=0.058 | untr: F1=0.375 rej=0.058 (n_k=1315 n_u=171)
  [A/20/71] bnd-trained: F1=0.393 rej=0.047 | untr: F1=0.392 rej=0.047 (n_k=1315 n_u=171)
  [A/all/all] bnd-trained: F1=0.342 rej=0.047 | untr: F1=0.348 rej=0.053 (n_k=1315 n_u=171)
  [B/20/11] bnd-trained: F1=0.374 rej=0.018 | untr: F1=0.350 rej=0.025 (n_k=1284 n_u=955)
  [B/20/23] bnd-trained: F1=0.360 rej=0.001 | untr: F1=0.331 rej=0.010 (n_k=1284 n_u=955)
  [B/20/37] bnd-trained: F1=0.353 rej=0.002 | untr: F1=0.351 rej=0.003 (n_k=1284 n_u=955)
  [B/20/53] bnd-trained: F1=0.351 rej=0.017 | untr: F1=0.356 rej=0.023 (n_k=1284 n_u=955)
  [B/20/71] bnd-trained: F1=0.401 rej=0.016 | untr: F1=0.400 rej=0.017 (n_k=1284 n_u=955)
  [B/all/all] bnd-trained: F1=0.373 rej=0.023 | untr: F1=0.372 rej=0.022 (n_k=1284 n_u=955)
  [C/20/11] bnd-trained: F1=0.356 rej=0.000 | untr: F1=0.357 rej=0.000 (n_k=1269 n_u=1054)
  [C/20/23] bnd-trained: F1=0.343 rej=0.006 | untr: F1=0.334 rej=0.015 (n_k=1269 n_u=1054)
  [C/20/37] bnd-trained: F1=0.389 rej=0.038 | untr: F1=0.386 rej=0.039 (n_k=1269 n_u=1054)
  [C/20/53] bnd-trained: F1=0.365 rej=0.013 | untr: F1=0.354 rej=0.013 (n_k=1269 n_u=1054)
  [C/20/71] bnd-trained: F1=0.378 rej=0.026 | untr: F1=0.380 rej=0.028 (n_k=1269 n_u=1054)
  [C/all/all] bnd-trained: F1=0.363 rej=0.030 | untr: F1=0.359 rej=0.034 (n_k=1269 n_u=1054)

[save] task7_test_report.csv (54 rows); task7_bootstrap_cis.csv (36 rows)
[save] task7_primary_endpoint.json ; task7_summary.json

=== PRIMARY ENDPOINT: boundary-trained unknown rejection rate (mean over seeds) ===
fold   B     mean      std
   A  20 0.056140 0.022498
   A all 0.046784      NaN
   B  20 0.010681 0.008357
   B all 0.023037      NaN
   C  20 0.016509 0.015351
   C all 0.030361      NaN

overall mean = 0.0287
trained-vs-untrained Δ (mean) = -0.0032  CI=[-0.0121, 0.0052]
boundary-vs-no_margin Δ (mean) = -0.0019  CI=[-0.008, 0.0041]

=== SCORE DIAGNOSTICS (boundary-trained, mean over seeds) — why rejection is what it is ===
  known own-class score  vs  unknown max-over-classes score  vs  threshold θ_c=1-τ_c
fold   B  known_own_p50  known_own_p90  unknown_max_p50  unknown_max_p90  theta_med  theta_max  unknown_above_theta_max
   A  20         0.0876         0.1757           0.0812           0.1556     0.0273     0.0480                   0.7520
   A all         0.0848         0.1694           0.0775           0.1482     0.0298     0.0518                   0.7193
   B  20         0.0702         0.1425           0.0820           0.1385     0.0225     0.0316                   0.9326
   B all         0.0936         0.1871           0.1039           0.1725     0.0309     0.0323                   0.9623
   C  20         0.0889         0.1735           0.1022           0.1929     0.0269     0.0490                   0.8535
   C all         0.0936         0.1865           0.1115           0.2154     0.0333     0.0510                   0.8748
  → if unknown_max_p50 ≥ theta_max, most unknowns conform to ≥1 class → low rejection is REAL
    (weak control: known own-class scores are tiny ⇒ θ_c tiny ⇒ correlated skin-lesion unknowns conform).
G1 PASS [fold A] test disjoint from adapt+dev+cal+aux (1486 test groups)
G1 PASS [fold B] test disjoint from adapt+dev+cal+aux (2239 test groups)
G1 PASS [fold C] test disjoint from adapt+dev+cal+aux (2323 test groups)
G3 PASS decision in nonconformity form (1-S)≤τ (matches Task 6 fix)
G4 PASS score via task5.score_all + same PCA projection (G5 in Task 6 guide)

=== TASK 7: PASS ===  (primary endpoint = 0.0287, α=0.1, n_boot=2000)

```
