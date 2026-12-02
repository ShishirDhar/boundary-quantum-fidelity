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
