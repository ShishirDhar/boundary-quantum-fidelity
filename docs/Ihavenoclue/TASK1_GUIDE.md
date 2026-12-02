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
