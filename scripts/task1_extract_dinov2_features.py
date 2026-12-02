#!/usr/bin/env python3
"""
Task 1 — DINOv2 ViT-S/14 frozen-encoder feature extraction
Protocol: Boundary-Aware Quantum Fidelity for Minority Recognition and OOD Rejection
Locked protocol v2.0 (17 Nov 2026), §5.2 ("Frozen encoder (locked)").

WHAT THIS SCRIPT DOES
---------------------
1. Loads DINOv2 ViT-S/14 (`facebook/dinov2-small` — the HF publish name for the ViT-S/14
   checkpoint; the original facebookresearch/dinov2 name is `dinov2_vits14`) in eval() mode.
   NO fine-tuning, NO augmentation.
2. Preprocesses every HAM10000 image deterministically: RGB -> resize 224x224 (bilinear) ->
   ImageNet channel normalization. (Protocol §5.2; "No augmentation in the primary experiment.")
3. Extracts the 384-dim FINAL CLASS TOKEN = last_hidden_state[:, 0, :] (raw, NOT L2-normalized —
   unit normalization belongs to the projection step, §5.3, done in Task 3).
4. Caches features to a single parquet: image_id, lesion_id, dx, dx_code, dx_type, feature[384],
   plus a companion provenance JSON (model commit hash + safetensors sha256) so the encoder is
   auditably frozen, and a resolution audit CSV (clinical-detail-loss proxy).
5. Runs a built-in verification gate and prints a PASS/FAIL report.

PINNED CONSTANTS (protocol §17)
-------------------------------
  Encoder        : DINOv2 ViT-S/14, 384-dim class token
  Image size     : 224 x 224
  Normalization  : ImageNet mean/std (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
  Augmentation   : NONE
  Trainable?     : NO (frozen; eval mode, no_grad)

USAGE
-----
  python task1_extract_dinov2_features.py \
      --metadata /path/to/HAM10000_metadata.tab \
      --image-dirs /path/to/HAM10000_images_part_1 /path/to/HAM10000_images_part_2 \
      --out /path/to/features/dinov2_vits14_ham10000.parquet \
      --batch-size 64

Device is auto-detected (CUDA > MPS > CPU). On one GPU ~2-3 min for 10,015 images;
on CPU ~20-40 min.

LOCKING THE ENCODER (done by default)
-------------------------------------
The script pins DINOv2 ViT-S/14 to commit `ed25f3a31f01632728cabb09d1542f84ab7b0056` of
`facebook/dinov2-small` by DEFAULT, so the encoder is frozen from the very first run. The
provenance JSON records `revision_resolved_commit` + `weights_sha256` (sha256 of
model.safetensors) as the auditable lock — keep provenance.json next to the parquet for the
whole study. To force a different revision (e.g. fall back to latest main), set the env var:

  DINOV2_REVISION=main python task1_extract_dinov2_features.py ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

# Heavy imports inside main() so --help is fast and import errors are reported clearly.

# ---- pinned constants (protocol §17 / §5.2) -----------------------------------
REPO_ID = "facebook/dinov2-small"            # HF publish name for DINOv2 ViT-S/14 (original ckpt name: dinov2_vits14)
DEFAULT_REVISION = os.environ.get(
    "DINOV2_REVISION", "ed25f3a31f01632728cabb09d1542f84ab7b0056"
)  # pinned commit of facebook/dinov2-small (main as of 2026-11); env override allowed
IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
EXPECTED_DIM = 384                            # DINOv2 ViT-S/14 hidden size
EXPECTED_N_IMAGES = 10015                     # HAM10000 canonical image count


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pick_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _is_commit_hash(s) -> bool:
    return isinstance(s, str) and len(s) == 40 and all(c in "0123456789abcdef" for c in s.lower())


def resolve_commit(repo_id: str, revision: str, model_config=None):
    """Resolve the actual commit sha for the loaded model, robustly.

    transformers 5.x no longer populates `config._commit_hash`, so fall back to the HF Hub
    model_info API; if that fails (e.g. offline) and the pinned revision is itself a 40-hex
    commit hash, use it directly — a pinned commit IS the resolved commit.
    """
    resolved = getattr(model_config, "_commit_hash", None) if model_config is not None else None
    if not resolved:
        try:
            from huggingface_hub import model_info
            resolved = getattr(model_info(repo_id, revision=revision), "sha", None)
        except Exception:
            resolved = None
    if not resolved and _is_commit_hash(revision):
        resolved = revision
    return resolved


def build_image_index(image_dirs: list[str]) -> dict[str, str]:
    """Map image_id (file stem, e.g. ISIC_0027419) -> absolute path."""
    index: dict[str, str] = {}
    for d in image_dirs:
        dpath = Path(d)
        if not dpath.exists():
            raise FileNotFoundError(f"image dir not found: {d}")
        for p in dpath.rglob("*"):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png") and p.is_file():
                index[p.stem] = str(p)
    return index


def make_transform():
    """Deterministic preprocessing: RGB -> resize 224x224 -> ImageNet normalize."""
    import torch
    from torchvision import transforms as T
    return T.Compose([
        T.Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=T.InterpolationMode.BILINEAR),
        T.ToTensor(),                                   # [0,1] float32, C×H×W
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def load_model(repo_id: str, revision: str, device: str):
    """Load frozen DINOv2 ViT-S/14 + capture provenance (commit hash + weights sha256)."""
    import torch
    from transformers import AutoModel
    from huggingface_hub import list_repo_files, hf_hub_download

    model = AutoModel.from_pretrained(repo_id, revision=revision)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.to(device)

    resolved_commit = resolve_commit(repo_id, revision, model.config)
    if not resolved_commit:
        print("  [warn] could not resolve commit hash; provenance will record null "
              "(run --fix-provenance after extraction to repair)")
    files = list_repo_files(repo_id, revision=revision)
    st_files = [f for f in files if f.endswith(".safetensors")]
    weights_sha = {}
    for f in st_files:
        local = hf_hub_download(repo_id, f, revision=revision)
        weights_sha[f] = sha256_file(local)

    provenance = {
        "repo_id": repo_id,
        "revision_requested": revision,
        "revision_resolved_commit": resolved_commit,
        "weights_sha256": weights_sha,
        "model_type": type(model).__name__,
        "hidden_size": int(getattr(model.config, "hidden_size", -1)),
        "patch_size": int(getattr(model.config, "patch_size", -1)),
        "image_size": IMAGE_SIZE,
        "image_mean": IMAGENET_MEAN,
        "image_std": IMAGENET_STD,
        "augmentation": "NONE (frozen encoder, eval mode, no_grad)",
        "class_token_source": "last_hidden_state[:, 0, :] (raw, not L2-normalized)",
        "torch_version": torch.__version__,
        "transformers_version": __import__("transformers").__version__,
        "extraction_timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if provenance["hidden_size"] != EXPECTED_DIM:
        print(f"  [warn] hidden_size={provenance['hidden_size']} != expected {EXPECTED_DIM}")
    return model, provenance


def extract_features(model, processor_transform, image_paths: list[str],
                     device: str, batch_size: int) -> np.ndarray:
    import torch
    from tqdm import tqdm
    feats = np.empty((len(image_paths), EXPECTED_DIM), dtype=np.float32)
    buf_imgs, buf_idx = [], []
    def flush():
        if not buf_imgs:
            return
        batch = torch.stack(buf_imgs).to(device)
        out = model(batch)
        cls = out.last_hidden_state[:, 0, :].detach().cpu().numpy().astype(np.float32)
        assert cls.shape == (len(buf_idx), EXPECTED_DIM), f"bad shape {cls.shape}"
        feats[buf_idx] = cls
        buf_imgs.clear(); buf_idx.clear()
    with torch.no_grad():
        for i, p in enumerate(tqdm(image_paths, desc="extract", unit="img")):
            try:
                img = Image.open(p).convert("RGB")
            except Exception as e:
                raise RuntimeError(f"failed to open {p}: {e}") from e
            buf_imgs.append(processor_transform(img)); buf_idx.append(i)
            if len(buf_imgs) == batch_size:
                flush()
        flush()
    return feats


def read_metadata(path: str):
    """Read HAM10000 metadata, auto-detecting the delimiter.

    The Harvard Dataverse file ships as HAM10000_metadata.tab (tab-separated) but is often
    renamed without an extension or converted to CSV. Try sniffer-based auto-detection first,
    then explicit tab, then comma; validate the required columns are present.
    Returns (df, sep_description).
    """
    last_err = None
    for kwargs in (dict(sep=None, engine="python"), dict(sep="\t"), dict(sep=",")):
        try:
            df = pd.read_csv(path, **kwargs)
            if {"lesion_id", "image_id", "dx"}.issubset(df.columns) and df.shape[1] >= 3:
                sep_used = kwargs.get("sep")
                return df, ("auto" if sep_used is None else repr(sep_used))
        except Exception as e:
            last_err = e
    raise ValueError(
        f"could not parse {path} with lesion_id/image_id/dx columns (last error: {last_err})"
    )


def run_extraction(args) -> int:
    import torch
    torch.manual_seed(0)  # eval inference is deterministic; seed kept for completeness
    device = pick_device()
    print(f"[device] {device}")

    print(f"[metadata] {args.metadata}")
    meta, sep_used = read_metadata(args.metadata)
    print(f"  delimiter detected: {sep_used}  shape={meta.shape}")
    need = {"lesion_id", "image_id", "dx"}
    missing = need - set(meta.columns)
    if missing:
        print(f"  [FAIL] metadata missing required columns: {missing}"); return 2
    if "dx_type" not in meta.columns:
        print("  [warn] no dx_type column; filling NaN (ground-truth provenance unknown)")
        meta["dx_type"] = pd.NA
    print(f"  rows={len(meta)}  unique_lesions={meta['lesion_id'].nunique()}  "
          f"unique_images={meta['image_id'].nunique()}")

    print(f"[images] scanning {args.image_dirs}")
    idx = build_image_index(args.image_dirs)
    print(f"  found {len(idx)} image files on disk")

    # align metadata rows to on-disk image paths
    meta = meta.drop_duplicates(subset="image_id").reset_index(drop=True)
    paths, found, missing_imgs = [], 0, []
    for _, r in meta.iterrows():
        iid = str(r["image_id"])
        if iid in idx:
            paths.append(idx[iid]); found += 1
        else:
            paths.append(None); missing_imgs.append(iid)
    print(f"  matched={found}  missing={len(missing_imgs)}")
    if missing_imgs:
        print(f"  [first 5 missing] {missing_imgs[:5]}")
        if args.require_all and len(missing_imgs) > 0:
            print("  [FAIL] --require-all set and images are missing"); return 3

    print(f"[model] {REPO_ID} @ revision={args.revision}")
    model, provenance = load_model(REPO_ID, args.revision, device)
    tfm = make_transform()

    # extract only for matched rows; fill missing rows with NaN sentinel
    present_idx = [i for i, p in enumerate(paths) if p is not None]
    present_paths = [paths[i] for i in present_idx]
    feats_present = extract_features(model, tfm, present_paths, device, args.batch_size)
    feats = np.full((len(meta), EXPECTED_DIM), np.nan, dtype=np.float32)
    for k, i in enumerate(present_idx):
        feats[i] = feats_present[k]

    # resolution audit (clinical-detail-loss proxy, §5.2 "audit whether resizing removes detail")
    res_rows = []
    for i, p in enumerate(paths):
        if p is None:
            res_rows.append((meta.iloc[i]["image_id"], np.nan, np.nan, np.nan)); continue
        with Image.open(p) as im:
            w, h = im.size
        min_dim = min(w, h)
        # downsample ratio: how much the shorter side shrinks to 224
        ratio = min_dim / IMAGE_SIZE if min_dim > 0 else np.nan
        res_rows.append((meta.iloc[i]["image_id"], w, h, ratio))
    res_df = pd.DataFrame(res_rows, columns=["image_id", "orig_w", "orig_h", "short_side_to_224_ratio"])

    # assemble output dataframe
    feat_lists = [feats[i].tolist() for i in range(len(meta))]
    out = pd.DataFrame({
        "image_id": meta["image_id"].values,
        "lesion_id": meta["lesion_id"].values,
        "dx": meta["dx"].values,                       # original lowercase label from source
        "dx_code": meta["dx"].str.upper().values,      # protocol-fold-table convention (NV, MEL, ...)
        "dx_type": meta["dx_type"].values,             # ground-truth provenance (histo/follow_up/consensus/confocal)
        "feature": feat_lists,
    })

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    print(f"[save] parquet -> {out_path}  ({out_path.stat().st_size/1e6:.1f} MB)")

    prov_path = out_path.with_suffix(".provenance.json")
    with open(prov_path, "w") as f:
        json.dump(provenance, f, indent=2)
    print(f"[save] provenance -> {prov_path}")

    res_path = out_path.with_suffix(".resolution_audit.csv")
    res_df.to_csv(res_path, index=False)
    print(f"[save] resolution audit -> {res_path}")

    # feature-matrix fingerprint (reproducibility)
    mat = feats[np.isfinite(feats).all(axis=1)]
    print(f"[fingerprint] feature-matrix sha256 = {hashlib.sha256(mat.tobytes()).hexdigest()}")
    print(f"[fingerprint] n_rows={feats.shape[0]}  n_present={mat.shape[0]}  dim={feats.shape[1]}")

    return 0


def run_verify(args) -> int:
    p = Path(args.out)
    print(f"[verify] {p}")
    fails = []
    if not p.exists():
        print("  [FAIL] parquet missing"); return 1
    df = pd.read_parquet(p)
    prov_path = p.with_suffix(".provenance.json")
    prov = json.load(open(prov_path)) if prov_path.exists() else {}

    # 1. row count
    n = len(df)
    print(f"  rows = {n}  (expected {EXPECTED_N_IMAGES})")
    if n != EXPECTED_N_IMAGES:
        fails.append(f"row count {n} != {EXPECTED_N_IMAGES}")

    # 2. columns
    need_cols = {"image_id", "lesion_id", "dx", "dx_code", "dx_type", "feature"}
    missing = need_cols - set(df.columns)
    if missing: fails.append(f"missing columns {missing}")

    # 3. feature dim + finite
    feats = np.stack(df["feature"].to_list()).astype(np.float32) if n else np.zeros((0,0))
    if feats.shape[1] != EXPECTED_DIM:
        fails.append(f"feature dim {feats.shape[1]} != {EXPECTED_DIM}")
    bad = int(np.sum(~np.isfinite(feats).all(axis=1)))
    print(f"  feature dim = {feats.shape[1]}  rows-with-NaN/Inf = {bad}")
    if bad: fails.append(f"{bad} rows with NaN/Inf features")

    # 4. norms
    norms = np.linalg.norm(feats, axis=1)
    norms = norms[np.isfinite(norms)]
    print(f"  feature norm: min={norms.min():.3f} median={np.median(norms):.3f} max={norms.max():.3f}")
    if norms.min() <= 0: fails.append("zero-norm feature present")

    # 5. image_id uniqueness + matches metadata
    dup = int(df["image_id"].duplicated().sum())
    print(f"  duplicate image_id = {dup}")
    if dup: fails.append(f"{dup} duplicate image_ids")

    # 6. dx distribution
    print("  dx distribution:")
    for dx, c in df["dx"].value_counts().items():
        print(f"    {dx:8s} {c:5d}")

    # 7. provenance (commit + weights sha256) — precise, actionable
    commit = prov.get("revision_resolved_commit")
    sha = prov.get("weights_sha256", {})
    rev_req = prov.get("revision_requested")
    print(f"  provenance: resolved_commit={commit}  revision_requested={rev_req}")
    if sha:
        for fn, h in sha.items():
            print(f"    weights_sha256[{fn}] = {h}")
    else:
        print("    weights_sha256 = (missing)")
    if not sha:
        fails.append("provenance: weights_sha256 missing (no safetensors hash)")
    if not commit:
        if _is_commit_hash(rev_req):
            fails.append(f"provenance: revision_resolved_commit is null — run `--fix-provenance` "
                         f"(revision_requested {rev_req} is a valid commit hash)")
        else:
            fails.append("provenance: revision_resolved_commit missing — run `--fix-provenance` to resolve")

    # 8. lesion group sanity
    print(f"  unique lesion_ids = {df['lesion_id'].nunique()}  (expected ~7470)")

    print()
    if fails:
        print("=== VERIFY: FAIL ===")
        for fl in fails: print(f"  - {fl}")
        return 1
    print("=== VERIFY: PASS ===")
    print("Done signal met: single parquet with (feature[384], image_id, lesion_id, dx, dx_code, dx_type).")
    print("Fold-role / split-role are JOINED in Task 2 (the manifest), not here.")
    return 0


def run_fix_provenance(args) -> int:
    """Repair an existing provenance.json in-place: resolve the commit hash WITHOUT re-extraction
    or model reload. Use when --verify reports null revision_resolved_commit (transformers 5.x
    changed where the commit hash is stored). The weights sha256 is left untouched."""
    p = Path(args.out)
    prov_path = p.with_suffix(".provenance.json")
    print(f"[fix-provenance] {prov_path}")
    if not prov_path.exists():
        print("  [FAIL] provenance.json not found next to the parquet"); return 1
    prov = json.load(open(prov_path))
    repo_id = prov.get("repo_id", REPO_ID)
    revision = prov.get("revision_requested", DEFAULT_REVISION)
    before = prov.get("revision_resolved_commit")
    resolved = resolve_commit(repo_id, revision, model_config=None)
    if not resolved:
        print(f"  [FAIL] could not resolve commit for {repo_id} @ {revision}"); return 2
    prov["revision_resolved_commit"] = resolved
    prov["provenance_repaired_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(prov_path, "w") as f:
        json.dump(prov, f, indent=2)
    print(f"  revision_resolved_commit: {before} -> {resolved}")
    sha = prov.get("weights_sha256", {})
    if sha:
        fn, h = next(iter(sha.items()))
        print(f"  weights_sha256 unchanged: {fn} = {h}")
    print("  [done] now re-run `--verify` to confirm PASS.")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Task 1: DINOv2 ViT-S/14 feature extraction (locked protocol §5.2)")
    ap.add_argument("--metadata", required=False, default="HAM10000_metadata",
                    help="path to HAM10000 metadata (Harvard Dataverse .tab or CSV; delimiter auto-detected)")
    ap.add_argument("--image-dirs", nargs="+", required=False,
                    help="one or more dirs containing ISIC_*.jpg (part_1 and/or part_2)")
    ap.add_argument("--out", required=False, default="dinov2_vits14_ham10000.parquet",
                    help="output parquet path")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--revision", default=DEFAULT_REVISION,
                    help="HF revision/commit to pin (env DINOV2_REVISION overrides). Default: pinned commit ed25f3a... of facebook/dinov2-small.")
    ap.add_argument("--require-all", action="store_true",
                    help="fail if any metadata image is missing on disk")
    ap.add_argument("--verify", action="store_true",
                    help="only run the verification gate on an existing --out parquet (no extraction)")
    ap.add_argument("--fix-provenance", action="store_true",
                    help="repair an existing provenance.json in-place: resolve the commit hash "
                         "without re-extraction (use when --verify reports null revision_resolved_commit)")
    args = ap.parse_args()

    if args.fix_provenance:
        sys.exit(run_fix_provenance(args))
    if args.verify:
        sys.exit(run_verify(args))

    if not args.image_dirs:
        ap.error("--image-dirs is required for extraction (use --verify to check an existing file)")
    sys.exit(run_extraction(args))


if __name__ == "__main__":
    main()
