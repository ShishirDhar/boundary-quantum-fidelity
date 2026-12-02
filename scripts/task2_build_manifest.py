#!/usr/bin/env python3
"""
Task 2 — HAM10000 group-level fold manifest (open-set, few-shot)
Protocol §4.1 (Data, task and split design), §4.2 (low-label protocol), §17 (pinned constants).

THE FOLD TABLE (locked, protocol §4.1) — 7 classes split per fold into 4 known + 1 aux + 2 test-unknown:
    Fold A: known = NV, MEL, BCC, AKIEC   aux = BKL    test_unknown = DF, VASC
    Fold B: known = NV, MEL, BCC, DF      aux = VASC   test_unknown = AKIEC, BKL
    Fold C: known = NV, MEL, AKIEC, VASC  aux = DF     test_unknown = BCC, BKL
A category that is auxiliary in one fold must NEVER appear in the model/tuning of a fold where
it is a test unknown (the table satisfies this by construction; we assert it anyway).

WITHIN each known class, lesion groups are split 50/15/15/20 -> adaptation / dev / calibration /
test_known, seed 20261117, preserving groups (ONE split per class, reused across folds where it
is known). Use ONE prespecified image per group for calibration and testing; the full group
mapping is retained for audit.
The auxiliary-unknown class is split 70/30 -> auxiliary_train / auxiliary_dev (ONLY for optional
extra-data comparators; the primary method uses NO auxiliary data).
The two test-unknown classes are held out ENTIRELY -> test_unknown (never in adapt/dev/cal/aux).

TAIL/HEAD (§4.2): per fold, the 2 known classes with the fewest adaptation-training GROUPS
(before B-subsampling, training counts only) are 𝒯 (tail); the other 2 known are ℋ (head).
Tie-break by dx_code ascending. B ∈ {5,20,all} subsampling of the tail adaptation groups happens
at TRAINING time (Task 5) with seeds {11,23,37,53,71}; the manifest only carries the full
adaptation role, so B can be drawn reproducibly later.

GO / NO-GO GATES:
  G1  group overlap      — HARD: a lesion_id in >1 split_role within a fold.
  G2  test-unknown leak  — HARD: test-unknown class images anywhere but test_unknown; no known/aux image labelled test_unknown.
  G3  cross-fold aux leak— HARD: a class that is aux in one fold never appears as known/train in a fold where it is test-unknown.
  G4  ratio sanity       — REPORT: per known class ~50/15/15/20, per aux class ~70/30 (tol 0.08; small classes <50 groups reported only).
  G5  calibration vacuity— REPORT: known classes with <9 calibration groups (Task 6 risk).
If G1/G2/G3 fail, no manifest is written.

USAGE
-----
  python scripts/task2_build_manifest.py \
      --features data/processed/dinov2_vits14_ham10000.parquet \
      --out data/processed/ham10000_manifest.parquet \
      --seed 20261117
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

SEED_DEFAULT = 20261117
# locked fold table (protocol §4.1)
FOLD_TABLE = {
    "A": {"known": ["NV", "MEL", "BCC", "AKIEC"], "aux": "BKL",  "test_unknown": ["DF", "VASC"]},
    "B": {"known": ["NV", "MEL", "BCC", "DF"],    "aux": "VASC", "test_unknown": ["AKIEC", "BKL"]},
    "C": {"known": ["NV", "MEL", "AKIEC", "VASC"],"aux": "DF",   "test_unknown": ["BCC", "BKL"]},
}
KNOWN_RATIOS = (0.50, 0.15, 0.15, 0.20)   # adaptation, dev, calibration, test_known
KNOWN_ROLES  = ("adaptation", "dev", "calibration", "test_known")
AUX_RATIOS   = (0.70, 0.30)               # auxiliary_train, auxiliary_dev
AUX_ROLES    = ("auxiliary_train", "auxiliary_dev")
CAL_VACUITY_MIN_GROUPS = 9
RATIO_TOL = 0.08
SMALL_CLASS_GROUPS = 50


def load_features(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    need = {"image_id", "lesion_id", "dx", "dx_code"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"features parquet missing columns {missing}: {path}")
    return df[["image_id", "lesion_id", "dx", "dx_code"]].copy()


def build_group_table(df: pd.DataFrame) -> pd.DataFrame:
    g = (df.groupby(["lesion_id", "dx", "dx_code"], as_index=False)
           .agg(image_ids=("image_id", list), n_images=("image_id", "count")))
    g["prespecified_image"] = g["image_ids"].apply(lambda xs: sorted(xs)[0])  # deterministic
    return g


def split_groups(lesion_ids: list[str], ratios: tuple[float, ...], roles: tuple[str, ...],
                 seed: int) -> dict[str, list[str]]:
    """Shuffle group ids (seeded) and cut by COUNT, group-level; last bucket absorbs rounding."""
    rng = np.random.default_rng(seed)
    ids = list(lesion_ids); rng.shuffle(ids)
    n = len(ids)
    cuts = [int(round(n * r)) for r in ratios]; cuts[-1] += n - sum(cuts)
    out = {}; a = 0
    for role, c in zip(roles, cuts):
        out[role] = ids[a:a+c]; a += c
    return out


def compute_class_splits(group_table: pd.DataFrame, seed: int):
    """Precompute, per class, its known-split (50/15/15/20) and aux-split (70/30), keyed by lesion_id.
    A class uses its known-split when known in a fold, its aux-split when aux."""
    known_role_of, aux_role_of = {}, {}
    for dx_code, sub in group_table.groupby("dx_code"):
        lids = sub["lesion_id"].tolist()
        for role, ls in split_groups(lids, KNOWN_RATIOS, KNOWN_ROLES, seed).items():
            known_role_of.update({lid: role for lid in ls})
        for role, ls in split_groups(lids, AUX_RATIOS, AUX_ROLES, seed + 1).items():
            aux_role_of.update({lid: role for lid in ls})
    return known_role_of, aux_role_of


def tail_head_for_fold(known_classes: list[str], group_table: pd.DataFrame,
                       known_role_of: dict) -> tuple[list[str], list[str]]:
    """𝒯 = 2 known classes with fewest adaptation-training GROUPS (pre-subsampling). Tie-break: dx_code asc."""
    adapt_groups = {}
    for c in known_classes:
        lids = group_table[group_table["dx_code"] == c]["lesion_id"].tolist()
        adapt_groups[c] = sum(1 for lid in lids if known_role_of[lid] == "adaptation")
    ranked = sorted(known_classes, key=lambda c: (adapt_groups[c], c))  # fewest first, name tie-break
    return ranked[:2], ranked[2:]


def build_manifest(df: pd.DataFrame, group_table: pd.DataFrame, seed: int):
    known_role_of, aux_role_of = compute_class_splits(group_table, seed)
    rows, summary = [], []
    for fold, roles in FOLD_TABLE.items():
        known, aux, tunk = roles["known"], roles["aux"], roles["test_unknown"]
        tail, head = tail_head_for_fold(known, group_table, known_role_of)
        tail_set, head_set = set(tail), set(head)
        for _, gr in group_table.iterrows():
            lid, dx_code = gr["lesion_id"], gr["dx_code"]
            if dx_code in tunk:
                role, class_role = "test_unknown", "test_unknown"
            elif dx_code == aux:
                role, class_role = aux_role_of[lid], "aux_unknown"
            elif dx_code in known:
                role, class_role = known_role_of[lid], "known"
            else:
                raise ValueError(f"class {dx_code} has no role in fold {fold} (table mismatch)")
            is_tail = class_role == "known" and dx_code in tail_set
            is_head = class_role == "known" and dx_code in head_set
            prespec = gr["prespecified_image"]
            for iid in gr["image_ids"]:
                rows.append((iid, lid, gr["dx"], dx_code, fold, class_role, role,
                             bool(is_tail), bool(is_head), int(gr["n_images"]),
                             bool(iid == prespec)))
        summary.append({"fold": fold, "known": known, "aux": aux, "test_unknown": tunk,
                        "tail": tail, "head": head})
    cols = ["image_id", "lesion_id", "dx", "dx_code", "fold", "class_role", "split_role",
            "is_tail", "is_head", "group_n_images", "prespecified_image_in_group"]
    return pd.DataFrame(rows, columns=cols), summary


def run_gates(manifest: pd.DataFrame, group_table: pd.DataFrame):
    hard, reports = [], []
    # G3: cross-fold aux leakage (table-level, by construction — assert)
    for fold, roles in FOLD_TABLE.items():
        tunk = set(roles["test_unknown"])
        for c in roles["known"] + [roles["aux"]]:
            if c in tunk:
                hard.append(f"G3 [fold {fold}] class {c} is both known/aux and test-unknown")
        aux_c = roles["aux"]
        for other, oroles in FOLD_TABLE.items():
            if other == fold: continue
            if aux_c in oroles["test_unknown"] and aux_c in oroles["known"]:
                hard.append(f"G3 cross-fold: {aux_c} aux in {fold} but known in {other} (test-unknown there)")
    # per-fold gates
    for fold, roles in FOLD_TABLE.items():
        ep = manifest[manifest["fold"] == fold]
        ov = (ep.groupby("lesion_id")["split_role"].nunique() > 1).sum()       # G1
        if ov: hard.append(f"G1 [fold {fold}] {int(ov)} lesions in >1 role")
        tunk = roles["test_unknown"]                                            # G2
        for c in tunk:
            bad = ep[(ep["dx_code"] == c) & (ep["split_role"] != "test_unknown")]
            if len(bad): hard.append(f"G2 [fold {fold}] {len(bad)} test-unknown ({c}) images not in test_unknown")
        stray = ep[(~ep["dx_code"].isin(tunk)) & (ep["split_role"] == "test_unknown")]
        if len(stray): hard.append(f"G2 [fold {fold}] {len(stray)} non-test-unknown images labelled test_unknown")
        for c in roles["known"]:                                                # G4 known ratios
            sub = ep[ep["dx_code"] == c]
            grp_n = group_table[group_table["dx_code"] == c]["lesion_id"].nunique()
            for role, ratio in zip(KNOWN_ROLES, KNOWN_RATIOS):
                frac = (sub["split_role"] == role).mean()
                if abs(frac - ratio) > RATIO_TOL and grp_n >= SMALL_CLASS_GROUPS:
                    reports.append(f"G4 [fold {fold}/{c}] {role} frac={frac:.2f} vs {ratio:.2f} ({grp_n} groups)")
        aux_sub = ep[ep["dx_code"] == roles["aux"]]                             # G4 aux ratio
        aux_gn = group_table[group_table["dx_code"] == roles["aux"]]["lesion_id"].nunique()
        for role, ratio in zip(AUX_ROLES, AUX_RATIOS):
            frac = (aux_sub["split_role"] == role).mean()
            if abs(frac - ratio) > RATIO_TOL and aux_gn >= SMALL_CLASS_GROUPS:
                reports.append(f"G4 [fold {fold}/aux {roles['aux']}] {role} frac={frac:.2f} vs {ratio:.2f} ({aux_gn} groups)")
        for c in roles["known"]:                                                # G5 cal vacuity
            cal_g = ep[(ep["dx_code"] == c) & (ep["split_role"] == "calibration")]["lesion_id"].nunique()
            if cal_g < CAL_VACUITY_MIN_GROUPS:
                reports.append(f"G5 [fold {fold}/{c}] only {cal_g} calibration groups (<{CAL_VACUITY_MIN_GROUPS}) -> Task 6 threshold vacuous")
    return hard, reports


def main():
    ap = argparse.ArgumentParser(description="Task 2: HAM10000 group-level fold manifest (protocol §4.1)")
    ap.add_argument("--features", required=True, help="Task-1 feature parquet (image_id, lesion_id, dx, dx_code)")
    ap.add_argument("--out", required=True, help="output manifest parquet")
    ap.add_argument("--seed", type=int, default=SEED_DEFAULT)
    args = ap.parse_args()

    print(f"[features] {args.features}")
    df = load_features(args.features)
    print(f"  images={len(df)}  lesions={df['lesion_id'].nunique()}  classes={sorted(df['dx_code'].unique())}")

    group_table = build_group_table(df)
    print(f"[groups] {len(group_table)} lesion-groups across {group_table['dx_code'].nunique()} classes")
    pc = group_table.groupby(["dx_code","dx"]).agg(groups=("lesion_id","nunique"), images=("n_images","sum"))
    print("  per-class (groups / images):")
    for (dx_code, dx), r in pc.iterrows():
        print(f"    {dx_code:7s} {dx:8s}  groups={r['groups']:5d}  images={r['images']:5d}")

    manifest, summary = build_manifest(df, group_table, args.seed)
    print(f"[manifest] rows={len(manifest)}  (= {len(df)} images × {len(FOLD_TABLE)} folds)")

    hard, reports = run_gates(manifest, group_table)
    print("\n=== GO / NO-GO GATES ===")
    if hard:
        print("HARD FAIL:")
        for h in hard: print(f"  ✗ {h}")
        print("\n[abort] no manifest written (leakage detected)."); sys.exit(1)
    print("HARD PASS: G1 (no group overlap) + G2 (no test-unknown leak) + G3 (no cross-fold aux leak).")
    if reports:
        print(f"\nREPORTS ({len(reports)}):")
        for r in reports: print(f"  • {r}")
    else:
        print("G4 (ratios) + G5 (cal vacuity): no warnings.")

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(out, index=False)
    print(f"\n[save] manifest -> {out}  ({out.stat().st_size/1e6:.1f} MB)")
    sumpath = out.with_suffix(".summary.json")
    json.dump({
        "seed": args.seed, "fold_table": FOLD_TABLE,
        "known_ratios": list(KNOWN_RATIOS), "aux_ratios": list(AUX_RATIOS),
        "group_key": "lesion_id",
        "patient_level_independence": "UNVERIFIED (HAM10000 has partial patient_id; grouped by lesion_id)",
        "prespecified_image_rule": "lexicographically smallest image_id in the group (deterministic)",
        "episodes": summary,
        "gates": {"hard_pass": True, "reports": reports},
        "note": "B-subsampling (B in {5,20,all}, seeds {11,23,37,53,71}) happens at training time (Task 5); manifest carries the full adaptation role.",
    }, open(sumpath, "w"), indent=2)
    print(f"[save] summary -> {sumpath}")

    print("\n=== ROLE COUNTS (images) per fold × split_role ===")
    rc = (manifest.groupby(["fold","split_role"]).size().unstack(fill_value=0))
    all_roles = list(KNOWN_ROLES) + list(AUX_ROLES) + ["test_unknown"]
    for role in all_roles:
        if role not in rc.columns: rc[role] = 0
    print(rc[all_roles].to_string())
    print("\n=== TAIL / HEAD per fold ===")
    for s in summary:
        print(f"  fold {s['fold']}: tail(𝒯)={s['tail']}  head(ℋ)={s['head']}  test_unknown={s['test_unknown']}")
    print("\n=== TASK 2: PASS ===")
    print("REMAINING AUDIT (recommended follow-up, needs raw images): perceptual-hash near-duplicate scan across partitions (protocol §4.1 'visually similar duplicates across partitions').")


if __name__ == "__main__":
    main()
