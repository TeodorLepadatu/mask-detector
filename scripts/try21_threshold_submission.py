# Not converted from a notebook. Try 21: the submission-17 ensemble with a higher decision
# threshold.
#
# Ensemble: A (CNN, try 8) + B (CNN + transformer, try 9) + original C (SincNet, try 7b)
# + pseudo-labelled D (SincNet + attention, try 17). Equal weights over each member's
# saved test probabilities with TTA + AdaBN, exactly as in submission 17 (0.843).
#
# Why a threshold: on the test set the ensemble predicts ~59% masks against 51% in the
# labelled data, and both AdaBN (+0.6, mostly mask -> no mask) and submission 18 (-0.9,
# mostly no mask -> mask) suggest the extra masks are errors. The threshold is chosen on the
# 9000 out-of-fold predictions only (best: 0.53), not on the test set.
#
# No training, runs in a second. Run from the repository root or any folder inside it:
#     python scripts/try21_threshold_submission.py                    ->  submission19.csv (0.53)
#     python scripts/try21_threshold_submission.py --threshold 0.55 --output submission20.csv

import argparse
import csv
from pathlib import Path

import numpy as np

ROOT_DIR = Path.cwd().resolve()
if not (ROOT_DIR / "train.txt").exists():
    for parent in (ROOT_DIR, *ROOT_DIR.parents):
        if (parent / "train.txt").exists():
            ROOT_DIR = parent
            break
OUTPUT_DIR = ROOT_DIR / "mask_model_output"

# member: (file, out-of-fold key (None: try 7b layout), AdaBN test key)
MEMBERS = {
    "A. CNN (try 8)": ("cnn_swa_probabilities.npz", "out_of_fold_swa", "test_swa_tta_adabn"),
    "B. CNN + transformer (try 9)": ("transformer_swa_probabilities.npz", "out_of_fold_swa",
                                     "test_swa_tta_adabn"),
    "C. SincNet (try 7b), original": ("sincnet_long_probabilities.npz", None,
                                      "sincnet_test_swa_tta_adabn"),
    "D. SincNet + attention, pseudo-labelled (try 17)": (
        "sincnet_attention_pseudo_probabilities.npz", "out_of_fold_swa", "test_swa_tta_adabn"),
}
REFERENCE = ROOT_DIR / "submission17.csv"   # same ensemble at threshold 0.5, scored 0.843

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--threshold", type=float, default=0.53,
                    help="predict mask when the ensemble probability is >= this (default 0.53)")
parser.add_argument("--output", default="submission19.csv", help="file name in the repo root")
arguments = parser.parse_args()

# ---- load the members and average them -------------------------------------------------
out_of_folds, tests = [], []
labels = names = None
for name, (file, oof_key, test_key) in MEMBERS.items():
    saved = np.load(OUTPUT_DIR / file)
    if labels is None:
        labels, names = saved["labels"], list(saved["names"])
    assert np.array_equal(saved["labels"], labels), f"{name}: label order differs"
    assert list(saved["names"]) == names, f"{name}: test order differs"
    out_of_folds.append(saved[oof_key] if oof_key else saved["out_of_fold"][2])
    tests.append(saved[test_key])
out_of_fold = np.mean(out_of_folds, axis=0)
test = np.mean(tests, axis=0)

# ---- threshold sweep on the out-of-fold predictions (labelled data only) ----------------
print("threshold  out-of-fold acc  test masked  labels changed vs 0.5")
for threshold in sorted({0.45, 0.48, 0.5, 0.52, 0.53, 0.55, 0.58, 0.6, arguments.threshold}):
    oof_accuracy = ((out_of_fold >= threshold) == labels).mean()
    changed = ((test >= threshold) != (test >= 0.5)).sum()
    marker = "  <- used" if threshold == arguments.threshold else ""
    print(f"  {threshold:.2f}       {oof_accuracy:.4f}          {(test >= threshold).mean():.3f}"
          f"        {changed:4d}{marker}")

# ---- sanity check: at 0.5 this must be submission 17 ------------------------------------
predictions_at_half = (test >= 0.5).astype(int)
if REFERENCE.exists():
    with REFERENCE.open(encoding="utf-8") as file:
        reference = {row["name"]: int(row["label"]) for row in csv.DictReader(file)}
    mismatches = sum(reference[n] != p for n, p in zip(names, predictions_at_half))
    assert mismatches == 0, f"threshold 0.5 differs from submission17.csv on {mismatches} clips"
    print("check: at threshold 0.5 this reproduces submission17.csv exactly")

# ---- write the submission ---------------------------------------------------------------
predictions = (test >= arguments.threshold).astype(int)
to_no_mask = int(((predictions == 0) & (predictions_at_half == 1)).sum())
to_mask = int(((predictions == 1) & (predictions_at_half == 0)).sum())
path = ROOT_DIR / arguments.output
with path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["name", "label"])
    writer.writerows(zip(names, predictions))
print(f"wrote {path.name}: threshold {arguments.threshold}, {predictions.mean():.3f} masked, "
      f"{to_no_mask} labels mask -> no mask, {to_mask} no mask -> mask vs submission 17")
