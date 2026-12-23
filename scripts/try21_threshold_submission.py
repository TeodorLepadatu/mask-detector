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
REFERENCE = ROOT_DIR / "submissions" / "submission17.csv"   # same ensemble at threshold 0.5, scored 0.843

parser = argparse.ArgumentParser(description="Submission 17's ensemble with another threshold.")
parser.add_argument("--threshold", type=float, default=0.53,
                    help="predict mask when the ensemble probability is >= this (default 0.53)")
parser.add_argument("--output", default="submission19.csv", help="file name in submissions/")
arguments = parser.parse_args()

# ---- load the members and average them -------------------------------------------------
oof_list, test_list = [], []
labels = names = None
for name, (file, oof_key, test_key) in MEMBERS.items():
    saved = np.load(OUTPUT_DIR / file)
    if labels is None:
        labels, names = saved["labels"], list(saved["names"])
    assert np.array_equal(saved["labels"], labels), f"{name}: label order differs"
    assert list(saved["names"]) == names, f"{name}: test order differs"
    # try 7b saved its out-of-fold predictions as a (3 members, clips) array; SincNet is row 2
    oof_list.append(saved[oof_key] if oof_key else saved["out_of_fold"][2])
    test_list.append(saved[test_key])
oof_avg = np.mean(oof_list, axis=0)
test_avg = np.mean(test_list, axis=0)
# print(oof_avg.shape, test_avg.shape)

# the sweep only uses labelled clips (out of fold), the test set has no labels.
# oof_avg / test_avg = ensemble average, pred_05 = labels at 0.5, pred = at the new threshold
# ---- threshold sweep on the out-of-fold predictions (labelled data only) ----------------
print("threshold  out-of-fold acc  test masked  labels changed vs 0.5")
for threshold in sorted({0.45, 0.48, 0.5, 0.52, 0.53, 0.55, 0.58, 0.6, arguments.threshold}):
    acc = ((oof_avg >= threshold) == labels).mean()
    n_changed = ((test_avg >= threshold) != (test_avg >= 0.5)).sum()
    tag = "  <- used" if threshold == arguments.threshold else ""
    print(f"  {threshold:.2f}       {acc:.4f}          {(test_avg >= threshold).mean():.3f}"
          f"        {n_changed:4d}{tag}")

# ---- sanity check: at 0.5 this must be submission 17 ------------------------------------
pred_05 = (test_avg >= 0.5).astype(int)
if REFERENCE.exists():
    with REFERENCE.open(encoding="utf-8") as file:
        ref_labels = {row["name"]: int(row["label"]) for row in csv.DictReader(file)}
    n_diff = sum(ref_labels[n] != p for n, p in zip(names, pred_05))
    assert n_diff == 0, f"threshold 0.5 differs from submission17.csv on {n_diff} clips"
    print("check: at threshold 0.5 this reproduces submission17.csv exactly")

# ---- write the submission ---------------------------------------------------------------
pred = (test_avg >= arguments.threshold).astype(int)
n_to_nomask = int(((pred == 0) & (pred_05 == 1)).sum())
n_to_mask = int(((pred == 1) & (pred_05 == 0)).sum())
path = ROOT_DIR / "submissions" / arguments.output
with path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["name", "label"])
    writer.writerows(zip(names, pred))
print(f"wrote {path.name}: threshold {arguments.threshold}, {pred.mean():.3f} masked, "
      f"{n_to_nomask} labels mask -> no mask, {n_to_mask} no mask -> mask vs submission 17")
