# Not converted from a notebook. submission16.csv (try 12) is submission 14's four-member
# ensemble (members A, B, C, D, 1/4 each), but using each member's AdaBN test
# probabilities instead of the plain TTA ones. No retraining: tries 7b, 8, 9 and 11 already
# saved both versions in mask_model_output/*_probabilities.npz.
#
# AdaBN: before predicting the test set, each fold model's BatchNorm running mean/variance
# are recomputed on the 3000 unlabelled test clips (adapt_batchnorm in those notebooks), so
# features are normalised with test-set statistics rather than training-set ones.
#
# Run it after tries 7b, 8, 9 and 11, from the repository root or any folder inside it:
#     python scripts/try12_adabn_ensemble_submission.py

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
SUBMISSION_FILE = ROOT_DIR / "submission16.csv"

# member: (probabilities file, key of the TTA + AdaBN test probabilities, key of plain TTA)
MEMBERS = {
    "A. CNN (try 8)": ("cnn_swa_probabilities.npz", "test_swa_tta_adabn", "test_swa_tta"),
    "B. CNN + transformer (try 9)": ("transformer_swa_probabilities.npz",
                                     "test_swa_tta_adabn", "test_swa_tta"),
    "C. SincNet (try 7b)": ("sincnet_long_probabilities.npz",
                            "sincnet_test_swa_tta_adabn", "sincnet_test_swa_tta"),
    "D. SincNet + attention (try 11)": ("sincnet_attention_probabilities.npz",
                                        "test_swa_tta_adabn", "test_swa_tta"),
}

names = None
adabn, plain = [], []
for member, (file_name, adabn_key, plain_key) in MEMBERS.items():
    saved = np.load(OUTPUT_DIR / file_name)
    if names is None:
        names = saved["names"]
    elif not np.array_equal(names, saved["names"]):
        raise ValueError(f"{file_name}: test clips are in a different order")
    adabn.append(saved[adabn_key])
    plain.append(saved[plain_key])
    changed = ((saved[adabn_key] >= 0.5) != (saved[plain_key] >= 0.5)).sum()
    print(f"{member:34s} mask fraction {np.mean(saved[plain_key] >= 0.5):.3f} -> "
          f"{np.mean(saved[adabn_key] >= 0.5):.3f} with AdaBN, {changed} labels changed")

labels = (np.mean(adabn, axis=0) >= 0.5).astype(int)
plain_labels = (np.mean(plain, axis=0) >= 0.5).astype(int)
print(f"ensemble: {np.sum(labels != plain_labels)} labels differ from submission 14 "
      f"({np.sum((plain_labels == 1) & (labels == 0))} mask -> no mask, "
      f"{np.sum((plain_labels == 0) & (labels == 1))} no mask -> mask)")

with SUBMISSION_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(("name", "label"))
    writer.writerows(zip(names, labels))
print(f"saved {SUBMISSION_FILE.name}: {len(labels)} rows, mask fraction {labels.mean():.3f}")
