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
SUBMISSION_FILE = ROOT_DIR / "submissions" / "submission16.csv"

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

# every training script already saved its AdaBN test predictions, so this only
# averages them, nothing gets retrained. (vars below: npz = one member's saved file,
# adabn_probs / plain_probs = test probabilities with / without AdaBN)
names = None
adabn_probs, plain_probs = [], []
for member, (file_name, adabn_key, plain_key) in MEMBERS.items():
    npz = np.load(OUTPUT_DIR / file_name)
    if names is None:
        names = npz["names"]
    assert np.array_equal(names, npz["names"]), f"{file_name}: test clips in another order"
    adabn_probs.append(npz[adabn_key])
    plain_probs.append(npz[plain_key])
    n_changed = ((npz[adabn_key] >= 0.5) != (npz[plain_key] >= 0.5)).sum()
    print(f"{member:34s} mask fraction {np.mean(npz[plain_key] >= 0.5):.3f} -> "
          f"{np.mean(npz[adabn_key] >= 0.5):.3f} with AdaBN, {n_changed} labels changed")

labels = (np.mean(adabn_probs, axis=0) >= 0.5).astype(int)          # equal weights, threshold 0.5
# print(np.mean(adabn_probs, axis=0)[:10])
labels_14 = (np.mean(plain_probs, axis=0) >= 0.5).astype(int)
print(f"ensemble: {np.sum(labels != labels_14)} labels differ from submission 14 "
      f"({np.sum((labels_14 == 1) & (labels == 0))} mask -> no mask, "
      f"{np.sum((labels_14 == 0) & (labels == 1))} no mask -> mask)")

with SUBMISSION_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(("name", "label"))
    writer.writerows(zip(names, labels))
print(f"saved {SUBMISSION_FILE.name}: {len(labels)} rows, mask fraction {labels.mean():.3f}")
