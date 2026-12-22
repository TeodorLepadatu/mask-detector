# try 6b: the try 6 SincNet alone, without retraining: try 6 saved its TTA test probabilities, and
# this thresholds them at 0.5
# run: python scripts/try06b_sincnet_only_submission.py

import csv
from pathlib import Path

import numpy as np

ROOT_DIR = Path.cwd().resolve()
if not (ROOT_DIR / "train.txt").exists():
    for parent in (ROOT_DIR, *ROOT_DIR.parents):
        if (parent / "train.txt").exists():
            ROOT_DIR = parent
            break
SINCNET_PROBABILITIES = ROOT_DIR / "mask_model_output" / "sincnet_probabilities.npz"
SUBMISSION_FILE = ROOT_DIR / "submissions" / "submission7.csv"

saved = np.load(SINCNET_PROBABILITIES)
labels = (saved["sincnet_test_tta"] >= 0.5).astype(int)
with SUBMISSION_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(("name", "label"))
    writer.writerows(zip(saved["names"], labels))
print(f"saved {SUBMISSION_FILE.name}: {len(labels)} rows, mask fraction {labels.mean():.3f}")
