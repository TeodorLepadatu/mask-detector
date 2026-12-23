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

# try 6 already saved the TTA test probabilities, so no need to run the model again,
# just threshold at 0.5 (npz = that saved file, preds = 0/1 per test clip)
npz = np.load(SINCNET_PROBABILITIES)
preds = (npz["sincnet_test_tta"] >= 0.5).astype(int)
with SUBMISSION_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(("name", "label"))
    writer.writerows(zip(npz["names"], preds))
print(f"saved {SUBMISSION_FILE.name}: {len(preds)} rows, mask fraction {preds.mean():.3f}")
