# Not converted from a notebook. Writes a submission from a subset of the ensemble members,
# for checking what each member contributes (e.g. the pseudo-labelled SincNets on their own).
#
# Each member is used in its newest version: the pseudo-labelled retrain (tries 17-20) if its
# *_pseudo_probabilities.npz exists, otherwise the original; --original forces the originals.
# Predictions are the saved test probabilities with TTA + AdaBN, averaged with equal weights.
# No training, runs in a second.
#
# Run it from the repository root, or from any folder inside it:
#     python scripts/subset_submission.py D            ->  submission_D_newest.csv
#     python scripts/subset_submission.py C D          ->  submission_CD_newest.csv
#     python scripts/subset_submission.py C D --original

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

# letter: (name, original file, its out-of-fold key (None: try 7b layout), its AdaBN test key,
#          pseudo-labelled retrain file)
MEMBERS = {
    "A": ("CNN (try 8)", "cnn_swa_probabilities.npz", "out_of_fold_swa", "test_swa_tta_adabn",
          "cnn_swa_pseudo_probabilities.npz"),
    "B": ("CNN + transformer (try 9)", "transformer_swa_probabilities.npz", "out_of_fold_swa",
          "test_swa_tta_adabn", "transformer_swa_pseudo_probabilities.npz"),
    "C": ("SincNet (try 7b)", "sincnet_long_probabilities.npz", None, "sincnet_test_swa_tta_adabn",
          "sincnet_long_pseudo_probabilities.npz"),
    "D": ("SincNet + attention (try 11)", "sincnet_attention_probabilities.npz", "out_of_fold_swa",
          "test_swa_tta_adabn", "sincnet_attention_pseudo_probabilities.npz"),
}
# submissions to compare against, if they exist
COMPARE = {"submission16.csv": "A+B+C+D original, AdaBN (0.836)",
           "submission17.csv": "A+B+C+new D (0.843)"}


def load(letter, newest):
    """(version, out-of-fold probabilities, test probabilities with TTA + AdaBN) of one member."""
    name, original_file, oof_key, test_key, pseudo_file = MEMBERS[letter]
    if newest and (OUTPUT_DIR / pseudo_file).exists():
        saved = np.load(OUTPUT_DIR / pseudo_file)
        return "pseudo-labelled", saved["out_of_fold_swa"], saved["test_swa_tta_adabn"], saved
    saved = np.load(OUTPUT_DIR / original_file)
    out_of_fold = saved[oof_key] if oof_key else saved["out_of_fold"][2]
    return "original", out_of_fold, saved[test_key], saved


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("members", nargs="+", choices=sorted(MEMBERS), help="member letters, e.g. C D")
parser.add_argument("--original", action="store_true", help="use the original members only")
arguments = parser.parse_args()
letters = sorted(set(arguments.members))

parts = {letter: load(letter, newest=not arguments.original) for letter in letters}
first = next(iter(parts.values()))[3]
names, labels = list(first["names"]), first["labels"]
for letter, (_, _, _, saved) in parts.items():
    assert list(saved["names"]) == names and np.array_equal(saved["labels"], labels), letter

out_of_fold = np.mean([oof for _, oof, _, _ in parts.values()], axis=0)
test = np.mean([tst for _, _, tst, _ in parts.values()], axis=0)
predicted = (test >= 0.5).astype(int)
for letter, (version, oof, tst, _) in parts.items():
    print(f"{letter}. {MEMBERS[letter][0]:<30} {version:<16} OOF accuracy "
          f"{np.mean((oof >= 0.5) == labels):.4f}, test masked {np.mean(tst >= 0.5):.3f}")
print(f"ensemble of {'+'.join(letters)}: OOF accuracy {np.mean((out_of_fold >= 0.5) == labels):.4f}, "
      f"test masked {predicted.mean():.3f} (labelled data: {labels.mean():.3f})")

suffix = "original" if arguments.original else "newest"
path = ROOT_DIR / f"submission_{''.join(letters)}_{suffix}.csv"
with path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(("name", "label"))
    writer.writerows(zip(names, predicted))
print(f"saved {path.name}")
for other, description in COMPARE.items():
    if (ROOT_DIR / other).exists():
        with (ROOT_DIR / other).open(encoding="utf-8") as file:
            labels_other = {row["name"]: int(row["label"]) for row in csv.DictReader(file)}
        differing = sum(int(labels_other[n]) != p for n, p in zip(names, predicted))
        print(f"  differs from {other} ({description}) on {differing} labels")
