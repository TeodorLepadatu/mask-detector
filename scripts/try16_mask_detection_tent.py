# try 16 (not submitted): Tent, test-time entropy minimization of the BatchNorm scale and shift
# run: python scripts/try16_mask_detection_tent.py

import matplotlib

matplotlib.use("Agg")     # figures are saved to files, never shown in a window

import csv
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F



# ------------------------------------------------------------
# paths and settings
# ------------------------------------------------------------
# the repository root is the first folder (here or above) that holds train.txt
ROOT_DIR = Path.cwd().resolve()
if not (ROOT_DIR / "train.txt").exists():
    for parent in (ROOT_DIR, *ROOT_DIR.parents):
        if (parent / "train.txt").exists():
            ROOT_DIR = parent
            break
OUTPUT_DIR = ROOT_DIR / "mask_model_output"
SCRIPTS_DIR = ROOT_DIR / "scripts"
SUBMISSION_FILE = ROOT_DIR / "submissions" / "submission18.csv"        # A + B + C + D with Tent
REFERENCE_SUBMISSION = ROOT_DIR / "submissions" / "submission16.csv"   # A + B + C + D with AdaBN, 0.836
TENT_PROBABILITIES = OUTPUT_DIR / "tent_probabilities.npz"
FIGURE = OUTPUT_DIR / "tent.png"

# member: (script with its model code, input type, fold-model file, model class, saved predictions,
#          key of the saved test predictions with AdaBN, key of the saved out-of-fold predictions)
MEMBERS = {
    "A. CNN (try 8)": ("try09_mask_detection_transformer_swa.py", "spectrogram",
                       "cnn_swa_fold_model_{}.pt", "MaskCNN", "cnn_swa_probabilities.npz",
                       "test_swa_tta_adabn", "out_of_fold_swa"),
    "B. CNN + transformer (try 9)": ("try09_mask_detection_transformer_swa.py", "spectrogram",
                                     "transformer_swa_fold_model_{}.pt", "MaskTransformer",
                                     "transformer_swa_probabilities.npz", "test_swa_tta_adabn",
                                     "out_of_fold_swa"),
    "C. SincNet (try 7b)": ("try07b_mask_detection_sincnet_cv_long.py", "waveform",
                            "sincnet_long_fold_model_{}.pt", "SincNet", "sincnet_long_probabilities.npz",
                            "sincnet_test_swa_tta_adabn", None),
    "D. SincNet + attention (try 11)": ("try11_mask_detection_sincnet_attention.py", "waveform",
                                        "sincnet_attention_fold_model_{}.pt", "SincNet",
                                        "sincnet_attention_probabilities.npz", "test_swa_tta_adabn",
                                        "out_of_fold_swa"),
}
FOLDS = 5

TENT_LR = 1e-3          # Adam, BatchNorm scale and shift only (as in the Tent paper)
TENT_EPOCHS = 1         # passes over the clips being adapted to
TENT_BATCH = 32         # small: the backward pass needs memory, and the GPU is shared

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9a9a9a"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(DEVICE)




# ------------------------------------------------------------
# load the definitions of tries 9, 7b and 11
# ------------------------------------------------------------
# to use exactly the same models, features and test-time augmentation as when a member was trained,
# the definitions of its training script
def load_definitions(script_name):
    # run a training script's definition parts (everything above its end-of-definitions marker) in a
    # namespace
    source = (SCRIPTS_DIR / script_name).read_text(encoding="utf-8")
    # everything above the marker line
    source = source[: source.index("# ===== end of definitions: everything below loads the data and trains =====")]
    namespace = {"__name__": f"definitions of {script_name}"}
    exec(compile(source, script_name, "exec"), namespace)
    return namespace


definitions = {script: load_definitions(script) for script in {m[0] for m in MEMBERS.values()}}
for script, namespace in definitions.items():
    print(f"{script}: TTA views {namespace['TTA_VIEWS']}")


# ===== end of definitions: everything below loads the data and trains =====

# A and B get 128-band log-mel spectrograms minus each clip's mean log power (as in tries 4-9); C
# and D get loudness-normalized waveforms


# ------------------------------------------------------------
# spectrograms for A and B, waveforms for C and D
# ------------------------------------------------------------
spectrogram_code = definitions["try09_mask_detection_transformer_swa.py"]
waveform_code = definitions["try11_mask_detection_sincnet_attention.py"]
read_manifest = spectrogram_code["read_manifest"]
train_names, train_labels = read_manifest(spectrogram_code["TRAIN_LABELS"], has_labels=True)
validation_names, validation_labels = read_manifest(spectrogram_code["VALIDATION_LABELS"], has_labels=True)
test_names, _ = read_manifest(spectrogram_code["TEST_NAMES"], has_labels=False)
labels = np.concatenate((train_labels, validation_labels)).astype(np.float32)

start = time.time()
filters = spectrogram_code["make_mel_filterbank"]()


def spectrograms(directory, names):
    values = torch.from_numpy(spectrogram_code["load_spectrograms"](directory, names, filters))
    return values - values.mean(dim=(1, 2, 3), keepdim=True)        # per-clip loudness


def waveforms(directory, names):
    audio = np.stack([waveform_code["load_audio"](directory / name) for name in names])
    return waveform_code["normalize_loudness"](torch.from_numpy(audio))


inputs = {
    "spectrogram": {
        "labelled": torch.cat((spectrograms(spectrogram_code["TRAIN_DIR"], train_names),
                               spectrograms(spectrogram_code["VALIDATION_DIR"], validation_names))),
        "test": spectrograms(spectrogram_code["TEST_DIR"], test_names),
    },
    "waveform": {
        "labelled": torch.cat((waveforms(waveform_code["TRAIN_DIR"], train_names),
                               waveforms(waveform_code["VALIDATION_DIR"], validation_names))),
        "test": waveforms(waveform_code["TEST_DIR"], test_names),
    },
}
folds = spectrogram_code["make_folds"](labels)
print(f"loaded in {time.time() - start:.0f} s: spectrograms {tuple(inputs['spectrogram']['test'].shape[1:])}, "
      f"waveforms {tuple(inputs['waveform']['test'].shape[1:])}")


# MemberModel wraps a fold model's forward pass, AdaBN and TTA prediction, so the same Tent code
# serves spectrogram and waveform models


# ------------------------------------------------------------
# Tent: AdaBN, then entropy minimisation of the BatchNorm scale and shift
# ------------------------------------------------------------
class MemberModel:
    # one fold model of one member, with its input-specific forward / AdaBN / TTA

    def __init__(self, member, fold):
        script, kind, file_pattern, class_name, *_ = MEMBERS[member]
        self.code, self.kind = definitions[script], kind
        checkpoint = torch.load(OUTPUT_DIR / file_pattern.format(fold + 1), map_location="cpu",
                                weights_only=False)
        assert np.array_equal(checkpoint["fold_indices"], folds[fold]), f"{member}: folds differ"
        self.model = self.code[class_name]().to(DEVICE)
        self.model.load_state_dict(checkpoint["swa_state"])
        self.model.eval()
        if kind == "spectrogram":
            self.mean, self.std = checkpoint["mean"].to(DEVICE), checkpoint["std"].to(DEVICE)

    def forward(self, model, batch):
        if self.kind == "spectrogram":
            batch = (batch - self.mean) / self.std
        return model(batch)

    def adabn(self, model, values):
        if self.kind == "spectrogram":
            return self.code["adapt_batchnorm"](model, values, self.mean, self.std)
        return self.code["adapt_batchnorm"](model, values)

    def predict_tta(self, model, values):
        if self.kind == "spectrogram":
            return self.code["predict_tta"](model, values, self.mean, self.std)
        return self.code["predict_tta"](model, values)


def binary_entropy(logits):
    # -p log p - (1-p) log(1-p) for p = sigmoid(logits), per clip
    probability = torch.sigmoid(logits)
    # -log p = softplus(-z), -log(1 - p) = softplus(z): stable for large |z|
    return probability * F.softplus(-logits) + (1 - probability) * F.softplus(logits)


def tent(member_model, values):
    # AdaBN, then TENT_EPOCHS passes of entropy minimisation on BatchNorm scale/shift
    # 1. AdaBN: BatchNorm statistics from the clips being adapted to
    adapted = member_model.adabn(member_model.model, values)
    adapted.eval()                                   # dropout off; BatchNorm uses the AdaBN statistics
    for parameter in adapted.parameters():
        parameter.requires_grad_(False)
    trainable = []
    for module in adapted.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm) and module.affine:
            module.weight.requires_grad_(True)
            module.bias.requires_grad_(True)
            trainable += [module.weight, module.bias]
    # 2. only the BatchNorm scale and shift are trained (about 0.1% of the parameters)
    optimizer = torch.optim.Adam(trainable, lr=TENT_LR)
    generator = torch.Generator()
    entropies = []
    for _ in range(TENT_EPOCHS):
        order = torch.randperm(len(values), generator=generator)
        for first in range(0, len(values), TENT_BATCH):
            batch = values[order[first:first + TENT_BATCH]].to(DEVICE)
            # 3. minimize the mean entropy of the predictions: no labels are used
            loss = binary_entropy(member_model.forward(adapted, batch)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            entropies.append(loss.item())
    for parameter in adapted.parameters():
        parameter.requires_grad_(False)
    # the new scale/shift change the inputs of later layers: measure their statistics again
    # 4. the new scale and shift change later layers' inputs: recompute the statistics once more
    return member_model.adabn(adapted, values), entropies


def accuracy(probability, truth):
    return float(np.mean((probability >= 0.5) == truth))


def log_loss(probability, truth):
    probability = np.clip(probability, 1e-6, 1 - 1e-6)
    return float(-np.mean(truth * np.log(probability) + (1 - truth) * np.log(1 - probability)))


def mean_entropy(probability):
    probability = np.clip(probability, 1e-6, 1 - 1e-6)
    return float(np.mean(-probability * np.log(probability) - (1 - probability) * np.log(1 - probability)))


# For every member and fold: AdaBN and Tent on the fold's own 1800 held-out clips (a sanity check
# without speaker shift), and on the 3000 test clips.


# ------------------------------------------------------------
# held-out and test predictions with AdaBN and with Tent
# ------------------------------------------------------------
results = {member: {key: (np.zeros(len(labels)) if key.startswith("oof") else [])
                    for key in ("oof_adabn", "oof_tent", "test_adabn", "test_tent")}
           for member in MEMBERS}
start = time.time()
for member in MEMBERS:
    kind = MEMBERS[member][1]
    for fold in range(FOLDS):
        member_model = MemberModel(member, fold)
        held_out = inputs[kind]["labelled"][folds[fold]]
        adapted = member_model.adabn(member_model.model, held_out)
        # sanity check on clips without speaker shift
        results[member]["oof_adabn"][folds[fold]] = member_model.predict_tta(adapted, held_out)
        adapted, _ = tent(member_model, held_out)
        results[member]["oof_tent"][folds[fold]] = member_model.predict_tta(adapted, held_out)

        test = inputs[kind]["test"]
        adapted = member_model.adabn(member_model.model, test)
        results[member]["test_adabn"].append(member_model.predict_tta(adapted, test))
        adapted, entropies = tent(member_model, test)
        results[member]["test_tent"].append(member_model.predict_tta(adapted, test))
        print(f"{member}, fold {fold + 1}: Tent batch entropy {entropies[0]:.3f} -> "
              f"{np.mean(entropies[-10:]):.3f} | {time.time() - start:.0f} s")
        del member_model, adapted
        torch.cuda.empty_cache()
    for key in ("test_adabn", "test_tent"):
        results[member][key] = np.mean(results[member][key], axis=0)


# The recomputed AdaBN predictions must match the saved ones (that is, submission 16)


# ------------------------------------------------------------
# saved vs recomputed AdaBN predictions; saved out-of-fold predictions
# ------------------------------------------------------------
saved_oof = {}
for member, (_, _, _, _, saved_file, test_key, oof_key) in MEMBERS.items():
    saved = np.load(OUTPUT_DIR / saved_file)
    assert list(saved["names"]) == list(test_names), f"{member}: test order differs"
    difference = np.abs(saved[test_key] - results[member]["test_adabn"])
    changed = np.sum((saved[test_key] >= 0.5) != (results[member]["test_adabn"] >= 0.5))
    print(f"{member:<32} max |saved - recomputed| {difference.max():.4f}, labels differing {changed}")
    saved_oof[member] = saved[oof_key] if oof_key else saved["out_of_fold"][2]

with REFERENCE_SUBMISSION.open(encoding="utf-8") as file:
    reference = {row["name"]: int(row["label"]) for row in csv.DictReader(file)}
reference = np.array([reference[name] for name in test_names])
ensemble_adabn = np.mean([results[m]["test_adabn"] for m in MEMBERS], axis=0)
print(f"recomputed AdaBN ensemble vs submission 16: {np.sum((ensemble_adabn >= 0.5) != reference)} "
      f"labels differ")


# Out-of-fold accuracy and log loss: no adaptation, AdaBN, and Tent on the held-out fold


# ------------------------------------------------------------
# out-of-fold scores: none / AdaBN / Tent
# ------------------------------------------------------------
variants = {"no adaptation": saved_oof,
            "AdaBN on held-out fold": {m: results[m]["oof_adabn"] for m in MEMBERS},
            "Tent on held-out fold": {m: results[m]["oof_tent"] for m in MEMBERS}}
print(f"{'':<32}" + "".join(f"{name:>26}" for name in variants))
for member in list(MEMBERS) + ["ensemble A + B + C + D"]:
    row = f"{member:<32}"
    for values in variants.values():
        probability = (np.mean([values[m] for m in MEMBERS], axis=0)
                       if member.startswith("ensemble") else values[member])
        row += f"{accuracy(probability, labels):14.4f} / {log_loss(probability, labels):.3f}"
    print(row)
print("(accuracy / log loss)")


# On the test set: share predicted masked, mean entropy, and labels changed from AdaBN to Tent


# ------------------------------------------------------------
# test: AdaBN (submission 16) vs Tent
# ------------------------------------------------------------
print(f"{'':<32}{'masked AdaBN':>14}{'masked Tent':>13}{'entropy AdaBN':>15}{'entropy Tent':>14}"
      f"{'labels changed':>16}")
for member in list(MEMBERS) + ["ensemble A + B + C + D"]:
    if member.startswith("ensemble"):
        before, after = ensemble_adabn, np.mean([results[m]["test_tent"] for m in MEMBERS], axis=0)
    else:
        before, after = results[member]["test_adabn"], results[member]["test_tent"]
    print(f"{member:<32}{np.mean(before >= 0.5):14.3f}{np.mean(after >= 0.5):13.3f}"
          f"{mean_entropy(before):15.3f}{mean_entropy(after):14.3f}{np.sum((before >= 0.5) != (after >= 0.5)):16d}")
ensemble_tent = np.mean([results[m]["test_tent"] for m in MEMBERS], axis=0)
flipped = (ensemble_adabn >= 0.5) != (ensemble_tent >= 0.5)
print(f"\nensemble labels changed: {flipped.sum()} ({np.sum(flipped & (ensemble_tent >= 0.5))} to mask, "
      f"{np.sum(flipped & (ensemble_tent < 0.5))} to no mask); "
      f"their AdaBN probabilities: {np.round(np.percentile(ensemble_adabn[flipped], (0, 50, 100)), 3).tolist() if flipped.any() else '-'}")



# ------------------------------------------------------------
# probability histograms and submission18.csv
# ------------------------------------------------------------
figure, axes = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
bins = np.linspace(0, 1, 41)
axes[0].hist(ensemble_adabn, bins=bins, color=BLUE, alpha=0.6, label="AdaBN (submission 16)")
axes[0].hist(ensemble_tent, bins=bins, color=ORANGE, alpha=0.6, label="Tent (submission 18)")
axes[0].set_xlabel("ensemble P(mask), test clips")
axes[0].set_ylabel("clips")
axes[0].set_title("Test predictions")
axes[0].legend(frameon=False)
axes[1].scatter(ensemble_adabn, ensemble_tent, s=4, color=BLUE, alpha=0.4)
axes[1].plot([0, 1], [0, 1], color=GRAY, linewidth=1, linestyle="--")
axes[1].axhline(0.5, color=GRAY, linewidth=0.8, linestyle=":")
axes[1].axvline(0.5, color=GRAY, linewidth=0.8, linestyle=":")
axes[1].set_xlabel("AdaBN")
axes[1].set_ylabel("Tent")
axes[1].set_title(f"Per clip ({flipped.sum()} labels change)")
for axis in axes:
    axis.grid(True, alpha=0.25)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
figure.savefig(FIGURE, dpi=150)
plt.close("all")
predicted = (ensemble_tent >= 0.5).astype(int)
with SUBMISSION_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(("name", "label"))
    writer.writerows(zip(test_names, predicted))
np.savez(TENT_PROBABILITIES, names=np.asarray(test_names), labels=labels,
         member_names=np.asarray(list(MEMBERS)),
         test_adabn=np.stack([results[m]["test_adabn"] for m in MEMBERS]),
         test_tent=np.stack([results[m]["test_tent"] for m in MEMBERS]),
         oof_adabn=np.stack([results[m]["oof_adabn"] for m in MEMBERS]),
         oof_tent=np.stack([results[m]["oof_tent"] for m in MEMBERS]))
print(f"saved {SUBMISSION_FILE.name}: A + B + C + D with Tent, mask fraction {predicted.mean():.3f}, "
      f"{np.sum(predicted != reference)} labels differ from submission 16")


# result: Tent lowers every member's out-of-fold accuracy and pushes the test predictions towards
# "mask" (all changed labels go from no mask to mask)
