# Script version of mask_detection_tent.ipynb (try 16).
# No training: adapts the saved fold models of members A-D to the test audio with Tent
# (test-time entropy minimisation) and writes submission18.csv, the full ensemble.
#
# Every "# %%" line starts one notebook cell, in the notebook's order; "# %% [markdown]"
# cells hold the notebook's markdown text as comments. The only addition is the block
# right below.
#
# Run it from the repository root, or from any folder inside it:
#     python scripts/try16_mask_detection_tent.py

# --- script-only addition (not in the notebook) -------------------------------------
# Outside Jupyter, draw figures off-screen: plt.show() then doesn't open a window and
# block the run. The notebook's own savefig calls still save every figure to disk.
import sys
import warnings

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
    warnings.filterwarnings("ignore", message=".*non-interactive.*cannot be shown")
# -------------------------------------------------------------------------------------


# %% [markdown]
# # Surgical mask detection: try 16, Tent (test-time entropy minimisation)
#
# **Background.** Submission 16 (0.836) adapts every model to the test recordings with **AdaBN**: each BatchNorm layer's stored mean and variance, measured on the training audio, are replaced by the mean and variance of the test audio. That corrects the *level* of every feature channel for the new speakers and microphones.
#
# **Tent** (Wang et al., ICLR 2021) goes one step further. A BatchNorm layer also has a learned scale γ and shift β per channel. Tent adjusts only these, using the unlabelled test audio, so that the model's predictions on the test clips become **more confident** (lower entropy). The idea: on data like its training data a good model is confident, so making it confident on the new data again pulls its features back towards a familiar range. Nothing else changes; no label is used.
#
# **The variant used here**, for each of the 20 fold models (4 members × 5 folds):
# 1. AdaBN: re-estimate the BatchNorm statistics on the 3000 test clips (exactly as submission 16);
# 2. freeze every weight except the BatchNorm γ and β (about 0.1% of the parameters);
# 3. one pass over the test clips in shuffled batches of `TENT_BATCH`, minimising the mean binary entropy of the predictions with Adam (learning rate `TENT_LR`). The BatchNorm layers keep using the test statistics from step 1, which is more stable with small batches than the original Tent's per-batch statistics;
# 4. re-estimate the BatchNorm statistics once more (the changed γ, β shift the inputs of later layers), then predict the test set with the usual 7 TTA views.
#
# The ensemble (A + B + C + D, 1/4 each) is written as `submission18.csv`.
#
# **How it is judged.** Tent can't be scored on labelled data that has the test set's shift, because there is none. Two things are measured instead:
# * a **sanity check on labelled data**: every fold model is adapted with Tent to its own held-out fold (1800 clips) and scored there. There is no speaker shift there, so Tent shouldn't help much; but if it *hurts* (entropy minimisation can push uncertain clips to the wrong side), that is a warning;
# * **what it changes on the test set**: how many labels differ from submission 16, the share predicted masked (58.5% with AdaBN, 51.2% in the labelled data), and how much more confident the predictions become.
#
# Runtime: about half an hour on the GTX 1650 (no training, 20 models × a few forward passes).


# %%
"""Try 16: Tent on the fold models of members A-D, and the resulting ensemble."""

import copy
import csv
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


# %% [markdown]
# ## Settings and paths


# %%
# ------------------------------------------------------------
# paths and settings
# ------------------------------------------------------------
ROOT_DIR = Path.cwd().resolve()
if not (ROOT_DIR / "train.txt").exists():
    for parent in (ROOT_DIR, *ROOT_DIR.parents):
        if (parent / "train.txt").exists():
            ROOT_DIR = parent
            break
OUTPUT_DIR = ROOT_DIR / "mask_model_output"
SCRIPTS_DIR = ROOT_DIR / "scripts"
SUBMISSION_FILE = ROOT_DIR / "submission18.csv"        # A + B + C + D with Tent
REFERENCE_SUBMISSION = ROOT_DIR / "submission16.csv"   # A + B + C + D with AdaBN, 0.836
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
SEED = 42

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9a9a9a"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(DEVICE)


# %% [markdown]
# ## The members' own code
#
# To use exactly the same models, features and test-time augmentation as when they were trained, the definition cells of the training scripts (everything before their "Load audio" cell: settings, feature extraction, model classes, augmentation, `predict_tta`, `adapt_batchnorm`) are run here, each in its own namespace. Members A and B share the code of try 9 (it defines both the CNN and the CNN + transformer); C uses try 7b's and D try 11's.


# %%
# ------------------------------------------------------------
# load the definitions of tries 9, 7b and 11
# ------------------------------------------------------------
def load_definitions(script_name):
    """Run a training script's definition cells (up to its 'Load audio' cell) in a namespace."""
    source = (SCRIPTS_DIR / script_name).read_text(encoding="utf-8")
    source = source[: source.index("# %% [markdown]\n# ## Load audio")]
    namespace = {"__name__": f"definitions of {script_name}"}
    exec(compile(source, script_name, "exec"), namespace)
    return namespace


definitions = {script: load_definitions(script) for script in {m[0] for m in MEMBERS.values()}}
for script, namespace in definitions.items():
    print(f"{script}: TTA views {namespace['TTA_VIEWS']}")


# %% [markdown]
# ## Load the audio
#
# The spectrogram members (A, B) get 128-band log-mel spectrograms with the clip's mean log power removed (as `load_split` in tries 4–9); the SincNets get the loudness-normalised waveforms (as tries 7b and 11). Labelled clips are in the order train.txt, then validation.txt, as in every saved out-of-fold array.


# %%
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


# %% [markdown]
# ## Tent
#
# `run_member_model` wraps the three operations a member needs (forward pass, AdaBN, TTA prediction), so the same Tent code serves spectrogram and waveform models: spectrogram models are given their fold's per-band normalisation (stored in the checkpoint), waveform models the raw normalised audio.
#
# The binary entropy of a prediction p = sigmoid(z) is −p·log p − (1−p)·log(1−p); it is 0.69 for p = 0.5 and close to 0 for confident predictions. It is computed from the logit z directly, which is numerically stable.


# %%
# ------------------------------------------------------------
# Tent: AdaBN, then entropy minimisation of the BatchNorm scale and shift
# ------------------------------------------------------------
class MemberModel:
    """One fold model of one member, with its input-specific forward / AdaBN / TTA."""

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
    """-p log p - (1-p) log(1-p) for p = sigmoid(logits), per clip."""
    probability = torch.sigmoid(logits)
    return probability * F.softplus(-logits) + (1 - probability) * F.softplus(logits)


def tent(member_model, values):
    """AdaBN, then TENT_EPOCHS passes of entropy minimisation on BatchNorm scale/shift."""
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
    optimizer = torch.optim.Adam(trainable, lr=TENT_LR)
    generator = torch.Generator().manual_seed(SEED)
    entropies = []
    for _ in range(TENT_EPOCHS):
        order = torch.randperm(len(values), generator=generator)
        for first in range(0, len(values), TENT_BATCH):
            batch = values[order[first:first + TENT_BATCH]].to(DEVICE)
            loss = binary_entropy(member_model.forward(adapted, batch)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            entropies.append(loss.item())
    for parameter in adapted.parameters():
        parameter.requires_grad_(False)
    # the new scale/shift change the inputs of later layers: measure their statistics again
    return member_model.adabn(adapted, values), entropies


def accuracy(probability, truth):
    return float(np.mean((probability >= 0.5) == truth))


def log_loss(probability, truth):
    probability = np.clip(probability, 1e-6, 1 - 1e-6)
    return float(-np.mean(truth * np.log(probability) + (1 - truth) * np.log(1 - probability)))


def mean_entropy(probability):
    probability = np.clip(probability, 1e-6, 1 - 1e-6)
    return float(np.mean(-probability * np.log(probability) - (1 - probability) * np.log(1 - probability)))


# %% [markdown]
# ## Run all 20 fold models
#
# For every member and fold:
# * **held-out (sanity check)**: AdaBN and Tent adapted to the fold's own 1800 held-out clips, then TTA predictions of those clips. Together with the saved out-of-fold predictions (no adaptation), this gives three out-of-fold versions of every member on the 9000 labelled clips;
# * **test**: AdaBN and Tent adapted to the 3000 test clips, then TTA predictions. The AdaBN version must reproduce the saved predictions of submission 16 (checked below), which shows the models and inputs are loaded correctly.


# %%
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


# %% [markdown]
# ## Check: AdaBN reproduces submission 16
#
# The recomputed AdaBN test predictions of every member are compared with the ones saved by its training notebook. Small differences can come from GPU non-determinism; large ones would mean a model or its input is loaded wrongly.


# %%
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


# %% [markdown]
# ## Sanity check on labelled data (no speaker shift)
#
# Out-of-fold accuracy and log loss on the 9000 labelled clips, per member and for the ensemble: without adaptation (the saved predictions), with AdaBN on the held-out fold, and with Tent on the held-out fold.


# %%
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


# %% [markdown]
# ## Effect on the test set
#
# Per member and for the ensemble: the share of test clips predicted masked, the mean entropy of the predictions (lower = more confident), and the number of labels that change from AdaBN to Tent.


# %%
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


# %% [markdown]
# ## Figure and submission


# %%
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
plt.show()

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


# %% [markdown]
# ## Conclusion: Tent collapses towards "mask" — not used
#
# * The AdaBN predictions were reproduced exactly (0 labels differ from submission 16), so the models and inputs are loaded correctly; the result is Tent's.
# * **On the labelled clips** (no speaker shift), Tent *lowers* every member's out-of-fold accuracy, and the ensemble's from 0.932 (AdaBN) to 0.914. The CNN's batch entropy goes to 0 and its accuracy falls from 0.863 to 0.786: it predicts nearly every clip the same way.
# * **On the test set**, the share predicted masked rises from 58.5% to 76.6% (labelled data: 51.2%), and all 542 changed labels go from *no mask* to *mask*.
#
# With a single binary output, "make every prediction confident" can be satisfied by pushing all clips to one side, and the models already lean towards *mask* on the test audio, so Tent amplifies exactly the bias AdaBN was reducing. This is a known failure of plain entropy minimisation with few classes. `submission18.csv` is written by the code above but should **not** be submitted.
#
# A version that prevents the collapse would add a term that keeps the *average* prediction over the test set near 50/50 (as in SHOT's information-maximisation loss), or use a much smaller learning rate; given how strongly it collapsed here and that AdaBN already captures the safe part of the adaptation, it isn't pursued.
