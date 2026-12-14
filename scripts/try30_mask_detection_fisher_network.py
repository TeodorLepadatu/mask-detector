# Script version of mask_detection_fisher_network.ipynb (try 30).
# Ensemble member F again (try 29's Fisher vectors), but classified by a neural network
# instead of an SVM, trained with pseudo-labels and DANN together. Writes submission29.csv:
# submission 24's four members + F at half weight. About 15 minutes of GPU time.
#
# Every "# %%" line starts one notebook cell, in the notebook's order; "# %% [markdown]"
# cells hold the notebook's markdown text as comments. The only addition is the block
# right below.
#
# Run it from the repository root, or from any folder inside it:
#     python scripts/try30_mask_detection_fisher_network.py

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
# # Surgical mask detection: try 30, Fisher vectors + neural network
#
# | submission | method | public test |
# |---|---|---|
# | 24 | A + B + C + D, each adapted to the test recordings except A | **0.853** |
# | 28 | as 24, + Fisher vectors with an SVM (half weight) | 0.850 |
#
# ## Why
#
# Try 29 described each clip by a **Fisher vector**: for each of 64 typical sounds, how this clip's version of the sound is shifted from, and more or less spread out than, the usual one (explained in that notebook). An SVM turned these 6144 numbers into a decision. On the labelled clips this helped the ensemble, but the public score didn't rise: the SVM coped less well with the test recordings.
#
# This notebook keeps the Fisher vectors and replaces the **SVM by a small neural network**. That helps in two ways:
# 1. It is simply the better classifier here: 0.874 out of fold against 0.851, without any adaptation.
# 2. A network can be trained with **DANN**, an SVM can't. A second output tries to tell labelled from test recordings, and the gradient reversal trains the network so that it can't.
#
# ## What the tests showed
#
# The last column is the fair check of try 29: agreement with submission 24's ensemble on the test clips it is sure about, each clip predicted by a model that wasn't trained on it.
#
# | version | out of fold, alone | agreement on confident test clips |
# |---|---|---|
# | SVM + pseudo-labels (submission 28) | 0.847 | 0.885 |
# | network | 0.874 | 0.836 |
# | network + DANN | 0.864 | 0.852 |
# | network + pseudo-labels | 0.873 | 0.897 |
# | **network + pseudo-labels + DANN (this notebook)** | **0.870** | **0.910** |
#
# The two adaptations add up. The mistakes stay different from the other members' (error correlation 0.15–0.18).
#
# ## What to expect
#
# Not a jump. Most of the test labels that submission 28 changed are changed here too (64 of 66 in the test), and those cost 3 of the 900 public clips. That is well within luck, so this submission tests whether the better-adapted classifier does better.
#
# **Files:** `fisher_network_probabilities.npz`, `fisher_network_training.png`, `submission29.csv`; nothing existing is overwritten. **Running it:** about 20 minutes on the GTX 1650.


# %%
"""Try 30: member F, Fisher vectors + neural network with pseudo-labels and DANN; submission29.csv."""

import csv
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.fft import dct
from sklearn.mixture import GaussianMixture
from torch import nn
from torch.nn import functional as F


# %% [markdown]
# ## Settings and paths
#
# `F_WEIGHT` is F's weight relative to one other member: one half, as in try 29, because F is the member that copes least well with the test recordings.


# %%
# ------------------------------------------------------------
# paths and settings
# ------------------------------------------------------------
F_WEIGHT = 0.5               # relative to one other member (1 = the same weight)

ROOT_DIR = Path.cwd().resolve()
if not (ROOT_DIR / "train.txt").exists():
    for parent in (ROOT_DIR, *ROOT_DIR.parents):
        if (parent / "train.txt").exists():
            ROOT_DIR = parent
            break
OUTPUT_DIR = ROOT_DIR / "mask_model_output"
SCRIPTS_DIR = ROOT_DIR / "scripts"
A_SCRIPT = "try08_mask_detection_cnn_swa.py"   # manifests, audio loading, folds

# output: new files only
PROBABILITIES = OUTPUT_DIR / "fisher_network_probabilities.npz"
FIGURE = OUTPUT_DIR / "fisher_network_training.png"
SUBMISSION_FILE = ROOT_DIR / "submission29.csv"
PREVIOUS_SUBMISSION = ROOT_DIR / "submission28.csv"      # the SVM version, 0.850
BASE_SUBMISSION = ROOT_DIR / "submission24.csv"          # the base ensemble, 0.853

# the base ensemble's members: (file, out-of-fold key, AdaBN test key)
SWA_KEYS = ("out_of_fold_swa", "test_swa_tta_adabn")
BASE_MEMBERS = {
    "A (try 8)": ("cnn_swa_probabilities.npz", *SWA_KEYS),
    "B, pseudo + DANN (try 25)": ("transformer_swa_pseudo_dann_probabilities.npz", *SWA_KEYS),
    "C, DANN (try 23)": ("sincnet_long_dann_probabilities.npz", *SWA_KEYS),
    "D, pseudo + DANN (try 22)": ("sincnet_attention_dann_probabilities.npz", *SWA_KEYS),
}

# frame features
SAMPLE_RATE = 16_000
WINDOW, HOP = 512, 160       # 32 ms windows every 10 ms
BANDS = 40                   # equal-width bands, 0-8 kHz (linear scale: more detail at 3-8 kHz)
COEFFICIENTS = 24            # spectrum shape per frame (+ 24 for its change over time)
QUIET_LIMIT = 30.0           # frames more than 30 dB below the clip's loudest are left out

# Fisher vectors (as try 29)
GROUPS = 64                  # size of the dictionary
DICTIONARIES = 3             # dictionaries from different random starts; one network each, averaged
DICTIONARY_FRAMES = 150_000  # random frames each dictionary is learned from
PSEUDO_THRESHOLD = 0.85      # test clips with ensemble P(mask) >= 0.85 or <= 0.15, balanced
SEED = 42

# network
HIDDEN = 1024                # two hidden layers of this size
DROPOUT = 0.7                # strong, because there are 6144 inputs and only about 8300 training clips
INPUT_DROPOUT = 0.35
EPOCHS = 40
BATCH_SIZE = 64
LEARNING_RATE = 1e-3         # peak of a one-cycle schedule (up, then down to almost 0)
WEIGHT_DECAY = 0.1
MIXUP_ALPHA = 0.4
DOMAIN_BATCH = 32            # labelled clips and test clips per step, each
LAMBDA_MAX = 0.5             # strength of the gradient reversal at the end of its ramp (as tries 22-27)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9a9a9a"


# %% [markdown]
# ## Labels, folds and the base ensemble
#
# The manifests, the audio loader and the folds come from try 8's definition cells, so the order of the clips and the folds are the same as every other member's. The four members must reproduce `submission24.csv` exactly.


# %%
# ------------------------------------------------------------
# labels, folds, saved predictions
# ------------------------------------------------------------
def load_definitions(script_name):
    """Run a training script's definition cells (up to its 'Load audio' cell) in a namespace."""
    source = (SCRIPTS_DIR / script_name).read_text(encoding="utf-8")
    source = source[: source.index("# %% [markdown]\n# ## Load audio")]
    namespace = {"__name__": f"definitions of {script_name}"}
    exec(compile(source, script_name, "exec"), namespace)
    return namespace


start = time.time()
m = load_definitions(A_SCRIPT)
train_names, train_labels = m["read_manifest"](m["TRAIN_LABELS"], has_labels=True)
validation_names, validation_labels = m["read_manifest"](m["VALIDATION_LABELS"], has_labels=True)
test_names, _ = m["read_manifest"](m["TEST_NAMES"], has_labels=False)
labels = np.concatenate((train_labels, validation_labels)).astype(int)
LABELLED = len(labels)
test_rows = np.arange(LABELLED, LABELLED + len(test_names))     # rows of the test clips in all arrays below
folds = m["make_folds"](labels)


def load_member(file, oof_key, test_key):
    saved = np.load(OUTPUT_DIR / file)
    assert np.array_equal(saved["labels"], labels) and list(saved["names"]) == list(test_names), file
    return saved[oof_key], saved[test_key]


def accuracy(probabilities, truth):
    return float(np.mean((probabilities >= 0.5) == truth))


def log_loss(probabilities, truth):
    probabilities = np.clip(probabilities, 1e-6, 1 - 1e-6)
    return float(-np.mean(truth * np.log(probabilities) + (1 - truth) * np.log(1 - probabilities)))


members = {name: load_member(*spec) for name, spec in BASE_MEMBERS.items()}
base_oof = np.mean([oof for oof, _ in members.values()], axis=0)
base_test = np.mean([test for _, test in members.values()], axis=0)
with BASE_SUBMISSION.open(encoding="utf-8") as file:
    rows = {row["name"]: int(row["label"]) for row in csv.DictReader(file)}
assert np.array_equal([rows[name] for name in test_names], base_test >= 0.5), "members don't reproduce submission 24"
print(f"{LABELLED} labelled and {len(test_names)} test clips; submission 24 reproduced, "
      f"out of fold {accuracy(base_oof, labels):.4f}")


# %% [markdown]
# ## Frame features
#
# Per 10 ms frame: log power in 40 equal-width bands from 0 to 8 kHz, minus the clip's mean (loudness); a cosine transform then summarises the 40 bands in 24 numbers that describe the spectrum's shape (like MFCCs, but on a linear frequency scale). The other 24 numbers are their rate of change over five frames. Near-silent frames are left out, since they say more about the room than about the voice.


# %%
# ------------------------------------------------------------
# 48 numbers per frame, for every clip
# ------------------------------------------------------------
def linear_filterbank():
    frequencies = np.fft.rfftfreq(WINDOW, 1 / SAMPLE_RATE)
    edges = np.linspace(0, SAMPLE_RATE / 2, BANDS + 2)
    width = edges[1] - edges[0]
    return np.clip(1 - np.abs(frequencies[None] - edges[1:-1, None]) / width, 0, None).astype(np.float32)


def clip_frames(audio, filters, window):
    """(frames, 48) features and (frames, 40) band levels of a clip's non-silent frames."""
    pieces = np.lib.stride_tricks.sliding_window_view(audio, WINDOW)[::HOP] * window
    power = np.abs(np.fft.rfft(pieces, axis=1)) ** 2
    level = 10 * np.log10(power.sum(axis=1) + 1e-8)
    loud = level > level.max() - QUIET_LIMIT
    bands = np.log(power @ filters.T + 1e-8)
    bands = bands - bands[loud].mean()
    shape = dct(bands, norm="ortho", axis=1)[:, :COEFFICIENTS]
    padded = np.pad(shape, ((2, 2), (0, 0)), "edge")
    change = (2 * (padded[4:] - padded[:-4]) + (padded[3:-1] - padded[1:-3])) / 10
    return np.hstack((shape, change))[loud].astype(np.float32), bands[loud].astype(np.float32)


filters, window = linear_filterbank(), np.hanning(WINDOW).astype(np.float32)
files = ([m["TRAIN_DIR"] / name for name in train_names] + [m["VALIDATION_DIR"] / name for name in validation_names]
         + [m["TEST_DIR"] / name for name in test_names])
frames, band_levels = zip(*(clip_frames(m["load_audio"](path), filters, window) for path in files))
print(f"{sum(map(len, frames)):,} frames, {np.mean([len(clip) for clip in frames]):.0f} per clip | {time.time() - start:.0f} s")


# %% [markdown]
# ## The dictionary and the Fisher vectors
#
# The mixture model is learned from random frames of the labelled clips, without their labels. For a clip with frames $x_t$ and group memberships $\gamma_{tk}$ (how much frame $t$ belongs to group $k$), the two parts of the Fisher vector are
#
# $$u_k = \frac{1}{T\sqrt{w_k}} \sum_t \gamma_{tk}\,\frac{x_t-\mu_k}{\sigma_k} \qquad\qquad v_k = \frac{1}{T\sqrt{2w_k}} \sum_t \gamma_{tk}\left[\frac{(x_t-\mu_k)^2}{\sigma_k^2}-1\right]$$
#
# (*u*: shift, *v*: spread; $w_k, \mu_k, \sigma_k$: the group's weight, mean and standard deviation). As usual for Fisher vectors, every number is then replaced by its signed square root, so a few large values don't dominate, and the vector is scaled to length 1. Finally the vectors are centred separately for labelled and test clips.
#
# Three dictionaries from different random starts each give a set of vectors, and each set gets its own network; the average of the three depends less on chance than any single one. The vectors are scaled so that their numbers are of ordinary size (about 1), which suits a network.


# %%
# ------------------------------------------------------------
# dictionary (Gaussian mixture), Fisher vectors
# ------------------------------------------------------------
def learn_dictionary(seed):
    sample = np.concatenate(frames[:LABELLED])
    sample = sample[np.random.default_rng(seed).choice(len(sample), DICTIONARY_FRAMES, replace=False)]
    center, scale = sample.mean(axis=0), sample.std(axis=0)
    mixture = GaussianMixture(GROUPS, covariance_type="diag", max_iter=40, reg_covar=1e-3, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")           # 40 iterations are enough for a dictionary
        mixture.fit((sample - center) / scale)
    return mixture, center, scale


def fisher_vector(clip, mixture, center, scale):
    x = (clip - center) / scale
    membership = mixture.predict_proba(x)                              # (frames, groups)
    count = membership.sum(axis=0)[:, None]
    total, squares = membership.T @ x, membership.T @ (x * x)
    weight, mean, variance = mixture.weights_[:, None], mixture.means_, mixture.covariances_
    shift = (total - count * mean) / np.sqrt(variance) / (len(x) * np.sqrt(weight))
    spread = ((squares - 2 * total * mean + count * mean**2) / variance - count) / (len(x) * np.sqrt(2 * weight))
    vector = np.concatenate((shift.ravel(), spread.ravel()))
    vector = np.sign(vector) * np.sqrt(np.abs(vector))
    return (vector / np.linalg.norm(vector)).astype(np.float32)


vector_sets = []
for number in range(DICTIONARIES):
    dictionary = learn_dictionary(SEED + number)
    vectors = np.stack([fisher_vector(clip, *dictionary) for clip in frames])
    for rows in (slice(0, LABELLED), slice(LABELLED, None)):           # centre each set separately
        vectors[rows] -= vectors[rows].mean(axis=0)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    vector_sets.append(torch.from_numpy(vectors * np.sqrt(vectors.shape[1])).float().to(DEVICE))
    print(f"dictionary {number + 1}/{DICTIONARIES}: {GROUPS} groups, Fisher vectors of {vectors.shape[1]} numbers | "
          f"{time.time() - start:.0f} s")


# %% [markdown]
# ## Pseudo-labels
#
# The same 1088 test clips as in tries 26, 27 and 29: submission 24's ensemble is at least 85% sure about them, half *mask*, half *no mask*. F is not part of that ensemble.


# %%
# ------------------------------------------------------------
# confident, balanced test clips from submission 24's ensemble
# ------------------------------------------------------------
confident_mask = np.flatnonzero(base_test >= PSEUDO_THRESHOLD)
confident_no_mask = np.flatnonzero(base_test <= 1 - PSEUDO_THRESHOLD)
count = min(len(confident_mask), len(confident_no_mask))
confident_mask = confident_mask[np.argsort(-base_test[confident_mask])[:count]]
confident_no_mask = confident_no_mask[np.argsort(base_test[confident_no_mask])[:count]]
pseudo_indices = np.concatenate((confident_mask, confident_no_mask))
pseudo_labels = np.concatenate((np.ones(count, dtype=int), np.zeros(count, dtype=int)))
pseudo_rows = LABELLED + pseudo_indices
print(f"pseudo-labelled clips: {count} mask + {count} no mask = {len(pseudo_indices)}")


# %% [markdown]
# ## The network and its training
#
# 6144 inputs → 1024 → 1024 → one logit, with BatchNorm, ReLU and strong dropout. A clip is a single vector here, with no time axis, so an epoch takes a few seconds and everything is trained from scratch in one stage.
#
# Every step:
# * **mask loss:** 64 clips from the fold's 7200 labelled training clips + the 1088 pseudo-labelled test clips, with mixup (two clips' vectors and labels are blended);
# * **domain loss:** 32 labelled + 32 random test clips go through the same hidden layers; a small domain head guesses which set each comes from, and the gradient reversal pushes the hidden layers to make that impossible. Its strength λ rises from 0 to 0.5 during training.
#
# The held-out fold is used for neither. Printed per fold: the held-out accuracy, and how often the domain head is right in the last epoch (50% = it can't tell the sets apart).


# %%
# ------------------------------------------------------------
# network, domain head, training
# ------------------------------------------------------------
class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(context, inputs, strength):
        context.strength = strength
        return inputs.view_as(inputs)

    @staticmethod
    def backward(context, gradient):
        return -context.strength * gradient, None


def make_network(inputs):
    """(hidden layers, mask head, domain head)"""
    body = nn.Sequential(nn.Dropout(INPUT_DROPOUT), nn.Linear(inputs, HIDDEN), nn.BatchNorm1d(HIDDEN), nn.ReLU(),
                         nn.Dropout(DROPOUT), nn.Linear(HIDDEN, HIDDEN), nn.BatchNorm1d(HIDDEN), nn.ReLU())
    mask_head = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(HIDDEN, 1))
    domain_head = nn.Sequential(nn.Linear(HIDDEN, 256), nn.LeakyReLU(0.01), nn.Linear(256, 1))
    return body.to(DEVICE), mask_head.to(DEVICE), domain_head.to(DEVICE)


targets_by_row = torch.full((LABELLED + len(test_names),), float("nan"))
targets_by_row[:LABELLED] = torch.from_numpy(labels).float()
targets_by_row[pseudo_rows] = torch.from_numpy(pseudo_labels).float()
targets_by_row = targets_by_row.to(DEVICE)
domain_targets = torch.cat((torch.zeros(DOMAIN_BATCH), torch.ones(DOMAIN_BATCH))).to(DEVICE)


def train_network(vectors, labelled_rows):
    """Train on these labelled rows + the pseudo-labelled clips; logits of all clips, domain head accuracy."""
    torch.manual_seed(0)
    body, mask_head, domain_head = make_network(vectors.shape[1])
    labelled_rows = torch.as_tensor(labelled_rows, device=DEVICE)
    training_rows = torch.cat((labelled_rows, torch.as_tensor(pseudo_rows, device=DEVICE)))
    steps = len(training_rows) // BATCH_SIZE
    parameters = [*body.parameters(), *mask_head.parameters(), *domain_head.parameters()]
    optimizer = torch.optim.AdamW(parameters, LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, LEARNING_RATE, total_steps=EPOCHS * steps)
    beta = torch.distributions.Beta(MIXUP_ALPHA, MIXUP_ALPHA)
    step, domain_curve = 0, []

    for _ in range(EPOCHS):
        body.train()
        mask_head.train()
        right = 0.0
        order = training_rows[torch.randperm(len(training_rows), device=DEVICE)]
        for rows in order[: steps * BATCH_SIZE].split(BATCH_SIZE):
            mix = beta.sample((BATCH_SIZE, 1)).to(DEVICE)
            partners = rows[torch.randperm(BATCH_SIZE, device=DEVICE)]
            inputs = mix * vectors[rows] + (1 - mix) * vectors[partners]
            targets = mix[:, 0] * targets_by_row[rows] + (1 - mix[:, 0]) * targets_by_row[partners]
            source = labelled_rows[torch.randint(len(labelled_rows), (DOMAIN_BATCH,), device=DEVICE)]
            target = torch.randint(LABELLED, len(vectors), (DOMAIN_BATCH,), device=DEVICE)

            hidden = body(torch.cat((inputs, vectors[source], vectors[target])))
            strength = LAMBDA_MAX * (2 / (1 + np.exp(-10 * step / (EPOCHS * steps))) - 1)
            domain_logits = domain_head(GradientReversal.apply(hidden[BATCH_SIZE:], strength)).squeeze(1)
            loss = (F.binary_cross_entropy_with_logits(mask_head(hidden[:BATCH_SIZE]).squeeze(1), targets)
                    + F.binary_cross_entropy_with_logits(domain_logits, domain_targets))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            step += 1
            right = right + ((domain_logits >= 0) == (domain_targets > 0.5)).float().mean().detach()
        domain_curve.append(float(right) / steps)

    body.eval()
    mask_head.eval()
    with torch.no_grad():
        return mask_head(body(vectors)).squeeze(1).cpu().numpy(), domain_curve


# %% [markdown]
# ## Training: 5 folds × 3 dictionaries
#
# Each fold averages the logits of its three networks; the five folds' test logits are averaged as well.


# %%
# ------------------------------------------------------------
# train all networks
# ------------------------------------------------------------
def sigmoid(values):
    return 1 / (1 + np.exp(-values))


oof_logits, test_logits, domain_curves = np.zeros(LABELLED), np.zeros(len(test_names)), []
for fold_number, fold_indices in enumerate(folds, start=1):
    training = np.setdiff1d(np.arange(LABELLED), fold_indices)
    results = [train_network(vectors, training) for vectors in vector_sets]
    logits = np.mean([values for values, _ in results], axis=0)
    domain_curves += [curve for _, curve in results]
    oof_logits[fold_indices] = logits[fold_indices]
    test_logits += logits[test_rows] / len(folds)
    print(f"fold {fold_number}/{len(folds)}: held-out accuracy {accuracy(sigmoid(logits[fold_indices]), labels[fold_indices]):.4f}"
          f" | domain head right {np.mean([curve[-1] for _, curve in results]):.1%} | {time.time() - start:.0f} s")
f_oof, f_test = sigmoid(oof_logits), sigmoid(test_logits)
np.savez(PROBABILITIES, names=np.asarray(test_names), labels=labels, out_of_fold=f_oof, test=f_test,
         pseudo_indices=pseudo_indices, pseudo_labels=pseudo_labels)
print(f"saved {PROBABILITIES.name}")


# %% [markdown]
# ## Results: the network against the SVM, and how different its mistakes are
#
# **Error correlation:** 0 = unrelated mistakes, 1 = the same mistakes (C and D: 0.56). The figure shows how often the domain head is right during training, and the spread of F's predictions on the labelled clips by true label.


# %%
# ------------------------------------------------------------
# F alone
# ------------------------------------------------------------
wrong = (f_oof >= 0.5) != labels
print(f"F, network: out of fold {accuracy(f_oof, labels):.4f}, log loss {log_loss(f_oof, labels):.4f}, "
      f"test masked {np.mean(f_test >= 0.5):.3f}   (SVM, try 29: 0.847)")
print("error correlation: " + ", ".join(
    f"{name} {np.corrcoef(wrong, (member >= 0.5) != labels)[0, 1]:.2f}" for name, (member, _) in members.items()))

figure, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
for number, curve in enumerate(domain_curves):
    axes[0].plot(np.arange(1, EPOCHS + 1), curve, color=BLUE, alpha=0.4, label="per network" if number == 0 else None)
axes[0].axhline(0.5, color=GRAY, linestyle=":", label="can't tell the sets apart")
axes[0].set_xlabel("epoch")
axes[0].set_ylabel("domain head: share right")
axes[0].set_title("Can the domain head tell labelled from test clips?")
for value, name, color in ((0, "no mask", BLUE), (1, "mask", ORANGE)):
    axes[1].hist(f_oof[labels == value], bins=40, range=(0, 1), color=color, alpha=0.55, label=name)
axes[1].axvline(0.5, color=GRAY, linestyle=":")
axes[1].set_xlabel("P(mask) from F, out of fold")
axes[1].set_ylabel("labelled clips")
axes[1].set_title("F's predictions by true label")
for axis in axes:
    axis.legend(frameon=False)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
figure.savefig(FIGURE, dpi=150)
plt.show()


# %% [markdown]
# ## The ensemble and the submission
#
# `submission29.csv` = submission 24's four members (weight 1 each) + F (`F_WEIGHT`). The table shows half and full weight: out-of-fold accuracy, labelled clips fixed and broken, and test labels changed against submission 24. The last line compares the submission with submission 28 (the SVM version), if that file exists. To try another weight, change it here and run only this cell.


# %%
# ------------------------------------------------------------
# base ensemble + F, submission29.csv
# ------------------------------------------------------------
# F_WEIGHT = 1.0      # uncomment to change the weight without retraining
def add_f(weight):
    """(out-of-fold, test) probabilities of submission 24's members + F."""
    return (4 * base_oof + weight * f_oof) / (4 + weight), (4 * base_test + weight * f_test) / (4 + weight)


base_labels, base_right = base_test >= 0.5, (base_oof >= 0.5) == labels
print(f"submission 24: out of fold {accuracy(base_oof, labels):.4f}, log loss {log_loss(base_oof, labels):.4f}, "
      f"test masked {base_labels.mean():.3f}")
for weight in (0.5, 1.0):
    oof, test = add_f(weight)
    right, changed = (oof >= 0.5) == labels, (test >= 0.5) != base_labels
    print(f"  + {weight} x F: out of fold {accuracy(oof, labels):.4f} (fixes {np.sum(right & ~base_right)}, breaks "
          f"{np.sum(base_right & ~right)}), log loss {log_loss(oof, labels):.4f}, test masked {np.mean(test >= 0.5):.3f}, "
          f"{changed.sum()} test labels change ({np.sum(changed & (test >= 0.5))} to mask, {np.sum(changed & (test < 0.5))} to no mask)")

submission = (add_f(F_WEIGHT)[1] >= 0.5).astype(int)
if PREVIOUS_SUBMISSION.exists():
    with PREVIOUS_SUBMISSION.open(encoding="utf-8") as file:
        rows = {row["name"]: int(row["label"]) for row in csv.DictReader(file)}
    previous = np.array([rows[name] for name in test_names])
    print(f"differs from submission 28 (SVM) on {np.sum(submission != previous)} test clips")
with SUBMISSION_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(("name", "label"))
    writer.writerows(zip(test_names, submission))
print(f"saved {SUBMISSION_FILE.name}: submission 24's members + {F_WEIGHT} x F (network)")
