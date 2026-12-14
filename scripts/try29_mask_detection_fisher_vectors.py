# Script version of mask_detection_fisher_vectors.ipynb (try 29).
# Trains ensemble member F: Fisher vectors (how each clip's sounds differ from a learned
# dictionary of typical sounds) classified by an SVM, adapted to the test recordings with
# pseudo-labels from submission 24's ensemble. Runs on the CPU in minutes. Writes
# submission28.csv: submission 24's four members + F (+ E from try 28, if INCLUDE_E).
#
# Every "# %%" line starts one notebook cell, in the notebook's order; "# %% [markdown]"
# cells hold the notebook's markdown text as comments. The only addition is the block
# right below.
#
# Run it from the repository root, or from any folder inside it:
#     python scripts/try29_mask_detection_fisher_vectors.py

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
# # Surgical mask detection: try 29, Fisher vectors + SVM
#
# | submission | method | public test |
# |---|---|---|
# | 21 | A + B + C + D, with C and D fine-tuned with DANN | 0.852 |
# | 24 | as 21, B fine-tuned with pseudo-labels + DANN | **0.853** |
# | 25 | as 24, A fine-tuned with pseudo-labels + DANN | 0.850 |
# | 26 | as 25, C fine-tuned with pseudo-labels + DANN | 0.847 |
#
# ## What a Fisher vector is
#
# An SVM needs one fixed-length list of numbers per clip, but a clip is about 100 short frames, each with its own sound. Averaging the frames would blur an "s" and an "a" together. A Fisher vector keeps them apart:
#
# 1. **Describe each frame** with 48 numbers: the shape of its spectrum (24) and how that shape is changing (24).
# 2. **Learn a dictionary of typical sounds.** A Gaussian mixture model sorts the frames of all clips into 64 groups, without using the mask labels. One group may hold hissing sounds, another open vowels. Each group has a typical value and a typical spread.
# 3. **Describe each clip by how it differs from the dictionary.** For every group, take the clip's frames that belong to it: are they *shifted* from the typical value, and are they *more or less spread out* than usual?
#
# That gives 64 groups × 48 numbers × 2 = **6144 numbers per clip**. An SVM then learns which shifts mean "mask". This suits the task: a mask changes every sound a little, and a Fisher vector compares like with like ("this clip's *s* sounds are duller than a typical *s*").
#
# The name comes from the mathematics: the numbers are the gradient of the clip's log-likelihood under the mixture model (the direction in which the model would have to move to fit this clip better), scaled by the *Fisher information*. Nothing is pretrained: the dictionary is learned from the competition's own clips.
#
# ## Why add it to the ensemble
#
# Alone it is weaker than the networks (about 0.85 out of fold; A has 0.863, D 0.911). But its mistakes are different: their correlation with the other members' mistakes is about 0.16, while C and D share 0.56 with each other. In a first test, adding it took the ensemble from 0.933 to 0.940 out of fold, fixing 99 labelled clips and breaking 36; giving any existing member double weight instead made the ensemble worse.
#
# ## The weak spot, and what was done about it
#
# Fisher vectors cope less well with the test recordings than the networks do. Measured by agreement with submission 24's ensemble on the test clips that ensemble is very sure about:
#
# | adaptation | agreement on confident test clips | (labelled clips) |
# |---|---|---|
# | none | 0.831 | 0.916 |
# | Fisher vectors centred separately for labelled and test clips (the idea behind AdaBN) | 0.842 | 0.916 |
# | other ways of normalising each set | 0.824–0.836 | 0.898–0.911 |
# | **pseudo-labels** (each half of the clips predicted by a model trained on the other half) | **0.882** | 0.918 |
#
# So normalising hardly matters and pseudo-labels help a lot. This notebook uses both centring and pseudo-labels. A gap remains, so the out-of-fold gain is an optimistic guide to the test set.
#
# **Files:** `fisher_vector_probabilities.npz`, `submission28.csv`; nothing existing is overwritten.
#
# **Running it:** no GPU needed, about 3 minutes. It needs scikit-learn, which the CUDA environment (`deepfake_env`) doesn't have: choose the plain Python 3.13 kernel (`C:\Python313\python.exe`), or install scikit-learn in `deepfake_env` first.


# %%
"""Try 29: member F, Fisher vectors + SVM with pseudo-labels; submission28.csv."""

import csv
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.fft import dct
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.svm import SVC


# %% [markdown]
# ## Settings and paths
#
# `F_WEIGHT` is F's weight relative to one other member. The default is one half: in the test run that gave most of the out-of-fold gain of the full weight (0.9391 against 0.9407, from 0.9338) while changing about half as many test labels (69 against 130), and F is less reliable on the test recordings than on the labelled ones. `INCLUDE_E = True` also adds try 28's linear-spectrogram CNN, once its notebook has been run.


# %%
# ------------------------------------------------------------
# paths and settings
# ------------------------------------------------------------
F_VERSION = "pseudo"         # F in the submission: "pseudo" or "labelled" (no pseudo-labels)
F_WEIGHT = 0.5               # relative to one other member (1 = the same weight)
INCLUDE_E = False            # True: also add member E (try 28), weight 1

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
PROBABILITIES = OUTPUT_DIR / "fisher_vector_probabilities.npz"
FIGURE = OUTPUT_DIR / "fisher_vector_dictionary.png"
SUBMISSION_FILE = ROOT_DIR / "submission28.csv"
BASE_SUBMISSION = ROOT_DIR / "submission24.csv"          # the base ensemble, 0.853

# the base ensemble's members: (file, out-of-fold key, AdaBN test key)
SWA_KEYS = ("out_of_fold_swa", "test_swa_tta_adabn")
BASE_MEMBERS = {
    "A (try 8)": ("cnn_swa_probabilities.npz", *SWA_KEYS),
    "B, pseudo + DANN (try 25)": ("transformer_swa_pseudo_dann_probabilities.npz", *SWA_KEYS),
    "C, DANN (try 23)": ("sincnet_long_dann_probabilities.npz", *SWA_KEYS),
    "D, pseudo + DANN (try 22)": ("sincnet_attention_dann_probabilities.npz", *SWA_KEYS),
}
E_MEMBER = ("cnn_linear_pseudo_dann_probabilities.npz", *SWA_KEYS)

# frame features
SAMPLE_RATE = 16_000
WINDOW, HOP = 512, 160       # 32 ms windows every 10 ms
BANDS = 40                   # equal-width bands, 0-8 kHz (linear scale: more detail at 3-8 kHz)
COEFFICIENTS = 24            # spectrum shape per frame (+ 24 for its change over time)
QUIET_LIMIT = 30.0           # frames more than 30 dB below the clip's loudest are left out

# Fisher vectors and SVM
GROUPS = 64                  # size of the dictionary
DICTIONARIES = 3             # dictionaries from different random starts; their kernels are averaged
DICTIONARY_FRAMES = 150_000  # random frames each dictionary is learned from
SVM_C = 10.0
PSEUDO_THRESHOLD = 0.85      # test clips with ensemble P(mask) >= 0.85 or <= 0.15, balanced
SEED = 42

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
# The **RBF kernel** between two clips is close to 1 if their Fisher vectors are nearly the same and falls towards 0 the more they differ. Three dictionaries from different random starts each give a kernel; their average depends less on chance than any single one.


# %%
# ------------------------------------------------------------
# dictionary (Gaussian mixture), Fisher vectors, kernel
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


def rbf_kernel(vectors):
    for rows in (slice(0, LABELLED), slice(LABELLED, None)):           # centre each set separately
        vectors[rows] -= vectors[rows].mean(axis=0)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    gamma = 1.0 / (vectors.shape[1] * vectors.var())
    return np.exp(-gamma * np.clip(2.0 - 2.0 * (vectors @ vectors.T), 0, None)).astype(np.float32)


kernel = np.zeros((len(frames), len(frames)), dtype=np.float32)
for number in range(DICTIONARIES):
    dictionary = learn_dictionary(SEED + number)
    kernel += rbf_kernel(np.stack([fisher_vector(clip, *dictionary) for clip in frames])) / DICTIONARIES
    print(f"dictionary {number + 1}/{DICTIONARIES}: {GROUPS} groups, Fisher vectors of {2 * GROUPS * frames[0].shape[1]} "
          f"numbers | {time.time() - start:.0f} s")


# %% [markdown]
# ## What the dictionary shows about masks
#
# Every frame of the labelled clips is assigned to its most likely group (last dictionary). Left: the typical spectrum of each group, sorted from dull sounds (bottom) to bright ones (top). Right: how the same sounds change with a mask, as the difference in level between masked and unmasked clips per group and frequency. Blue = quieter with a mask, orange = louder (relative to the clip's overall level). This is the kind of difference the Fisher vectors pass on to the SVM.


# %%
# ------------------------------------------------------------
# figure: typical sounds, and their change with a mask
# ------------------------------------------------------------
mixture, center, scale = dictionary
all_frames = np.concatenate(frames[:LABELLED])
all_bands = np.concatenate(band_levels[:LABELLED]) * 10 / np.log(10)         # dB
group = mixture.predict((all_frames - center) / scale)
masked_frame = np.repeat(labels, [len(clip) for clip in frames[:LABELLED]]) == 1
typical = np.stack([all_bands[group == k].mean(axis=0) for k in range(GROUPS)])
change = np.stack([all_bands[(group == k) & masked_frame].mean(axis=0)
                   - all_bands[(group == k) & ~masked_frame].mean(axis=0) for k in range(GROUPS)])
order = np.argsort(typical[:, BANDS // 2 :].mean(axis=1) - typical[:, : BANDS // 2].mean(axis=1))
figure, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
extent = (0, SAMPLE_RATE / 2000, 0, GROUPS)
limit = np.percentile(np.abs(change), 98)
colors = LinearSegmentedColormap.from_list("blue_orange", (BLUE, "#ffffff", ORANGE))
left = axes[0].imshow(typical[order], origin="lower", aspect="auto", cmap="magma", extent=extent)
right = axes[1].imshow(change[order], origin="lower", aspect="auto", cmap=colors, extent=extent, vmin=-limit, vmax=limit)
axes[0].set_title("The 64 typical sounds: their spectra")
axes[1].set_title("The same sounds: masked minus unmasked clips")
figure.colorbar(left, ax=axes[0], label="level (dB)")
figure.colorbar(right, ax=axes[1], label="change (dB)")
for axis in axes:
    axis.set_xlabel("frequency (kHz)")
    axis.set_ylabel("sound group, dull to bright")
figure.savefig(FIGURE, dpi=150)
plt.show()
print("average change with a mask, over all sounds: "
      + ", ".join(f"{low}-{low + 2} kHz {change[:, low * 5 : low * 5 + 10].mean():+.2f} dB" for low in (0, 2, 4, 6)))


# %% [markdown]
# ## Pseudo-labels
#
# The same 1088 test clips as in tries 26–28: submission 24's ensemble is at least 85% sure about them, half *mask*, half *no mask*. F is not part of that ensemble.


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
# ## Training: 5 folds, with and without pseudo-labels
#
# For each fold an SVM is trained on the other four (plus the pseudo-labelled clips) and scores its held-out fold and the test set; the five test scores are averaged. An SVM's score is a distance, not a probability, so a logistic curve with two parameters, fitted on the out-of-fold scores, translates scores into P(mask).
#
# **A fair check on the test recordings.** A model trained on a pseudo-labelled clip will of course agree with its label. So these clips are also split into two random halves, and each half is predicted by a model trained on the labelled clips and the *other* half. The share that agrees with the ensemble shows how well F copes with the test recordings.


# %%
# ------------------------------------------------------------
# SVMs on the Fisher vector kernel
# ------------------------------------------------------------
def svm_scores(training_rows, training_labels, *scored_rows):
    svm = SVC(C=SVM_C, kernel="precomputed", cache_size=500).fit(kernel[np.ix_(training_rows, training_rows)], training_labels)
    return [svm.decision_function(kernel[np.ix_(rows, training_rows)]) for rows in scored_rows]


def cross_validate(use_pseudo):
    """(out-of-fold, test) probabilities."""
    extra_rows = pseudo_rows if use_pseudo else np.zeros(0, dtype=int)
    extra_labels = pseudo_labels if use_pseudo else np.zeros(0, dtype=int)
    oof, test = np.zeros(LABELLED), np.zeros(len(test_names))
    for fold_indices in folds:
        training = np.setdiff1d(np.arange(LABELLED), fold_indices)
        held_out, test_scores = svm_scores(np.concatenate((training, extra_rows)),
                                           np.concatenate((labels[training], extra_labels)), fold_indices, test_rows)
        oof[fold_indices] = held_out
        test += test_scores / len(folds)
    curve = LogisticRegression().fit(oof[:, None], labels)
    return curve.predict_proba(oof[:, None])[:, 1], curve.predict_proba(test[:, None])[:, 1]


def test_agreement(use_pseudo):
    """Agreement with the ensemble on its confident test clips, never scoring a clip that was trained on."""
    half = np.random.default_rng(SEED).integers(0, 2, len(pseudo_rows))
    agree = np.zeros(len(pseudo_rows), dtype=bool)
    for part in (0, 1):
        other = half != part if use_pseudo else np.zeros(len(half), dtype=bool)
        scores, = svm_scores(np.concatenate((np.arange(LABELLED), pseudo_rows[other])),
                             np.concatenate((labels, pseudo_labels[other])), pseudo_rows[half == part])
        agree[half == part] = (scores >= 0) == pseudo_labels[half == part]
    return agree.mean()


versions, agreement = {}, {}
for name, use_pseudo in (("labelled", False), ("pseudo", True)):
    versions[name] = cross_validate(use_pseudo)
    agreement[name] = test_agreement(use_pseudo)
    print(f"F, {name:<9} trained | {time.time() - start:.0f} s")


# %% [markdown]
# ## Results: F alone, and how different its mistakes are
#
# * **Out of fold**: accuracy on the 9000 labelled clips.
# * **Agreement on confident test clips**: the fair check described above; on labelled clips the same number is about 0.92.
# * **Error correlation** with each member: 0 = unrelated mistakes, 1 = the same mistakes.


# %%
# ------------------------------------------------------------
# F with and without pseudo-labels
# ------------------------------------------------------------
print("             OOF acc   OOF log loss   test masked   agreement, confident test clips   error correlation with A, B, C, D")
for name, (oof, test) in versions.items():
    wrong = (oof >= 0.5) != labels
    correlations = [np.corrcoef(wrong, (member >= 0.5) != labels)[0, 1] for member, _ in members.values()]
    print(f"F, {name:<9} {accuracy(oof, labels):.4f}   {log_loss(oof, labels):.4f}         {np.mean(test >= 0.5):.3f}"
          f"         {agreement[name]:.3f}                             {'  '.join(f'{value:.2f}' for value in correlations)}")

np.savez(PROBABILITIES, names=np.asarray(test_names), labels=labels, out_of_fold=versions["labelled"][0],
         test=versions["labelled"][1], out_of_fold_pseudo=versions["pseudo"][0], test_pseudo=versions["pseudo"][1],
         pseudo_indices=pseudo_indices, pseudo_labels=pseudo_labels)
print(f"saved {PROBABILITIES.name}")


# %% [markdown]
# ## The ensemble and the submission
#
# `submission28.csv` = submission 24's four members (weight 1 each) + F (`F_WEIGHT`), and E if `INCLUDE_E`. The table shows both versions of F at half and full weight: out-of-fold accuracy, the labelled clips fixed and broken, and the test labels that change against submission 24.
#
# The labelled clips favour F more than the test set does, because F copes less well with new recordings; that is why half weight is the default. To try another combination, change the settings in this cell and run only this one.


# %%
# ------------------------------------------------------------
# base ensemble + F (+ E), submission28.csv
# ------------------------------------------------------------
# F_VERSION, F_WEIGHT, INCLUDE_E = "pseudo", 1.0, False      # uncomment to change them without retraining
others_oof, others_test = [oof for oof, _ in members.values()], [test for _, test in members.values()]
if INCLUDE_E:
    e_oof, e_test = load_member(*E_MEMBER)
    others_oof, others_test = others_oof + [e_oof], others_test + [e_test]


def add_f(name, weight):
    """(out-of-fold, test) probabilities of the other members + F."""
    total = len(others_oof) + weight
    return ((np.sum(others_oof, axis=0) + weight * versions[name][0]) / total,
            (np.sum(others_test, axis=0) + weight * versions[name][1]) / total)


base_labels, base_right = base_test >= 0.5, (base_oof >= 0.5) == labels
print(f"submission 24: out of fold {accuracy(base_oof, labels):.4f}, log loss {log_loss(base_oof, labels):.4f}, "
      f"test masked {base_labels.mean():.3f}")
if INCLUDE_E:
    print("E (try 28) is included in every row below")
for name in versions:
    for weight in (0.5, 1.0):
        oof, test = add_f(name, weight)
        right, changed = (oof >= 0.5) == labels, (test >= 0.5) != base_labels
        print(f"  + {weight} x F, {name:<9} out of fold {accuracy(oof, labels):.4f} (fixes {np.sum(right & ~base_right)}, "
              f"breaks {np.sum(base_right & ~right)}), log loss {log_loss(oof, labels):.4f}, test masked "
              f"{np.mean(test >= 0.5):.3f}, {changed.sum()} test labels change ({np.sum(changed & (test >= 0.5))} to mask, "
              f"{np.sum(changed & (test < 0.5))} to no mask)")

submission = (add_f(F_VERSION, F_WEIGHT)[1] >= 0.5).astype(int)
with SUBMISSION_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(("name", "label"))
    writer.writerows(zip(test_names, submission))
print(f"saved {SUBMISSION_FILE.name}: submission 24's members + {F_WEIGHT} x F ({F_VERSION})" + (" + E" if INCLUDE_E else ""))
