"""The figures that show the problems this project had to solve.

Run from the repository root:  python docs/make_problem_figures.py
Reads the audio, the predictions saved in mask_model_output/ and the domain-gap measurements of
tries 22-25, and writes to docs/figures/ (CPU only, about 2 minutes):

  ood_shift        the test clips differ from the labelled ones (distribution shift):
                   a. a t-SNE map of the clips by their average spectrum;
                   b. adversarial validation, a classifier that tells two sets apart (out of fold);
                   c. the same question asked on the networks' features (probe of tries 22-25).
  mask_vs_shift    what a mask does to the spectrum, next to how the test recordings differ from
                   the labelled ones: both remove high frequencies, so a model can confuse them.
  local_vs_public  validation and out-of-fold accuracy against the public test score of every
                   submission: local scores are 5-10 points too high and rank badly.
  unseen_speakers  the same kinds of model on speakers they know (out of fold) and on speakers they
                   never heard (trained without them), and how the share of clips called masked
                   tilts per speaker. The unseen predictions come from the unseen-speaker test of
                   the report (Section "Testing on speakers the models have never heard") and are
                   saved in unseen_speakers_probabilities.npz.
"""
import csv
import wave
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs" / "figures"
OUTPUT = ROOT / "mask_model_output"
SPLITS = (("train", "train.txt", ROOT / "train" / "train"), ("validation", "validation.txt", ROOT / "validation" / "validation"),
          ("test", "test.txt", ROOT / "test" / "test"))
SAMPLE_RATE, FFT, HOP, BANDS = 16_000, 512, 160, 64
COLORS = {"train": "#257de0", "validation": "#00b894", "test": "#f47230"}
TEXT, MUTED = "#191919", "#666666"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": "#e3e3e3", "grid.linewidth": 0.6, "legend.frameon": False,
})


def names_in(manifest):
    with (ROOT / manifest).open(newline="", encoding="utf-8-sig") as file:
        return [row[0].strip() for row in csv.reader(file) if row]


def mel_filters():
    """Triangular filters equally spaced on the mel scale, 60 Hz to 7.8 kHz."""
    frequencies = np.fft.rfftfreq(FFT, 1 / SAMPLE_RATE)
    mel = np.linspace(*(2595 * np.log10(1 + np.array([60, 7800]) / 700)), BANDS + 2)
    edges = 700 * (10 ** (mel / 2595) - 1)
    return np.stack([np.clip(np.minimum((frequencies - low) / (center - low), (high - frequencies) / (high - center)), 0, None)
                     for low, center, high in zip(edges[:-2], edges[1:-1], edges[2:])])


def describe(path, filters, window):
    """Mean and spread of each band's log energy over the clip's loud frames, with the clip's loudness removed."""
    with wave.open(str(path), "rb") as file:
        x = np.frombuffer(file.readframes(file.getnframes()), dtype="<i2").astype(np.float32) / 32768
    power = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, FFT)[::HOP] * window, axis=1)) ** 2
    bands = np.log(power @ filters.T + 1e-8)
    level = bands.mean(1)
    loud = bands[level > level.max() - 3]          # about 30 dB below the loudest frame (natural log)
    return np.r_[loud.mean(0) - loud.mean(), loud.std(0)]


filters, window = mel_filters(), np.hanning(FFT)
features, sets = [], []
for name, manifest, directory in SPLITS:
    for clip in names_in(manifest):
        features.append(describe(directory / clip, filters, window))
        sets.append(name)
features, sets = np.array(features), np.array(sets)
features_raw = features.copy()
features = (features - features.mean(0)) / features.std(0)
print({name: int(np.sum(sets == name)) for name, *_ in SPLITS}, "clips described")


# b. adversarial validation, out of fold: can a classifier tell the two sets apart?
def out_of_fold_scores(rows, target):
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1)
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    return cross_val_predict(model, features[rows], target, cv=folds, method="predict_proba")[:, 1]


labelled = np.flatnonzero(sets != "test")
pair_rows = np.flatnonzero(sets != "test")
train_vs_validation = out_of_fold_scores(pair_rows, (sets[pair_rows] == "validation").astype(int))
auc_train_validation = roc_auc_score(sets[pair_rows] == "validation", train_vs_validation)
everything = np.arange(len(sets))
labelled_vs_test = out_of_fold_scores(everything, (sets == "test").astype(int))
auc_labelled_test = roc_auc_score(sets == "test", labelled_vs_test)
print(f"adversarial validation AUC: train vs validation {auc_train_validation:.3f}, train + validation vs test {auc_labelled_test:.3f}")

# a. map: t-SNE of the clips (all test clips, and as many labelled ones), after PCA to 30 numbers
generator = np.random.default_rng(0)
shown = np.r_[np.sort(generator.choice(labelled, 3000, replace=False)), np.flatnonzero(sets == "test")]
points = TSNE(2, perplexity=40, init="pca", random_state=0).fit_transform(PCA(30, random_state=0).fit_transform(features[shown]))

# c. the domain-gap probe inside the networks, saved by tries 22-25 (mean over the 5 folds)
probe_rows = [("A. CNN", "cnn_swa_pseudo_dann"), ("B. CNN + transformer", "transformer_swa_pseudo_dann"),
              ("C. SincNet", "sincnet_long_pseudo_dann"), ("D. SincNet + attention", "sincnet_attention_dann")]
probe = [(name, *(np.load(OUTPUT / f"{file}_probabilities.npz")[key].mean() for key in ("domain_gap_before", "domain_gap_after")))
         for name, file in probe_rows]

figure, axes = plt.subplots(1, 3, figsize=(13, 4.0), constrained_layout=True, gridspec_kw={"width_ratios": (1.15, 1, 1)})
axis = axes[0]
for name in ("train", "validation", "test"):
    chosen = sets[shown] == name
    axis.scatter(*points[chosen].T, s=3, alpha=0.5, color=COLORS[name], edgecolors="none",
                 label=f"{name} ({np.sum(sets == name)} clips)")
axis.set_xticks([])
axis.set_yticks([])
axis.set_title("a. Clips by their average spectrum (t-SNE;\n3000 labelled and all 3000 test clips)")
legend = axis.legend(loc="lower left", fontsize=7.5, markerscale=4)

axis = axes[1]
bins = np.linspace(0, 1, 41)
axis.hist(labelled_vs_test[sets != "test"], bins=bins, density=True, color=COLORS["train"], alpha=0.7, label="train + validation clips")
axis.hist(labelled_vs_test[sets == "test"], bins=bins, density=True, color=COLORS["test"], alpha=0.7, label="test clips")
axis.set_xlabel("classifier's P(clip is from the test set), out of fold")
axis.set_ylabel("density")
axis.set_title("b. Can a classifier tell the sets apart?")
axis.text(0.5, 0.97, f"AUC train vs validation: {auc_train_validation:.2f}\nAUC train + validation vs test: {auc_labelled_test:.2f}",
          transform=axis.transAxes, ha="center", va="top", fontsize=8, color=TEXT)
axis.legend(loc="center right", fontsize=7.5)

axis = axes[2]
positions = np.arange(len(probe))
for position, (name, before, after) in zip(positions, probe):
    axis.plot([before, after], [position, position], color="#c9c9c9", linewidth=2, zorder=1)
    axis.scatter(before, position, color=MUTED, s=40, zorder=2, label="before fine-tuning" if position == 0 else None)
    axis.scatter(after, position, color=COLORS["test"], s=40, marker="s", zorder=2,
                 label="after DANN (with pseudo-labels for A-C)" if position == 0 else None)
    axis.text(before + 0.006, position + 0.15, f"{before:.2f}", fontsize=7.5, color=MUTED)
    axis.text(after - 0.006, position + 0.15, f"{after:.2f}", fontsize=7.5, color=TEXT, ha="right")
axis.axvline(0.5, color=MUTED, linestyle=":", linewidth=1)
axis.set_yticks(positions, [name for name, *_ in probe])
axis.set_xlim(0.48, 0.9)
axis.set_ylim(-0.6, len(probe) - 0.2)
axis.invert_yaxis()
axis.set_xlabel("probe AUC on the network's features (0.5 = no gap)")
axis.set_title("c. The gap inside the networks")
axis.legend(loc="lower left", fontsize=7.5)
axis.grid(True, axis="x")

for suffix in ("pdf", "png"):
    figure.savefig(FIGURES / f"ood_shift.{suffix}", dpi=170)
print("saved docs/figures/ood_shift.pdf and .png")
plt.close("all")


# ------------------------------------------------------------
# mask_vs_shift: the mask's effect on the spectrum, and the test set's
# ------------------------------------------------------------
raw = np.array(features_raw)
labels = np.load(OUTPUT / "cnn_swa_probabilities.npz")["labels"]
labelled_raw, test_raw = raw[sets != "test"][:, :BANDS], raw[sets == "test"][:, :BANDS]
db = 10 / np.log(10)                                     # natural-log power -> dB
mask_effect = db * (labelled_raw[labels == 1].mean(0) - labelled_raw[labels == 0].mean(0))
test_shift = db * (test_raw.mean(0) - labelled_raw.mean(0))
mel_points = np.linspace(*(2595 * np.log10(1 + np.array([60, 7800]) / 700)), BANDS + 2)[1:-1]
centres = 700 * (10 ** (mel_points / 2595) - 1) / 1000
correlation = np.corrcoef(mask_effect, test_shift)[0, 1]
predicted_share = {name: np.mean(np.load(OUTPUT / f"{file}_probabilities.npz")[key] >= 0.5)
                   for name, file, key in (("A", "cnn_swa", "test_swa_tta"), ("B", "transformer_swa", "test_swa_tta"),
                                           ("C", "sincnet_long", "sincnet_test_swa_tta"), ("D", "sincnet_attention", "test_swa_tta"))}
figure, axes = plt.subplots(1, 2, figsize=(11, 3.4), constrained_layout=True, gridspec_kw={"width_ratios": (1.6, 1)})
axis = axes[0]
axis.axhline(0, color=MUTED, linewidth=0.8)
axis.plot(centres, mask_effect, color=COLORS["train"], linewidth=2, label="masked - unmasked (labelled clips)")
axis.plot(centres, test_shift, color=COLORS["test"], linewidth=2, label="test - labelled clips")
axis.set_xlabel("frequency (kHz)")
axis.set_ylabel("difference of average level (dB)")
axis.set_title(f"a. A mask and the test recordings change the spectrum alike (correlation {correlation:.2f})")
axis.legend(loc="lower left", fontsize=8)
axis.grid(True, axis="y")
axis = axes[1]
names = list(predicted_share)
axis.bar(names, [100 * predicted_share[n] for n in names], color=COLORS["test"], width=0.6, label="test clips called masked")
axis.axhline(100 * labels.mean(), color=COLORS["train"], linestyle="--", linewidth=1.5, label=f"masked in the labelled data ({100 * labels.mean():.0f}%)")
for position, name in enumerate(names):
    axis.text(position, 100 * predicted_share[name] + 0.8, f"{100 * predicted_share[name]:.0f}%", ha="center", fontsize=8, color=TEXT)
axis.set_ylim(40, 75)
axis.set_ylabel("%")
axis.set_title("b. Test clips called masked, per member")
axis.legend(loc="upper right", fontsize=7.5)
axis.grid(True, axis="y")
for suffix in ("pdf", "png"):
    figure.savefig(FIGURES / f"mask_vs_shift.{suffix}", dpi=170)
print(f"saved mask_vs_shift: correlation {correlation:.2f}, predicted masked {predicted_share}")
plt.close("all")


# ------------------------------------------------------------
# local_vs_public: local scores against the public test score
# ------------------------------------------------------------
# (submission, validation.txt accuracy, out-of-fold accuracy, public score); docs/submissions.md
local = [(2, .863, None, .730), (3, .882, None, .744), (4, .840, .846, .759), (5, .854, None, .770),
         (6, .892, None, .800), (8, .891, .901, .803), (9, .899, .900, .814), (10, .901, .916, .813),
         (11, .910, .920, .820), (12, .898, None, .768), (13, .895, .907, .813), (14, .920, .931, .830),
         (15, .900, .911, .813), (16, .920, .931, .836), (17, .924, None, .843), (21, .926, None, .852),
         (24, .922, .934, .853), (28, .930, .940, .850), (30, .932, .943, .856)]
figure, axis = plt.subplots(figsize=(5.2, 4.6), constrained_layout=True)
axis.plot([0.72, 0.95], [0.72, 0.95], color=MUTED, linestyle=":", linewidth=1, label="local = public")
validation = np.array([(v, p) for _, v, _, p in local])
oof = np.array([(o, p) for _, _, o, p in local if o is not None])
axis.scatter(*validation.T, s=30, color=COLORS["validation"], edgecolors="white", zorder=3, label="validation.txt accuracy")
axis.scatter(*oof.T, s=30, marker="s", color=COLORS["train"], edgecolors="white", zorder=3, label="out-of-fold accuracy (9000 clips)")
for number, value, _, public in local:
    if number in (2, 3, 12, 16, 30):
        axis.annotate(f"sub. {number}", (value, public), xytext=(5, -3), textcoords="offset points", fontsize=7.5, color=TEXT)
axis.set_xlim(0.72, 0.95)
axis.set_ylim(0.72, 0.95)
axis.set_aspect("equal")
axis.set_xlabel("local accuracy (labelled speakers)")
axis.set_ylabel("public test accuracy (new speakers)")
axis.set_title("Local scores are 5-10 points too high")
axis.legend(loc="upper left", fontsize=7.5)
axis.grid(True)
for suffix in ("pdf", "png"):
    figure.savefig(FIGURES / f"local_vs_public.{suffix}", dpi=170)
print("saved local_vs_public")
plt.close("all")


# ------------------------------------------------------------
# unseen_speakers: known speakers against never-heard ones
# ------------------------------------------------------------
unseen = np.load(OUTPUT / "unseen_speakers_probabilities.npz")
rows, speaker = unseen["rows"], unseen["speaker"]
truth = labels[rows]
known = {"A. CNN": np.load(OUTPUT / "cnn_swa_probabilities.npz")["out_of_fold_swa"][rows],
         "C. SincNet": np.load(OUTPUT / "sincnet_attention_probabilities.npz")["members_out_of_fold"][2][rows],
         "F. Fisher vectors + SVM": np.load(OUTPUT / "fisher_vector_probabilities.npz")["out_of_fold"][rows]}
never = {"A. CNN": unseen["A_unseen"], "C. SincNet": unseen["C_unseen"], "F. Fisher vectors + SVM": unseen["F_unseen"]}
known["average of the three"] = np.mean(list(known.values()), axis=0)
never["average of the three"] = np.mean(list(never.values()), axis=0)
accuracy = lambda p: float(np.mean((p >= 0.5) == truth))
figure, axes = plt.subplots(1, 2, figsize=(12, 3.8), constrained_layout=True, gridspec_kw={"width_ratios": (1, 1.25)})
axis = axes[0]
positions = np.arange(len(known))
for shift, values, color, name in ((-0.18, known, COLORS["train"], "speakers the model knows (out of fold)"),
                                   (0.18, never, COLORS["test"], "speakers it never heard")):
    heights = [accuracy(values[n]) for n in known]
    axis.bar(positions + shift, heights, width=0.34, color=color, label=name)
    for position, height in zip(positions, heights):
        axis.text(position + shift, height + 0.005, f"{height:.2f}", ha="center", fontsize=7.5, color=TEXT)
axis.set_xticks(positions, [n.replace(" + ", " +\n").replace("average of", "average\nof") for n in known], fontsize=8)
axis.set_ylim(0.5, 1.08)
axis.set_ylabel("accuracy on the same 6785 clips")
axis.set_title("a. The same models on known and on new speakers")
axis.legend(loc="upper center", fontsize=7.5, ncols=2)
axis.grid(True, axis="y")
axis = axes[1]
people = sorted(np.unique(speaker), key=lambda k: np.mean(never["average of the three"][speaker == k] >= 0.5))
x = np.arange(len(people))
true_share = [np.mean(truth[speaker == k]) for k in people]
axis.scatter(x, [np.mean(known["average of the three"][speaker == k] >= 0.5) for k in people], color=COLORS["train"], s=36,
             label="called masked, known speaker", zorder=3)
axis.scatter(x, [np.mean(never["average of the three"][speaker == k] >= 0.5) for k in people], color=COLORS["test"], s=36,
             marker="s", label="called masked, never-heard speaker", zorder=3)
axis.scatter(x, true_share, color=TEXT, marker="_", s=300, linewidths=2, label="truly masked", zorder=2)
for position, k in enumerate(people):
    own = speaker == k
    right = np.mean((never["average of the three"][own] >= 0.5) == truth[own])
    axis.text(position, 0.03, f"{right:.2f}", ha="center", fontsize=7, color=COLORS["test"])
axis.set_xticks(x, [f"spk {i + 1}" for i in x], fontsize=8)
axis.set_ylim(0, 1)
axis.set_ylabel("share of the speaker's clips")
axis.set_title("b. A new voice tilts all its clips one way (numbers: accuracy on it)")
axis.legend(loc="upper left", fontsize=7.5)
axis.grid(True, axis="y")
for suffix in ("pdf", "png"):
    figure.savefig(FIGURES / f"unseen_speakers.{suffix}", dpi=170)
print("saved unseen_speakers:", {n: (round(accuracy(known[n]), 3), round(accuracy(never[n]), 3)) for n in known})
