# try 15 (not submitted): shift each speaker cluster's predictions towards a 51% mask fraction
# run: python scripts/try15_mask_detection_speaker_clusters.py

import matplotlib

matplotlib.use("Agg")     # figures are saved to files, never shown in a window

import csv
import time
import wave
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np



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
SPLITS = {   # name: (manifest, audio folder, has labels)
    "train": (ROOT_DIR / "train.txt", ROOT_DIR / "train" / "train", True),
    "validation": (ROOT_DIR / "validation.txt", ROOT_DIR / "validation" / "validation", True),
    "test": (ROOT_DIR / "test.txt", ROOT_DIR / "test" / "test", False),
}
FEATURE_CACHE = OUTPUT_DIR / "speaker_features.npz"        # recomputed if missing (~1 min)
FIGURE = OUTPUT_DIR / "speaker_clusters.png"
SUBMISSION_FILE = ROOT_DIR / "submissions" / "submission17.csv"
REFERENCE_SUBMISSION = ROOT_DIR / "submissions" / "submission16.csv"       # A + B + C + D with AdaBN, 0.836

# members of the ensemble (saved predictions of tries 8, 9, 7b, 11)
CNN_SWA_PROBABILITIES = OUTPUT_DIR / "cnn_swa_probabilities.npz"                     # A
TRANSFORMER_SWA_PROBABILITIES = OUTPUT_DIR / "transformer_swa_probabilities.npz"     # B
SINCNET_LONG_PROBABILITIES = OUTPUT_DIR / "sincnet_long_probabilities.npz"           # C
SINCNET_ATTENTION_PROBABILITIES = OUTPUT_DIR / "sincnet_attention_probabilities.npz"  # D

SAMPLE_RATE = 16_000  # every clip is 1 s of 16 kHz audio
CLUSTER_COUNTS = (2, 4, 8, 12, 16, 24, 32)   # k values compared
CHOSEN_K = 16                                # k used for the detailed checks and the test set
PITCH_WEIGHT = 2.0       # pitch (3 numbers) weighs more than the 16 correlated spectral bands
STRENGTHS = (0.0, 0.25, 0.5, 0.75, 1.0)      # fraction of the per-cluster shift applied
RANDOM_REPEATS = 10                          # random clusterings for the baseline

# Write the corrected ensemble only if the checks below support it (see the conclusion).
WRITE_SUBMISSION = False
SUBMISSION_STRENGTH = 0.5

BLUE, ORANGE, GRAY, TEXT = "#257de0", "#f47230", "#9a9a9a", "#191919"


# speaker features should describe who is speaking but say little about the mask, which mostly
# removes energy above 4 kHz


# ------------------------------------------------------------
# read audio, compute pitch and low-band features
# ------------------------------------------------------------
def read_manifest(path, has_labels):
    # file names (and 0/1 labels) from a manifest such as train.txt
    names, labels = [], []
    with path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.reader(file):
            if not row:
                continue
            names.append(row[0].strip())
            if has_labels:
                labels.append(int(row[1]))
    return names, np.asarray(labels)


def load_audio(path):
    # one clip as float32 in [-1, 1), cut or zero-padded to exactly 1 s
    with wave.open(str(path), "rb") as wav_file:
        # 16-bit PCM samples, scaled to [-1, 1)
        audio = np.frombuffer(wav_file.readframes(wav_file.getnframes()), dtype="<i2")
    audio = audio.astype(np.float32) / 32768.0
    return np.pad(audio[:SAMPLE_RATE], (0, max(0, SAMPLE_RATE - audio.size)))


def speaker_features(batch):
    # pitch statistics, low-band (94-2094 Hz) and high-band (4-8 kHz) spectral shape
    batch = batch - batch.mean(axis=1, keepdims=True)

    # pitch: autocorrelation of 40 ms frames (hop 20 ms), lags for 60-400 Hz
    # pitch: 40 ms frames every 20 ms
    frames = np.lib.stride_tricks.sliding_window_view(batch, 640, axis=1)[:, ::320]
    frames = frames - frames.mean(axis=2, keepdims=True)
    energy = (frames ** 2).mean(axis=2)
    spectrum = np.fft.rfft(frames, n=2048, axis=2)
    # autocorrelation = inverse FFT of the power spectrum (Wiener-Khinchin)
    autocorrelation = np.fft.irfft(np.abs(spectrum) ** 2, axis=2)[..., :300]
    # normalise by lag 0 and undo the bias of the shrinking overlap at long lags
    autocorrelation = autocorrelation / np.maximum(autocorrelation[..., :1], 1e-12) \
        * (640 / (640 - np.arange(300)))
    # the pitch period is the lag of the highest autocorrelation peak between 60 and 400 Hz
    lowest_lag, highest_lag = SAMPLE_RATE // 400, SAMPLE_RATE // 60
    lag = lowest_lag + np.argmax(autocorrelation[..., lowest_lag:highest_lag], axis=2)
    peak = np.take_along_axis(autocorrelation, lag[..., None], axis=2)[..., 0]
    # voiced: periodic enough and loud enough
    voiced = (peak > 0.5) & (energy > 0.1 * energy.max(axis=1, keepdims=True))
    log_f0 = np.log2(SAMPLE_RATE / lag)
    pitch = np.full((len(batch), 3), np.nan)
    for clip, (is_voiced, values) in enumerate(zip(voiced, log_f0)):
        if is_voiced.sum() >= 3:
            pitch[clip] = np.median(values[is_voiced]), *np.percentile(values[is_voiced], (10, 90))

    # long-term average spectrum over the louder half of the frames (31.25 Hz bins)
    frames = np.lib.stride_tricks.sliding_window_view(batch, 512, axis=1)[:, ::160] * np.hanning(512)
    power = np.abs(np.fft.rfft(frames, axis=2)) ** 2
    frame_energy = power.sum(axis=2)
    # the long-term average spectrum over the louder half of the frames (the speech)
    loud = frame_energy >= np.median(frame_energy, axis=1, keepdims=True)
    average = (power * loud[..., None]).sum(axis=1) / loud.sum(axis=1, keepdims=True)
    low = np.log(average[:, 3:67].reshape(len(batch), 16, 4).mean(axis=2) + 1e-10)     # 94-2094 Hz
    high = np.log(average[:, 128:256].reshape(len(batch), 8, 16).mean(axis=2) + 1e-10)  # 4-8 kHz
    # subtracting the mean level makes the shape independent of loudness
    level = low.mean(axis=1, keepdims=True)
    return pitch, low - level, high - level


if not FEATURE_CACHE.exists():
    start, saved = time.time(), {}
    for split, (manifest, folder, has_labels) in SPLITS.items():
        names, split_labels = read_manifest(manifest, has_labels)
        parts = []
        for first in range(0, len(names), 500):      # 500 clips at a time keeps memory low
            batch = np.stack([load_audio(folder / name) for name in names[first:first + 500]])
            parts.append(speaker_features(batch))
        for index, key in enumerate(("pitch", "low", "high")):
            saved[f"{split}_{key}"] = np.concatenate([part[index] for part in parts])
        saved[f"{split}_labels"], saved[f"{split}_names"] = split_labels, np.asarray(names)
        print(f"{split}: {len(names)} clips, {time.time() - start:.0f} s")
    np.savez(FEATURE_CACHE, **saved)
features = np.load(FEATURE_CACHE)

labelled_pitch = np.concatenate([features["train_pitch"], features["validation_pitch"]])
labelled_low = np.concatenate([features["train_low"], features["validation_low"]])
labelled_high = np.concatenate([features["train_high"], features["validation_high"]])
labels = np.concatenate([features["train_labels"], features["validation_labels"]])
test_pitch, test_low = features["test_pitch"], features["test_low"]
test_names = list(features["test_names"])
print(f"clips without a pitch estimate: labelled {np.isnan(labelled_pitch[:, 0]).mean():.1%}, "
      f"test {np.isnan(test_pitch[:, 0]).mean():.1%} (filled with the median)")


# does each feature group predict the mask?


# ------------------------------------------------------------
# mask information in each feature group
# ------------------------------------------------------------
def auc(scores, truth):
    # area under the ROC curve, from ranks
    ranks = np.empty(len(scores))
    # AUC from the Mann-Whitney U statistic: the chance a random masked clip outranks a random
    # unmasked one
    ranks[np.argsort(scores)] = np.arange(1, len(scores) + 1)
    positive = truth == 1
    return (ranks[positive].sum() - positive.sum() * (positive.sum() + 1) / 2) \
        / (positive.sum() * (~positive).sum())


def logistic_cv_auc(x, truth, folds=5, l2=1e-2, steps=400):
    # cross-validated AUC of an L2-regularised logistic regression (gradient descent)
    x = np.nan_to_num((x - np.nanmean(x, 0)) / (np.nanstd(x, 0) + 1e-9))
    x = np.hstack([x, np.ones((len(x), 1))])                   # bias column
    order = np.random.default_rng().permutation(len(x))
    scores = np.zeros(len(x))
    for held_out in np.array_split(order, folds):
        training = np.setdiff1d(order, held_out)
        weights = np.zeros(x.shape[1])
        for _ in range(steps):
            probability = 1 / (1 + np.exp(-x[training] @ weights))
            # gradient of the L2-regularized logistic loss
            gradient = x[training].T @ (probability - truth[training]) / len(training) + l2 * weights
            weights -= 0.5 * gradient
        scores[held_out] = x[held_out] @ weights
    return auc(scores, truth)


feature_groups = {
    "pitch (3 statistics)": labelled_pitch,
    "low band, 94-2094 Hz (16 bands)": labelled_low,
    "pitch + low band (used for clustering)": np.hstack([labelled_pitch, labelled_low]),
    "high band, 4-8 kHz (where the mask acts)": labelled_high,
}
print("mask AUC, logistic regression, 5-fold CV on 9000 clips")
for name, values in feature_groups.items():
    print(f"  {name:<42} {logistic_cv_auc(values, labels):.3f}")


# k-means on the standardized pitch + low-band features, labelled and test clips separately (they
# contain different speakers)


# ------------------------------------------------------------
# k-means and silhouette, written in NumPy
# ------------------------------------------------------------
def clustering_features(pitch, low):
    values = np.hstack([pitch, low])
    values = np.where(np.isnan(values), np.nanmedian(values, axis=0), values)
    values = (values - values.mean(0)) / values.std(0)
    values[:, :3] *= PITCH_WEIGHT  # pitch weighs more than the 16 correlated spectral bands
    return values


def kmeans(x, k, n_init=5, iterations=100):
    # Lloyd's algorithm with k-means++ initialisation; returns the best of n_init runs
    rng = np.random.default_rng()
    best_inertia, best_assignment = np.inf, None
    for _ in range(n_init):
        # k-means++: each new centre is drawn with probability proportional to its squared distance
        # from the nearest centre so far
        centers = x[[rng.integers(len(x))]]
        for _ in range(k - 1):
            distance = ((x[:, None] - centers[None]) ** 2).sum(-1).min(1)
            centers = np.vstack([centers, x[rng.choice(len(x), p=distance / distance.sum())]])
        for _ in range(iterations):
            # Lloyd's step: assign to the nearest centre, then move each centre to its mean
            assignment = ((x[:, None] - centers[None]) ** 2).sum(-1).argmin(1)
            new_centers = np.array([x[assignment == c].mean(0) if np.any(assignment == c)
                                    else centers[c] for c in range(k)])
            if np.allclose(new_centers, centers):
                break
            centers = new_centers
        inertia = ((x - centers[assignment]) ** 2).sum()
        if inertia < best_inertia:
            best_inertia, best_assignment = inertia, assignment
    return best_assignment


def silhouette(x, assignment, sample=2000):
    # mean silhouette over a random sample of points
    index = np.random.default_rng().choice(len(x), min(sample, len(x)), replace=False)
    distance = np.sqrt(((x[index, None] - x[None, index]) ** 2).sum(-1))
    groups = assignment[index]
    values = []
    for i in range(len(index)):
        same = groups == groups[i]
        same[i] = False
        if not same.any():
            continue
        within = distance[i, same].mean()
        nearest = min(distance[i, groups == c].mean() for c in np.unique(groups) if c != groups[i])
        # silhouette s = (b - a) / max(a, b)
        values.append((nearest - within) / max(within, nearest))
    return float(np.mean(values))


labelled_x = clustering_features(labelled_pitch, labelled_low)
test_x = clustering_features(test_pitch, test_low)
labelled_clusters = {k: kmeans(labelled_x, k) for k in CLUSTER_COUNTS}
test_clusters = {k: kmeans(test_x, k) for k in CLUSTER_COUNTS}
silhouettes = {k: (silhouette(labelled_x, labelled_clusters[k]), silhouette(test_x, test_clusters[k]))
               for k in CLUSTER_COUNTS}
print(" k   silhouette: labelled   test")
for k, (labelled_score, test_score) in silhouettes.items():
    print(f"{k:2d}               {labelled_score:.3f}   {test_score:.3f}")


# the ensemble of submission 16 (A-D averaged): out-of-fold predictions on the labelled clips, TTA +
# AdaBN on the test set


# ------------------------------------------------------------
# ensemble predictions and the per-cluster logit shift
# ------------------------------------------------------------
cnn, transformer = np.load(CNN_SWA_PROBABILITIES), np.load(TRANSFORMER_SWA_PROBABILITIES)
sincnet, attention = np.load(SINCNET_LONG_PROBABILITIES), np.load(SINCNET_ATTENTION_PROBABILITIES)
assert np.array_equal(cnn["labels"], labels), "label order differs from the saved predictions"
assert list(cnn["names"]) == test_names, "test order differs from the saved predictions"
out_of_fold = np.mean([cnn["out_of_fold_swa"], transformer["out_of_fold_swa"],
                       sincnet["out_of_fold"][2], attention["out_of_fold_swa"]], axis=0)
test_probability = np.mean([cnn["test_swa_tta_adabn"], transformer["test_swa_tta_adabn"],
                            sincnet["sincnet_test_swa_tta_adabn"], attention["test_swa_tta_adabn"]], axis=0)
target = labels.mean()


def logit(probability):
    probability = np.clip(probability, 1e-6, 1 - 1e-6)
    return np.log(probability / (1 - probability))


def cluster_shift(probability, assignment, strength):
    # shift every cluster's logits towards a mean probability of `target`
    z = logit(probability)
    shifted = z.copy()
    for cluster in np.unique(assignment):
        members = assignment == cluster
        low, high = -10.0, 10.0
        for _ in range(50):                                  # bisection for the shift
            middle = (low + high) / 2
            if (1 / (1 + np.exp(-(z[members] - middle)))).mean() > target:
                low = middle
            else:
                high = middle
        shifted[members] = z[members] - strength * (low + high) / 2
    return 1 / (1 + np.exp(-shifted))


def accuracy(probability):
    return float(np.mean((probability >= 0.5) == labels))


print(f"ensemble out-of-fold accuracy, no correction: {accuracy(out_of_fold):.4f}")
print(f"test clips predicted masked (AdaBN): {np.mean(test_probability >= 0.5):.3f} "
      f"(labelled data: {target:.3f})")


# for every k: the spread of the clusters' true mask fractions against the spread chance alone would
# give (binomial), and the out-of-fold accuracy after the correction


# ------------------------------------------------------------
# does the clustering behave like balanced speakers on labelled data?
# ------------------------------------------------------------
rng = np.random.default_rng()
check = {}
print(" k   true mask fraction    spread (chance)   OOF acc, strength 0.5 / 1.0   random clusters")
for k in CLUSTER_COUNTS[1:]:
    assignment = labelled_clusters[k]
    sizes = np.bincount(assignment, minlength=k)
    fractions = np.array([labels[assignment == c].mean() for c in range(k)])
    # how far the clusters' true mask fractions are from 51.2%
    spread = np.sqrt(np.average((fractions - target) ** 2, weights=sizes))
    # the spread chance alone would give (binomial)
    chance = np.sqrt(np.average(target * (1 - target) / sizes, weights=sizes))
    real = {s: accuracy(cluster_shift(out_of_fold, assignment, s)) for s in STRENGTHS}
    # baseline: the same correction on random clusters of the same sizes
    random = {s: np.mean([accuracy(cluster_shift(out_of_fold, rng.permutation(assignment), s))
                          for _ in range(RANDOM_REPEATS)]) for s in STRENGTHS}
    check[k] = {"fractions": fractions, "sizes": sizes, "real": real, "random": random}
    print(f"{k:2d}   {fractions.min():.2f} - {fractions.max():.2f}         {spread:.3f} ({chance:.3f})"
          f"       {real[0.5]:.4f} / {real[1.0]:.4f}             {random[0.5]:.4f} / {random[1.0]:.4f}")


# The test clusters' predicted mask fractions, and how many labels the correction would change


# ------------------------------------------------------------
# test clusters and the size of the correction
# ------------------------------------------------------------
test_assignment = test_clusters[CHOSEN_K]
test_fractions = np.array([(test_probability[test_assignment == c] >= 0.5).mean()
                           for c in range(CHOSEN_K)])
print(f"test clusters (k={CHOSEN_K}): sizes {np.bincount(test_assignment).tolist()}")
print(f"  predicted masked per cluster: {np.round(test_fractions, 2).tolist()}")
with REFERENCE_SUBMISSION.open(encoding="utf-8") as file:
    reference = {row["name"]: int(row["label"]) for row in csv.DictReader(file)}
reference = np.array([reference[name] for name in test_names])
assert np.array_equal(reference, test_probability >= 0.5), "ensemble differs from submission 16"
for strength in STRENGTHS[1:]:
    corrected = cluster_shift(test_probability, test_assignment, strength)
    print(f"  strength {strength:.2f}: masked {np.mean(corrected >= 0.5):.3f}, "
          f"labels changed vs. submission 16: {np.sum((corrected >= 0.5) != reference)}")
# for comparison: one shift for the whole test set
global_shift = cluster_shift(test_probability, np.zeros(len(test_probability), dtype=int), 1.0)
print(f"  one global shift instead (whole test set to {target:.1%}): "
      f"labels changed {np.sum((global_shift >= 0.5) != reference)}")



# ------------------------------------------------------------
# silhouette, cluster balance, effect on OOF accuracy, test clusters
# ------------------------------------------------------------
figure, axes = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)

axis = axes[0, 0]
ks = list(silhouettes)
axis.plot(ks, [silhouettes[k][0] for k in ks], color=BLUE, linewidth=2, marker="o", label="labelled clips")
axis.plot(ks, [silhouettes[k][1] for k in ks], color=ORANGE, linewidth=2, marker="o", label="test clips")
axis.set_xlabel("number of clusters k")
axis.set_ylabel("silhouette score")
axis.set_title("How well separated the clusters are")
axis.legend(frameon=False)

axis = axes[0, 1]
entry = check[CHOSEN_K]
order = np.argsort(entry["fractions"])
half_width = 1.96 * np.sqrt(target * (1 - target) / entry["sizes"][order])
positions = np.arange(CHOSEN_K)
axis.fill_between(positions, target - half_width, target + half_width, color=GRAY, alpha=0.3,
                  step="mid", label="95% range from chance alone")
axis.scatter(positions, entry["fractions"][order], color=BLUE, s=36, zorder=2,
             label="true mask fraction")
axis.axhline(target, color=GRAY, linestyle="--", linewidth=1)
axis.set_xlabel(f"labelled cluster (k = {CHOSEN_K}), sorted")
axis.set_ylabel("share of clips masked")
axis.set_title("Are the labelled clusters half masked?")
axis.legend(frameon=False, loc="upper left")

axis = axes[1, 0]
axis.plot(STRENGTHS, [entry["real"][s] for s in STRENGTHS], color=BLUE, linewidth=2, marker="o",
          label="speaker-feature clusters")
axis.plot(STRENGTHS, [entry["random"][s] for s in STRENGTHS], color=GRAY, linewidth=2, marker="o",
          label="random clusters, same sizes")
axis.set_xlabel("correction strength")
axis.set_ylabel("ensemble out-of-fold accuracy")
axis.set_title(f"Effect of the correction on labelled clips (k = {CHOSEN_K})")
axis.legend(frameon=False)

axis = axes[1, 1]
order = np.argsort(test_fractions)
axis.bar(np.arange(CHOSEN_K), test_fractions[order], color=ORANGE, width=0.7)
axis.axhline(target, color=GRAY, linestyle="--", linewidth=1)
axis.set_xlabel(f"test cluster (k = {CHOSEN_K}), sorted")
axis.set_ylabel("share predicted masked (AdaBN)")
axis.set_title("Test clusters: share predicted masked")

for axis in axes.ravel():
    axis.grid(True, alpha=0.25)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
figure.savefig(FIGURE, dpi=150)
plt.close("all")
# on the labelled clips the clusters are not balanced speakers (low silhouette, mask fractions
# spread about twice as much as chance) and the correction lowers the out-of-fold accuracy


if WRITE_SUBMISSION:
    corrected = cluster_shift(test_probability, test_assignment, SUBMISSION_STRENGTH)
    predicted = (corrected >= 0.5).astype(int)
    with SUBMISSION_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("name", "label"))
        writer.writerows(zip(test_names, predicted))
    print(f"saved {SUBMISSION_FILE.name}: strength {SUBMISSION_STRENGTH}, mask fraction "
          f"{predicted.mean():.3f}, {np.sum(predicted != reference)} labels differ from submission 16")
else:
    print("no submission written (WRITE_SUBMISSION = False)")
