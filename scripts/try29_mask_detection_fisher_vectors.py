import matplotlib

matplotlib.use("Agg")     # figures are saved to files, never shown in a window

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


# F_WEIGHT is F's weight relative to one other member: one half gave most of the out-of-fold gain
# of full weight while changing about half as many test labels


# ------------------------------------------------------------
# paths and settings
# ------------------------------------------------------------
F_VERSION = "pseudo"         # F in the submission: "pseudo" or "labelled" (no pseudo-labels)
F_WEIGHT = 0.5               # relative to one other member (1 = the same weight)
INCLUDE_E = False            # True: also add member E (try 28), weight 1

# the repository root is the first folder (here or above) that holds train.txt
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
SUBMISSION_FILE = ROOT_DIR / "submissions" / "submission28.csv"
BASE_SUBMISSION = ROOT_DIR / "submissions" / "submission24.csv"          # the base ensemble, 0.853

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
SAMPLE_RATE = 16_000  # every clip is 1 s of 16 kHz audio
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

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9a9a9a"


# manifests, audio loader and folds from try 8's definitions, so the clip order and folds are
# every other member's; the four members must reproduce submission24.csv exactly


# ------------------------------------------------------------
# labels, folds, saved predictions
# ------------------------------------------------------------
# to use exactly the same models, features and test-time augmentation as when a member was trained,
# the definitions of its training script
# runs the top part of another try's script so I get exactly the same model classes, augmentation and
# TTA. a bit hacky, but copying all that code again would be worse
def load_definitions(script_name):
    # run a training script's definition parts (everything above its end-of-definitions marker) in a
    # namespace
    source = (SCRIPTS_DIR / script_name).read_text(encoding="utf-8")
    # everything above the marker line
    source = source[: source.index("# ===== end of definitions: everything below loads the data and trains =====")]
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
    probabilities = np.clip(probabilities, 1e-6, 1 - 1e-6)  # avoid log(0)
    return float(-np.mean(truth * np.log(probabilities) + (1 - truth) * np.log(1 - probabilities)))


members = {name: load_member(*spec) for name, spec in BASE_MEMBERS.items()}
base_oof = np.mean([oof for oof, _ in members.values()], axis=0)
base_test = np.mean([test for _, test in members.values()], axis=0)
with BASE_SUBMISSION.open(encoding="utf-8") as file:
    rows = {row["name"]: int(row["label"]) for row in csv.DictReader(file)}
assert np.array_equal([rows[name] for name in test_names], base_test >= 0.5), "members don't reproduce submission 24"
print(f"{LABELLED} labelled and {len(test_names)} test clips; submission 24 reproduced, "
      f"out of fold {accuracy(base_oof, labels):.4f}")


# 48 numbers per 10 ms frame: log power in 40 equal-width bands (0-8 kHz) minus the clip's mean,
# summarized by a cosine transform into 24 numbers that describe the spectrum's shape


# ------------------------------------------------------------
# 48 numbers per frame, for every clip
# ------------------------------------------------------------
# same triangles as the mel filterbank but equally spaced in Hz, so 3-8 kHz keeps its detail
# (on the mel scale the high bands are very wide)
def linear_filterbank():
    # vars:
    #   freqs = Hz of every rfft bin
    #   centers = triangle centres, equally spaced in Hz (first and last are dropped)
    #   bw = distance between two centres = half a triangle
    freqs = np.fft.rfftfreq(WINDOW, 1 / SAMPLE_RATE)
    centers = np.linspace(0, SAMPLE_RATE / 2, BANDS + 2)
    bw = centers[1] - centers[0]
    return np.clip(1 - np.abs(freqs[None] - centers[1:-1, None]) / bw, 0, None).astype(np.float32)


# basically MFCCs but on linear bands: log band energies -> dct -> keep 24 numbers.
# deltas = how the 24 numbers change, regression over +-2 frames (formula copied from the usual
# MFCC delta definition)
def clip_frames(audio, filters, window):
    # (frames, 48) features and (frames, 40) band levels of a clip's non-silent frames
    # vars:
    #   frms = the clip cut into overlapping frames, already windowed
    #   pow_spec = energy per frequency bin and frame
    #   frame_db = loudness of every frame in dB
    #   not_quiet = frames within QUIET_LIMIT dB of the loudest one
    #   logb = log energy in each of the 40 linear bands
    #   ceps = cepstrum = dct of logb, the first 24 coefficients (like MFCCs)
    #   ceps_pad = ceps with 2 frames repeated at each end, for the deltas
    #   deltas = how fast every coefficient changes (slope over +-2 frames)
    frms = np.lib.stride_tricks.sliding_window_view(audio, WINDOW)[::HOP] * window
    pow_spec = np.abs(np.fft.rfft(frms, axis=1)) ** 2
    frame_db = 10 * np.log10(pow_spec.sum(axis=1) + 1e-8)
    not_quiet = frame_db > frame_db.max() - QUIET_LIMIT  # silent frames are left out
    # print(not_quiet.sum(), 'of', len(not_quiet), 'frames kept')
    logb = np.log(pow_spec @ filters.T + 1e-8)
    logb = logb - logb[not_quiet].mean()
    # cosine transform: the spectrum's shape in 24 numbers
    ceps = dct(logb, norm="ortho", axis=1)[:, :COEFFICIENTS]
    ceps_pad = np.pad(ceps, ((2, 2), (0, 0)), "edge")
    # regression slope over +-2 frames (delta features)
    deltas = (2 * (ceps_pad[4:] - ceps_pad[:-4]) + (ceps_pad[3:-1] - ceps_pad[1:-3])) / 10
    return np.hstack((ceps, deltas))[not_quiet].astype(np.float32), logb[not_quiet].astype(np.float32)


filters, window = linear_filterbank(), np.hanning(WINDOW).astype(np.float32)
files = ([m["TRAIN_DIR"] / name for name in train_names] + [m["VALIDATION_DIR"] / name for name in validation_names]
         + [m["TEST_DIR"] / name for name in test_names])
frames, band_levels = zip(*(clip_frames(m["load_audio"](path), filters, window) for path in files))
print(f"{sum(map(len, frames)):,} frames, {np.mean([len(clip) for clip in frames]):.0f} per clip | {time.time() - start:.0f} s")


# the dictionary is a Gaussian mixture learned from random frames of the labelled clips, without
# their labels


# ------------------------------------------------------------
# dictionary (Gaussian mixture), Fisher vectors, kernel
# ------------------------------------------------------------
def learn_dictionary():
    sample = np.concatenate(frames[:LABELLED])
    sample = sample[np.random.default_rng().choice(len(sample), DICTIONARY_FRAMES, replace=False)]
    center, scale = sample.mean(axis=0), sample.std(axis=0)
    mixture = GaussianMixture(GROUPS, covariance_type="diag", max_iter=40, reg_covar=1e-3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")           # 40 iterations are enough for a dictionary
        mixture.fit((sample - center) / scale)
    return mixture, center, scale


# for every 'typical sound' (gaussian) of the dictionary: how far are this clip's frames from it,
# and are they more/less spread out. I didn't fully derive the sqrt(weight)
# normalisations myself
def fisher_vector(clip, mixture, center, scale):
    # vars:
    #   z = the clip's frames, standardised
    #   resp = soft assignment of every frame to every gaussian (rows sum to 1)
    #   n_k = how many frames each gaussian gets (soft count)
    #   sum_x = sum of the frames assigned to each gaussian
    #   sum_x2 = same but squared, needed for the spread
    #   w = mixture weights of the gaussians
    #   mu = means of the gaussians
    #   var = variances (diagonal)
    #   u = first half of the FV: frames' shift from each mean
    #   v = second half: more or less spread than the gaussian
    #   fv = the fisher vector (6144 numbers)
    z = (clip - center) / scale
    resp = mixture.predict_proba(z)                              # (frames, groups)
    n_k = resp.sum(axis=0)[:, None]
    sum_x, sum_x2 = resp.T @ z, resp.T @ (z * z)
    w, mu, var = mixture.weights_[:, None], mixture.means_, mixture.covariances_
    # u_k: the frames' shift from the group's mean
    u = (sum_x - n_k * mu) / np.sqrt(var) / (len(z) * np.sqrt(w))
    # v_k: are the frames more or less spread out than the group usually is?
    v = ((sum_x2 - 2 * sum_x * mu + n_k * mu**2) / var - n_k) / (len(z) * np.sqrt(2 * w))
    fv = np.concatenate((u.ravel(), v.ravel()))
    # print(fv.shape, np.abs(fv).max())
    # signed square root, so a few large values don't dominate
    fv = np.sign(fv) * np.sqrt(np.abs(fv))
    return (fv / np.linalg.norm(fv)).astype(np.float32)


# kernel matrix for the SVM, computed once for all clips so every fold can reuse it
def rbf_kernel(vectors):
    # vars:
    #   part = labelled rows or test rows
    #   g = kernel width: 1 / (dims * variance), like sklearn's gamma='scale'
    for part in (slice(0, LABELLED), slice(LABELLED, None)):           # centre each set separately
        vectors[part] -= vectors[part].mean(axis=0)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    # RBF kernel exp(-gamma |a - b|^2); for unit vectors |a - b|^2 = 2 - 2 a.b
    g = 1.0 / (vectors.shape[1] * vectors.var())
    return np.exp(-g * np.clip(2.0 - 2.0 * (vectors @ vectors.T), 0, None)).astype(np.float32)


kernel = np.zeros((len(frames), len(frames)), dtype=np.float32)
for number in range(DICTIONARIES):
    dictionary = learn_dictionary()
    kernel += rbf_kernel(np.stack([fisher_vector(clip, *dictionary) for clip in frames])) / DICTIONARIES
    print(f"dictionary {number + 1}/{DICTIONARIES}: {GROUPS} groups, Fisher vectors of {2 * GROUPS * frames[0].shape[1]} "
          f"numbers | {time.time() - start:.0f} s")


# plot each group's typical spectrum, and how the same sounds change with a mask (masked minus
# unmasked level per band)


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
plt.close("all")
print("average change with a mask, over all sounds: "
      + ", ".join(f"{low}-{low + 2} kHz {change[:, low * 5 : low * 5 + 10].mean():+.2f} dB" for low in (0, 2, 4, 6)))


# Pseudo-labels: the 1088 test clips of tries 26-28 (submission 24's ensemble at least 85% sure,
# half mask, half no mask)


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


# Per fold, an SVM on the Fisher-vector kernel is trained on the other four folds (plus the
# pseudo-labelled clips) and scores its held-out fold and the test set.


# ------------------------------------------------------------
# SVMs on the Fisher vector kernel
# ------------------------------------------------------------
def svm_scores(training_rows, training_labels, *scored_rows):
    # vars:
    #   clf = the SVM, trained on the precomputed kernel
    clf = SVC(C=SVM_C, kernel="precomputed", cache_size=500).fit(kernel[np.ix_(training_rows, training_rows)], training_labels)
    return [clf.decision_function(kernel[np.ix_(rows, training_rows)]) for rows in scored_rows]


# same folds as the networks. svm scores aren't probabilities, that's why platt scaling at the end
def cross_validate(use_pseudo):
    # (out-of-fold, test) probabilities
    # vars:
    #   extra_idx = pseudo-labelled test clips (or nothing)
    #   extra_y = their ensemble labels
    #   oof_s = out-of-fold SVM scores
    #   test_s = test scores averaged over the folds
    #   train_idx = labelled clips not in the fold
    #   fold_s = scores of the held-out fold
    #   t_s = scores of the test clips from this fold's SVM
    #   platt = logistic curve score -> probability (Platt scaling)
    extra_idx = pseudo_rows if use_pseudo else np.zeros(0, dtype=int)
    # print(len(extra_idx), 'pseudo-labelled clips added')
    extra_y = pseudo_labels if use_pseudo else np.zeros(0, dtype=int)
    oof_s, test_s = np.zeros(LABELLED), np.zeros(len(test_names))
    for fold_indices in folds:
        train_idx = np.setdiff1d(np.arange(LABELLED), fold_indices)
        fold_s, t_s = svm_scores(np.concatenate((train_idx, extra_idx)),
                                           np.concatenate((labels[train_idx], extra_y)), fold_indices, test_rows)
        oof_s[fold_indices] = fold_s
        test_s += t_s / len(folds)
    # an SVM's score is a distance, not a probability: a 2-parameter logistic curve fitted on
    # the out-of-fold scores turns it into one (Platt scaling)
    platt = LogisticRegression().fit(oof_s[:, None], labels)
    return platt.predict_proba(oof_s[:, None])[:, 1], platt.predict_proba(test_s[:, None])[:, 1]


# A fair check on the test recordings: a model trained on a pseudo-labelled clip agrees with its
# label
# I don't have test labels, so: does F agree with the ensemble on its confident test clips, without
# having trained on those clips? that's why the pseudo clips are split in two halves
def test_agreement(use_pseudo):
    # agreement with the ensemble on its confident test clips, never scoring a clip that was trained
    # on
    # vars:
    #   coin = random 0/1 for every pseudo-labelled clip
    #   ok = does the model agree with the pseudo-label
    #   h = which half is being predicted right now
    #   use_rows = pseudo clips used for training (the other half)
    #   s = SVM scores of the predicted half
    coin = np.random.default_rng().integers(0, 2, len(pseudo_rows))
    ok = np.zeros(len(pseudo_rows), dtype=bool)
    for h in (0, 1):
        use_rows = coin != h if use_pseudo else np.zeros(len(coin), dtype=bool)
        s, = svm_scores(np.concatenate((np.arange(LABELLED), pseudo_rows[use_rows])),
                             np.concatenate((labels, pseudo_labels[use_rows])), pseudo_rows[coin == h])
        ok[coin == h] = (s >= 0) == pseudo_labels[coin == h]
    return ok.mean()


versions, agreement = {}, {}
for name, use_pseudo in (("labelled", False), ("pseudo", True)):
    versions[name] = cross_validate(use_pseudo)
    agreement[name] = test_agreement(use_pseudo)
    print(f"F, {name:<9} trained | {time.time() - start:.0f} s")


# F's out-of-fold accuracy, its agreement on confident test clips (about 0.92 on labelled clips),
# and its error correlation with each member (0 = unrelated mistakes)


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


# submission28.csv = submission 24's four members (weight 1 each) + F (F_WEIGHT), and E if
# INCLUDE_E; the table shows both versions of F at half and full weight


# ------------------------------------------------------------
# base ensemble + F (+ E), submission28.csv
# ------------------------------------------------------------
# F_VERSION, F_WEIGHT, INCLUDE_E = "pseudo", 1.0, False      # uncomment to change them without retraining
others_oof, others_test = [oof for oof, _ in members.values()], [test for _, test in members.values()]
if INCLUDE_E:
    e_oof, e_test = load_member(*E_MEMBER)
    others_oof, others_test = others_oof + [e_oof], others_test + [e_test]


def add_f(name, weight):
    # (out-of-fold, test) probabilities of the other members + F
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
