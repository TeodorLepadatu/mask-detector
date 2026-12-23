import matplotlib

matplotlib.use("Agg")     # figures are saved to files, never shown in a window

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


# F_WEIGHT is F's weight relative to one other member (one half for submission 29, 1 for 30)


# ------------------------------------------------------------
# paths and settings
# ------------------------------------------------------------
F_WEIGHT = 0.5               # relative to one other member (1 = the same weight)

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
PROBABILITIES = OUTPUT_DIR / "fisher_network_probabilities.npz"
FIGURE = OUTPUT_DIR / "fisher_network_training.png"
SUBMISSION_FILE = ROOT_DIR / "submissions" / "submission29.csv"
PREVIOUS_SUBMISSION = ROOT_DIR / "submissions" / "submission28.csv"      # the SVM version, 0.850
BASE_SUBMISSION = ROOT_DIR / "submissions" / "submission24.csv"          # the base ensemble, 0.853

# the base ensemble's members: (file, out-of-fold key, AdaBN test key)
SWA_KEYS = ("out_of_fold_swa", "test_swa_tta_adabn")
BASE_MEMBERS = {
    "A (try 8)": ("cnn_swa_probabilities.npz", *SWA_KEYS),
    "B, pseudo + DANN (try 25)": ("transformer_swa_pseudo_dann_probabilities.npz", *SWA_KEYS),
    "C, DANN (try 23)": ("sincnet_long_dann_probabilities.npz", *SWA_KEYS),
    "D, pseudo + DANN (try 22)": ("sincnet_attention_dann_probabilities.npz", *SWA_KEYS),
}

# frame features
SAMPLE_RATE = 16_000  # every clip is 1 s of 16 kHz audio
WINDOW, HOP = 512, 160       # 32 ms windows every 10 ms
BANDS = 40                   # equal-width bands, 0-8 kHz (linear scale: more detail at 3-8 kHz)
COEFFICIENTS = 24            # spectrum shape per frame (+ 24 for its change over time)
QUIET_LIMIT = 30.0           # frames more than 30 dB below the clip's loudest are left out

# Fisher vectors (as try 29)
GROUPS = 64                  # size of the dictionary
DICTIONARIES = 3             # dictionaries from different random starts; one network each, averaged
DICTIONARY_FRAMES = 150_000  # random frames each dictionary is learned from
PSEUDO_THRESHOLD = 0.85      # test clips with ensemble P(mask) >= 0.85 or <= 0.15, balanced
HIDDEN = 1024                # two hidden layers of this size
DROPOUT = 0.7                # strong, because there are 6144 inputs and only about 8300 training clips
INPUT_DROPOUT = 0.35
EPOCHS = 40
BATCH_SIZE = 64
LEARNING_RATE = 1e-3         # peak of a one-cycle schedule (up, then down to almost 0)
WEIGHT_DECAY = 0.1
# never tuned this one, 0.2-0.4 seems to be what people use
MIXUP_ALPHA = 0.4
DOMAIN_BATCH = 32            # labelled clips and test clips per step, each
LAMBDA_MAX = 0.5             # strength of the gradient reversal at the end of its ramp (as tries 22-27)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
# dictionary (Gaussian mixture), Fisher vectors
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


vector_sets = []
for number in range(DICTIONARIES):
    dictionary = learn_dictionary()
    vectors = np.stack([fisher_vector(clip, *dictionary) for clip in frames])
    for rows in (slice(0, LABELLED), slice(LABELLED, None)):           # centre each set separately
        vectors[rows] -= vectors[rows].mean(axis=0)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    # unit vectors scaled so each input has about unit size
    vector_sets.append(torch.from_numpy(vectors * np.sqrt(vectors.shape[1])).float().to(DEVICE))
    print(f"dictionary {number + 1}/{DICTIONARIES}: {GROUPS} groups, Fisher vectors of {vectors.shape[1]} numbers | "
          f"{time.time() - start:.0f} s")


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


# the network: 6144 inputs -> 1024 -> 1024 -> one logit, with BatchNorm, ReLU and strong dropout


# ------------------------------------------------------------
# network, domain head, training
# ------------------------------------------------------------
# domain-adversarial training (DANN)
# the whole DANN trick: forward = identity, backward = gradient * -lambda.
# so the feature extractor gets pushed to make the domain head WRONG. took me a while before
# this made sense
class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(context, inputs, strength):
        context.strength = strength
        return inputs.view_as(inputs)

    @staticmethod
    def backward(context, gradient):
        # reversed and scaled; no gradient for the strength itself
        return -context.strength * gradient, None


# just an MLP. a CNN makes no sense here: the order of the 64 'sounds' in the fisher vector is arbitrary
def make_network(inputs):
    # (hidden layers, mask head, domain head)
    body = nn.Sequential(nn.Dropout(INPUT_DROPOUT), nn.Linear(inputs, HIDDEN), nn.BatchNorm1d(HIDDEN), nn.ReLU(),
                         nn.Dropout(DROPOUT), nn.Linear(HIDDEN, HIDDEN), nn.BatchNorm1d(HIDDEN), nn.ReLU())
    mask_head = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(HIDDEN, 1))
    domain_head = nn.Sequential(nn.Linear(HIDDEN, 256), nn.LeakyReLU(0.01), nn.Linear(256, 1))
    return body.to(DEVICE), mask_head.to(DEVICE), domain_head.to(DEVICE)


# target of every row: the label, the pseudo-label, or NaN for test clips without one
targets_by_row = torch.full((LABELLED + len(test_names),), float("nan"))
targets_by_row[:LABELLED] = torch.from_numpy(labels).float()
targets_by_row[pseudo_rows] = torch.from_numpy(pseudo_labels).float()
targets_by_row = targets_by_row.to(DEVICE)
domain_targets = torch.cat((torch.zeros(DOMAIN_BATCH), torch.ones(DOMAIN_BATCH))).to(DEVICE)


# mixup + pseudo-labels + DANN all in one loop, like tries 25-27 but on fisher vectors
def train_network(vectors, labelled_rows):
    # train on these labelled rows + the pseudo-labelled clips; logits of all clips, domain head
    # accuracy
    # vars:
    #   train_rows = labelled rows + pseudo-labelled test rows
    #   n_batches = batches per epoch
    #   all_params = body + both heads
    #   opt = AdamW
    #   sched = one-cycle: lr goes up, then down to ~0
    #   beta_dist = Beta(alpha, alpha), where the mixup weights come from
    #   dom_acc = domain head accuracy per epoch (should go towards 0.5)
    #   acc_sum = sum of the domain accuracies of this epoch
    #   perm = shuffled training rows
    #   batch_rows = rows of one batch
    #   lam_mix = mixup weight of every row
    #   other_rows = the row each one gets mixed with
    #   x_mix = mixed Fisher vectors
    #   y_mix = mixed targets
    #   src = labelled rows for the domain loss
    #   tgt = test rows for the domain loss
    #   h = output of the body for everything in the batch
    #   lam = DANN lambda right now
    #   dom_out = labelled / test logits after the reversal
    #   loss_total = mask loss + domain loss
    body, mask_head, domain_head = make_network(vectors.shape[1])
    labelled_rows = torch.as_tensor(labelled_rows, device=DEVICE)
    train_rows = torch.cat((labelled_rows, torch.as_tensor(pseudo_rows, device=DEVICE)))
    n_batches = len(train_rows) // BATCH_SIZE
    all_params = [*body.parameters(), *mask_head.parameters(), *domain_head.parameters()]
    opt = torch.optim.AdamW(all_params, LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    # learning rate up, then down to almost 0
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LEARNING_RATE, total_steps=EPOCHS * n_batches)
    beta_dist = torch.distributions.Beta(MIXUP_ALPHA, MIXUP_ALPHA)
    step, dom_acc = 0, []

    for _ in range(EPOCHS):
        body.train()
        mask_head.train()
        acc_sum = 0.0
        perm = train_rows[torch.randperm(len(train_rows), device=DEVICE)]
        for batch_rows in perm[: n_batches * BATCH_SIZE].split(BATCH_SIZE):
            lam_mix = beta_dist.sample((BATCH_SIZE, 1)).to(DEVICE)
            other_rows = batch_rows[torch.randperm(BATCH_SIZE, device=DEVICE)]
            # mixup on the Fisher vectors and their targets
            x_mix = lam_mix * vectors[batch_rows] + (1 - lam_mix) * vectors[other_rows]
            y_mix = lam_mix[:, 0] * targets_by_row[batch_rows] + (1 - lam_mix[:, 0]) * targets_by_row[other_rows]
            src = labelled_rows[torch.randint(len(labelled_rows), (DOMAIN_BATCH,), device=DEVICE)]
            # any test clip, with or without a pseudo-label
            tgt = torch.randint(LABELLED, len(vectors), (DOMAIN_BATCH,), device=DEVICE)

            h = body(torch.cat((x_mix, vectors[src], vectors[tgt])))
            # the DANN ramp of tries 22-27
            lam = LAMBDA_MAX * (2 / (1 + np.exp(-10 * step / (EPOCHS * n_batches))) - 1)
            dom_out = domain_head(GradientReversal.apply(h[BATCH_SIZE:], lam)).squeeze(1)
            loss_total = (F.binary_cross_entropy_with_logits(mask_head(h[:BATCH_SIZE]).squeeze(1), y_mix)
                    + F.binary_cross_entropy_with_logits(dom_out, domain_targets))
            opt.zero_grad()
            loss_total.backward()
            opt.step()
            sched.step()
            step += 1
            acc_sum = acc_sum + ((dom_out >= 0) == (domain_targets > 0.5)).float().mean().detach()
        dom_acc.append(float(acc_sum) / n_batches)

    body.eval()
    mask_head.eval()
    with torch.no_grad():
        return mask_head(body(vectors)).squeeze(1).cpu().numpy(), dom_acc


# one network per dictionary and fold; each fold averages its three networks' logits, and the
# five folds' test logits are averaged as well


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


# the network against the SVM, and its error correlation with each member (0 = unrelated mistakes)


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
plt.close("all")
# submission29.csv = submission 24's four members (weight 1 each) + F (F_WEIGHT); the table shows
# half and full weight


# ------------------------------------------------------------
# base ensemble + F, submission29.csv
# ------------------------------------------------------------
# F_WEIGHT = 1.0      # uncomment to change the weight without retraining
def add_f(weight):
    # (out-of-fold, test) probabilities of submission 24's members + F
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
