# Script version of mask_detection_linear_cnn.ipynb (try 28).
# Trains a fifth ensemble member, E: member A's residual CNN on linear-frequency, 3-channel
# spectrograms (three window lengths) instead of one mel spectrogram. Stage 1 trains it from
# scratch on the labelled clips (SWA + mixup + augmentation), with a check after fold 1;
# stage 2 fine-tunes it with pseudo-labels + DANN, as tries 25-27. Writes submission27.csv:
# the base ensemble's four members + E, 1/5 each, with AdaBN. Saves new files only
# (cnn_linear_*). A stopped run continues at the first unfinished fold.
#
# Every "# %%" line starts one notebook cell, in the notebook's order; "# %% [markdown]"
# cells hold the notebook's markdown text as comments. The only addition is the block
# right below.
#
# Run it from the repository root, or from any folder inside it:
#     python scripts/try28_mask_detection_linear_cnn.py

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
# # Surgical mask detection: try 28, a fifth member on linear-frequency spectrograms
#
# | submission | method | public test |
# |---|---|---|
# | 17 | members A + B + C + D with AdaBN, D retrained with pseudo-labels | 0.843 |
# | 21 | as 17, D and C fine-tuned with DANN | 0.852 |
# | 24 | as 21, B fine-tuned with pseudo-labels + DANN | **0.853** |
# | 25, 26 | as 24, then A, then C fine-tuned with pseudo-labels + DANN | (not known when this was written) |
#
# ## Why a new member
#
# The last tries improved the four existing members one at a time, for a few tenths of a point each. Those members come in two pairs that make nearly the same predictions: on the test set A and B (both on mel spectrograms) correlate at 0.90, C and D (both SincNets) at 0.95. Better versions of the same four models can't fix the clips that both pairs get wrong; a model that sees the sound differently can.
#
# ## Why linear-frequency, 3-channel spectrograms
#
# This is the input that won the original challenge on this task (ComParE 2020, Mask Sub-Challenge; Szep & Hariri, 80.1% balanced accuracy on their test set, against a 71.8% baseline). They compared linear and logarithmic frequency scales, and linear, 3-channel spectrograms were best. Their explanation: a logarithmic scale spends much of its resolution below 1 kHz, while their networks looked mostly at 3–5 kHz, where a mask changes the sound most. **A and B use the mel scale, which is such a scale.**
#
# * **Linear scale:** 128 bands of equal width from 0 to 8 kHz. On the mel scale, about 45 of the 128 bands lie below 1 kHz; here it is 16, and the 3–5 kHz region gets 32 bands.
# * **3 channels = 3 window lengths** (8, 32 and 64 ms). A short window shows *when* things happen (the burst of a "t" or "k"), a long one shows *which frequencies* (the harmonics of the voice). One spectrogram has to choose; three channels give the network all of them, aligned in time and frequency.
#
# Their networks were pretrained on ImageNet, which this project's rules don't allow. Only the input is borrowed here; the network is trained from scratch on the competition's data.
#
# ## Does it join the ensemble, and does it get all the tricks?
#
# **Yes, as a fifth member, E**, next to A, B, C and D with 1/5 of the weight each. It replaces nobody, because the point is to add a different opinion.
#
# **Yes, all the tricks, in the order that worked:**
#
# | stage | what | why |
# |---|---|---|
# | 1. from scratch, **labelled clips only** | augmentation (EQ/tilt, time and frequency warp, SpecAugment), mixup, SWA | as A (try 8) |
# | 2. fine-tuning | pseudo-labels + DANN | as B (try 25) and A (try 26) |
# | prediction | test-time augmentation (7 views), AdaBN on the test set | as every member |
#
# Pseudo-labels are kept out of stage 1 on purpose. They are the current ensemble's own answers: a model trained on them from the start learns to copy the ensemble, and a copy adds nothing to it. After stage 1, E has its own view of the problem; stage 2 then only adapts it to the test recordings. Both versions are saved and compared at the end.
#
# ## The check after fold 1
#
# Stage 1 takes most of the time, so fold 1 decides whether the rest is worth it. The run **stops** if, on fold 1's 1800 held-out clips, E is weaker than the original A **and** adding it to the ensemble doesn't improve the ensemble. One of the two is enough to continue: a model that is weaker alone can still help if its mistakes are different. (`IGNORE_CHECK = True` continues anyway.)
#
# If the run is interrupted, running the notebook again continues after the last finished fold.
#
# Runtime on the GTX 1650: about 1 hour until the fold-1 check, about 7 hours in total.
#
# **Files:** `cnn_linear_fold_model_*.pt`, `cnn_linear_probabilities.npz` (stage 1), `cnn_linear_pseudo_dann_fold_model_*.pt`, `cnn_linear_pseudo_dann_probabilities.npz` (stage 2); nothing existing is overwritten. **Submission:** `submission27.csv`.


# %%
"""Try 28: member E, a CNN on linear-frequency 3-channel spectrograms; submission27.csv."""

import csv
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, update_bn
from torch.utils.data import DataLoader, TensorDataset


# %% [markdown]
# ## Settings and paths
#
# `BASE_ENSEMBLE` is the submission whose four members E joins. It is set to 24, the best one with a known score. **If submission 25 or 26 scored higher, change it to "25" or "26"**; only the last cell depends on it (and the fold-1 check), so it can also be changed after the training.


# %%
# ------------------------------------------------------------
# paths and settings
# ------------------------------------------------------------
BASE_ENSEMBLE = "24"         # "24", "25" or "26": the four members E is added to
E_VERSION = "pseudo_dann"    # E in the submission: "pseudo_dann" (stage 2) or "labelled" (stage 1)
IGNORE_CHECK = False         # True: train all folds even if fold 1 doesn't pass the check

ROOT_DIR = Path.cwd().resolve()
if not (ROOT_DIR / "train.txt").exists():
    for parent in (ROOT_DIR, *ROOT_DIR.parents):
        if (parent / "train.txt").exists():
            ROOT_DIR = parent
            break
OUTPUT_DIR = ROOT_DIR / "mask_model_output"
SCRIPTS_DIR = ROOT_DIR / "scripts"
A_SCRIPT = "try08_mask_detection_cnn_swa.py"   # A's blocks, augmentation, mixup, TTA, AdaBN

# output: new files only
STAGE1_FOLD_MODEL = "cnn_linear_fold_model_{}.pt"
STAGE1_PROBABILITIES = OUTPUT_DIR / "cnn_linear_probabilities.npz"
STAGE2_FOLD_MODEL = "cnn_linear_pseudo_dann_fold_model_{}.pt"
STAGE2_PROBABILITIES = OUTPUT_DIR / "cnn_linear_pseudo_dann_probabilities.npz"
INPUT_PLOT = OUTPUT_DIR / "cnn_linear_input.png"
TRAINING_PLOT = OUTPUT_DIR / "cnn_linear_training.png"
SUBMISSION_FILE = ROOT_DIR / "submission27.csv"

# input features
WINDOWS = (128, 512, 1024)   # samples = 8, 32 and 64 ms: one channel each
FFT_SIZE = 1024              # shorter windows are zero-padded, so all channels share one frequency grid
HOP_SIZE = 160               # 10 ms -> 101 frames, as A and B
BANDS = 128                  # equal-width triangular bands, 0-8 kHz (160 or more: 2-3x slower on 4 GB)

# stage 1: from scratch on the labelled clips (A's recipe)
FOLDS = 5
EPOCHS = 200                 # as A
SWA_START = 160              # weights of epochs 161-200 are averaged, as A
LOG_EVERY = 10

# stage 2: pseudo-labels + DANN (as tries 25-27)
PSEUDO_SOURCE = "24"         # this submission's ensemble gives the pseudo-labels, as in tries 26 and 27
PSEUDO_THRESHOLD = 0.85      # keep test clips with ensemble P(mask) >= 0.85 or <= 0.15, balanced
FINETUNE_EPOCHS = 30
FINETUNE_SWA_START = 15      # weights of epochs 16-30 are averaged
DOMAIN_HEAD_LR = 1e-3
LAMBDA_MAX = 0.5             # strength of the gradient reversal at the end of the ramp
LAMBDA_GAMMA = 10.0          # ramp shape: lambda = LAMBDA_MAX * (2 / (1 + exp(-10 p)) - 1)
DOMAIN_BATCH = 16            # labelled clips and test clips per step, each
PROBE_STEPS = 400            # logistic-regression probe of the domain gap
SEED = 42

# saved members: (file, out-of-fold key, AdaBN test key)
SWA_KEYS = ("out_of_fold_swa", "test_swa_tta_adabn")
MEMBER_FILES = {
    "A": ("cnn_swa_probabilities.npz", *SWA_KEYS),
    "A-PSEUDO-DANN": ("cnn_swa_pseudo_dann_probabilities.npz", *SWA_KEYS),
    "B-PSEUDO-DANN": ("transformer_swa_pseudo_dann_probabilities.npz", *SWA_KEYS),
    "C-DANN": ("sincnet_long_dann_probabilities.npz", *SWA_KEYS),
    "C-PSEUDO-DANN": ("sincnet_long_pseudo_dann_probabilities.npz", *SWA_KEYS),
    "D-DANN": ("sincnet_attention_dann_probabilities.npz", *SWA_KEYS),
}
ENSEMBLES = {                # submission number: its members, 1/4 each
    "24": ["A", "B-PSEUDO-DANN", "C-DANN", "D-DANN"],
    "25": ["A-PSEUDO-DANN", "B-PSEUDO-DANN", "C-DANN", "D-DANN"],
    "26": ["A-PSEUDO-DANN", "B-PSEUDO-DANN", "C-PSEUDO-DANN", "D-DANN"],
}

BLUE, ORANGE, GRAY, GREEN = "#257de0", "#f47230", "#9a9a9a", "#2a9d5c"


# %% [markdown]
# ## The code shared with member A
#
# The definition cells of try 8 (everything before its "Load audio" cell) are run in their own namespace. E uses A's residual blocks, augmentation, mixup, optimiser, test-time augmentation and AdaBN unchanged, so the two models differ only in their input.
#
# The augmentation needs no changes for three channels: every clip gets one random EQ curve, one warp and one SpecAugment mask, applied to all its channels alike. The frequency warp even becomes more realistic, since stretching a *linear* frequency axis by 10% is what a 10% shorter vocal tract does.


# %%
# ------------------------------------------------------------
# load try 8's definitions
# ------------------------------------------------------------
def load_definitions(script_name):
    """Run a training script's definition cells (up to its 'Load audio' cell) in a namespace."""
    source = (SCRIPTS_DIR / script_name).read_text(encoding="utf-8")
    source = source[: source.index("# %% [markdown]\n# ## Load audio")]
    namespace = {"__name__": f"definitions of {script_name}"}
    exec(compile(source, script_name, "exec"), namespace)
    return namespace


m = load_definitions(A_SCRIPT)
m["SWA_START"] = SWA_START       # make_optimizer's cosine schedule ends where the averaging starts
DEVICE, BATCH_SIZE, SAMPLE_RATE = m["DEVICE"], m["BATCH_SIZE"], m["SAMPLE_RATE"]
print(f"device {DEVICE}; peak learning rate {m['LEARNING_RATE']}, SWA learning rate {m['SWA_LEARNING_RATE']}, "
      f"weight decay {m['WEIGHT_DECAY']}, mixup alpha {m['MIXUP_ALPHA']}")


# %% [markdown]
# ## The input: three linear-frequency spectrograms per clip
#
# For each window length: power spectrum, divided by the window's energy (so the three channels have comparable levels), summed into `BANDS` equal-width triangular bands, log. As for A, one number per clip (its mean over everything) is subtracted to remove loudness.
#
# All 12 000 clips are stored once, in half precision (about 1 GB), and batches are picked by index. Storing copies per fold, as the earlier notebooks do, would need several GB with three channels.


# %%
# ------------------------------------------------------------
# linear-frequency, multi-window log spectrograms
# ------------------------------------------------------------
def make_linear_filterbank(bands=None):
    bands = bands or BANDS
    edges = torch.linspace(0.0, SAMPLE_RATE / 2, bands + 2).view(-1, 1)
    frequencies = torch.linspace(0.0, SAMPLE_RATE / 2, FFT_SIZE // 2 + 1).view(1, -1)
    width = edges[1] - edges[0]
    filters = (1.0 - (frequencies - edges[1:-1]).abs() / width).clamp_min(0.0)
    assert (filters.sum(1) > 0).all(), "empty band: raise FFT_SIZE or lower BANDS"
    return filters


def make_spectrograms(audio, filters):
    """(clips, samples) on DEVICE -> (clips, windows, bands, frames), log power, per-clip mean removed."""
    channels = []
    for size in WINDOWS:
        window = torch.hann_window(size, periodic=False, device=audio.device)
        spectrum = torch.stft(audio, FFT_SIZE, HOP_SIZE, size, window, center=True, pad_mode="reflect",
                              return_complex=True)
        power = (spectrum.real**2 + spectrum.imag**2) / window.pow(2).sum()
        channels.append(torch.log((filters @ power).clamp_min(1e-10)))
    features = torch.stack(channels, dim=1)
    return features - features.mean(dim=(1, 2, 3), keepdim=True)


def load_features(files):
    """Half-precision spectrograms of all files, computed on DEVICE in small batches."""
    filters = make_linear_filterbank().to(DEVICE)
    features = None
    for first in range(0, len(files), 200):
        audio = np.stack([m["load_audio"](path) for path in files[first : first + 200]])
        batch = make_spectrograms(torch.from_numpy(audio).to(DEVICE), filters).half().cpu()
        if features is None:
            features = torch.empty((len(files), *batch.shape[1:]), dtype=torch.float16)
        features[first : first + len(batch)] = batch
    return features


# %% [markdown]
# ## The model, and helpers for the indexed data
#
# `LinearCNN` is A's network with three input channels: three residual blocks (32, 64, 128 channels), average pooling to 4 frequency × 6 time cells, a 128-number embedding, dropout, one logit. Every (channel, band) pair gets its own mean and standard deviation, computed on the fold's training clips.


# %%
# ------------------------------------------------------------
# member E's network; batches, normalisation, small metrics
# ------------------------------------------------------------
class LinearCNN(nn.Module):
    def __init__(self):
        super().__init__()
        block = m["ResidualBlock"]
        self.features = nn.Sequential(block(len(WINDOWS), 32), block(32, 64), block(64, 128),
                                      nn.AdaptiveAvgPool2d((4, 6)))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(128 * 4 * 6, 128), m["make_activation"](),
                                        nn.Dropout(0.35), nn.Linear(128, 1))

    def forward(self, inputs):
        return classify(self, embed(self, inputs))


def embed(model, inputs):
    """Forward pass up to the embedding: (batch, 128). inputs: normalised spectrograms."""
    return model.classifier[:3](model.features(inputs))            # flatten, linear, activation


def classify(model, embedding):
    """The rest of the forward pass: embedding -> logit."""
    return model.classifier[3:](embedding).squeeze(1)              # dropout, linear


def pick(indices):
    """Raw spectrograms of these clips (0-8999 labelled, 9000-11999 test), full precision, on DEVICE."""
    return features[torch.as_tensor(indices)].to(DEVICE).float()


def index_batches(indices, shuffle):
    """Batches of clip indices; a shuffled pass drops the last, smaller batch."""
    indices = torch.as_tensor(indices)
    if shuffle:
        indices = indices[torch.randperm(len(indices))]
        indices = indices[: len(indices) // BATCH_SIZE * BATCH_SIZE]
    return indices.split(BATCH_SIZE)


def normalization_stats(indices):
    """Mean and standard deviation per channel and band over these clips: (1, windows, bands, 1)."""
    total = squares = 0.0
    for batch in index_batches(indices, shuffle=False):
        values = pick(batch).double()
        total = total + values.sum(dim=(0, 3), keepdim=True)
        squares = squares + values.pow(2).sum(dim=(0, 3), keepdim=True)
    count = len(indices) * features.shape[-1]
    mean = total / count
    std = (squares / count - mean**2).clamp_min(0).sqrt().clamp_min(1e-5)
    return mean.float(), std.float()


def recompute_batchnorm(swa_model, indices, mean, std):
    """BatchNorm statistics of the averaged model on the clean normalised training clips."""
    update_bn(((pick(batch) - mean) / std for batch in index_batches(indices, shuffle=False)), swa_model)
    averaged = swa_model.module
    averaged.eval()
    return averaged


def held_out_accuracy(model, fold_indices, mean, std):
    return accuracy(m["predict"](model, features[fold_indices], mean, std), labels[fold_indices])


def accuracy(probabilities, truth):
    return float(np.mean((probabilities >= 0.5) == truth))


def log_loss(probabilities, truth):
    probabilities = np.clip(probabilities, 1e-6, 1 - 1e-6)
    return float(-np.mean(truth * np.log(probabilities) + (1 - truth) * np.log(1 - probabilities)))


def predict_all(model, fold_indices, mean, std):
    """Held-out fold (TTA) and test set (plain, TTA, TTA + AdaBN)."""
    adapted = m["adapt_batchnorm"](model, test_features, mean, std)
    return {"held_out": m["predict_tta"](model, features[fold_indices], mean, std),
            "swa_plain": m["predict"](model, test_features, mean, std),
            "swa_tta": m["predict_tta"](model, test_features, mean, std),
            "swa_tta_adabn": m["predict_tta"](adapted, test_features, mean, std)}


def finished_fold(path, settings, fold_indices):
    """A fold saved by an earlier, interrupted run with the same settings, or None."""
    if not path.exists():
        return None
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved["settings"] != settings or not np.array_equal(saved["fold_indices"], fold_indices):
        print(f"  {path.name} has other settings: trained again")
        return None
    return saved


print(f"LinearCNN: {m['count_parameters'](LinearCNN()):,} parameters (A: {m['count_parameters'](m['MaskCNN']()):,})")


# %% [markdown]
# ## Load audio, folds and the saved members
#
# Labelled clips in the order train.txt, then validation.txt, then the 3000 test clips. The folds are the same as every other member's (checked against A's checkpoint). Each ensemble that will be used must reproduce its submission file exactly.


# %%
# ------------------------------------------------------------
# spectrograms, folds, saved predictions
# ------------------------------------------------------------
torch.manual_seed(SEED)
np.random.seed(SEED)
start = time.time()
train_names, train_labels = m["read_manifest"](m["TRAIN_LABELS"], has_labels=True)
validation_names, validation_labels = m["read_manifest"](m["VALIDATION_LABELS"], has_labels=True)
test_names, _ = m["read_manifest"](m["TEST_NAMES"], has_labels=False)
labels = np.concatenate((train_labels, validation_labels)).astype(np.float32)
LABELLED = len(labels)

features = load_features([m["TRAIN_DIR"] / name for name in train_names]
                         + [m["VALIDATION_DIR"] / name for name in validation_names]
                         + [m["TEST_DIR"] / name for name in test_names])
test_features = features[LABELLED:]                  # a view, not a copy
folds = m["make_folds"](labels)
a_checkpoint = torch.load(OUTPUT_DIR / "cnn_swa_fold_model_1.pt", map_location="cpu", weights_only=False)
assert np.array_equal(a_checkpoint["fold_indices"], folds[0]), "folds differ from the other members'"


def load_member(key):
    file, oof_key, test_key = MEMBER_FILES[key]
    saved = np.load(OUTPUT_DIR / file)
    assert np.array_equal(saved["labels"], labels) and list(saved["names"]) == list(test_names), key
    return saved[oof_key], saved[test_key]


def read_submission(number):
    with (ROOT_DIR / f"submission{number}.csv").open(encoding="utf-8") as file:
        rows = {row["name"]: int(row["label"]) for row in csv.DictReader(file)}
    return np.array([rows[name] for name in test_names])


members = {key: load_member(key) for key in MEMBER_FILES if (OUTPUT_DIR / MEMBER_FILES[key][0]).exists()}


def ensemble(number):
    """(out-of-fold, test) probabilities of a submission's ensemble, checked against its file."""
    oof = np.mean([members[key][0] for key in ENSEMBLES[number]], axis=0)
    test = np.mean([members[key][1] for key in ENSEMBLES[number]], axis=0)
    assert np.array_equal(read_submission(number), test >= 0.5), f"members don't reproduce submission {number}"
    return oof, test


base_oof, base_test = ensemble(BASE_ENSEMBLE)
print(f"spectrograms {tuple(features.shape)}, {features.numel() * 2 / 2**30:.1f} GB | "
      f"base ensemble: submission {BASE_ENSEMBLE}, out of fold {accuracy(base_oof, labels):.4f} | "
      f"{time.time() - start:.0f} s")


# %% [markdown]
# ## What A sees and what E sees
#
# The same clip as A's mel spectrogram and as E's three channels. In the mel picture the region above 3 kHz, where a mask acts most, is squeezed into the top third.


# %%
# ------------------------------------------------------------
# figure: one clip as mel and as linear spectrograms
# ------------------------------------------------------------
example = int(folds[0][0])
example_path = (m["TRAIN_DIR"] / train_names[example]) if example < len(train_names) \
    else (m["VALIDATION_DIR"] / validation_names[example - len(train_names)])
mel = m["make_spectrogram"](m["load_audio"](example_path), m["make_mel_filterbank"]())[0]
figure, axes = plt.subplots(1, 4, figsize=(18, 4), constrained_layout=True)
pictures = [("A: mel scale, 64 ms window", mel)] + [
    (f"E, channel {index + 1}: linear scale, {1000 * size / SAMPLE_RATE:.0f} ms window",
     features[example, index].float().numpy()) for index, size in enumerate(WINDOWS)]
mel_of = lambda hz: 2595 * np.log10(1 + hz / 700)
for number, (axis, (title, picture)) in enumerate(zip(axes, pictures)):
    axis.imshow(picture, origin="lower", aspect="auto", cmap="magma", interpolation="nearest",
                vmin=np.percentile(picture, 5), vmax=picture.max())
    ticks = np.array([1000, 3000, 5000, 7000])
    position = mel_of(ticks) / mel_of(SAMPLE_RATE / 2) if number == 0 else ticks / (SAMPLE_RATE / 2)
    axis.set_yticks(position * len(picture), [f"{tick // 1000} kHz" for tick in ticks])
    axis.set_xlabel("time frame (10 ms)")
    axis.set_title(title, fontsize=10)
figure.savefig(INPUT_PLOT, dpi=130)
plt.show()


# %% [markdown]
# ## Stage 1: training from scratch on the labelled clips
#
# A's recipe: every batch gets mixup, then augmentation; AdamW with warmup and a cosine learning rate down to the SWA rate at epoch `SWA_START`; then a constant rate while the weights of the last 40 epochs are averaged (SWA).
#
# No pseudo-labels and no test clips are used here, except for the predictions at the end. Every finished fold is saved with its predictions, so an interrupted run continues from there.


# %%
# ------------------------------------------------------------
# stage 1: one fold from scratch
# ------------------------------------------------------------
STAGE1_SETTINGS = {"windows": WINDOWS, "fft": FFT_SIZE, "hop": HOP_SIZE, "bands": BANDS, "epochs": EPOCHS,
                   "swa_start": SWA_START, "architecture": "LinearCNN"}


def train_stage1(fold_number, fold_indices):
    path = OUTPUT_DIR / STAGE1_FOLD_MODEL.format(fold_number)
    saved = finished_fold(path, STAGE1_SETTINGS, fold_indices)
    if saved is not None:
        print(f"stage 1, fold {fold_number}: already trained, loaded from {path.name}")
        return saved

    torch.manual_seed(SEED + fold_number)
    training_indices = np.setdiff1d(np.arange(LABELLED), fold_indices)
    targets_by_index = torch.from_numpy(labels)
    mean, std = normalization_stats(training_indices)
    loss_function = m["make_loss_function"](targets_by_index[training_indices])
    model = LinearCNN().to(DEVICE)
    swa_model = AveragedModel(model)
    optimizer, scheduler = m["make_optimizer"](model, EPOCHS)
    history = {"epoch": [], "train_loss": [], "held_out_accuracy": []}
    print(f"stage 1, fold {fold_number}/{FOLDS}: {EPOCHS} epochs, averaging epochs {SWA_START + 1}-{EPOCHS}")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        losses = []
        for batch in index_batches(training_indices, shuffle=True):
            raw, targets = m["mixup"](pick(batch), targets_by_index[batch].to(DEVICE))
            loss = loss_function(model(m["augment_batch"](raw, mean, std)), targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        scheduler.step()
        if epoch > SWA_START:
            swa_model.update_parameters(model)
        if epoch == 1 or epoch % LOG_EVERY == 0:
            history["epoch"].append(epoch)
            history["train_loss"].append(float(np.mean(losses)))
            history["held_out_accuracy"].append(held_out_accuracy(model, fold_indices, mean, std))
            print(f"  epoch {epoch:03} | train loss {history['train_loss'][-1]:.4f} | held-out acc "
                  f"{history['held_out_accuracy'][-1]:.4f} | {time.time() - start:.0f} s"
                  + ("  [averaging]" if epoch > SWA_START else ""))

    averaged = recompute_batchnorm(swa_model, training_indices, mean, std)
    result = {"swa_state": averaged.state_dict(), "mean": mean.cpu(), "std": std.cpu(),
              "fold_indices": fold_indices, "settings": STAGE1_SETTINGS, "architecture": "LinearCNN",
              "history": history, "predictions": predict_all(averaged, fold_indices, mean, std)}
    torch.save(result, path)
    torch.cuda.empty_cache()
    return result


def report_stage1(fold_number, fold_indices, result):
    truth, new = labels[fold_indices], result["predictions"]["held_out"]
    before, after = base_oof[fold_indices], (4 * base_oof[fold_indices] + new) / 5
    scores = {"E": accuracy(new, truth), "A": accuracy(members["A"][0][fold_indices], truth),
              "ensemble": accuracy(before, truth), "ensemble + E": accuracy(after, truth)}
    print(f"stage 1, fold {fold_number}: held-out accuracy (SWA, TTA): E {scores['E']:.4f}, original A "
          f"{scores['A']:.4f} | ensemble {scores['ensemble']:.4f}, with E {scores['ensemble + E']:.4f} | "
          f"{time.time() - start:.0f} s\n")
    return scores


# %% [markdown]
# ## Fold 1 and the check
#
# E is compared with the original A (try 8: also trained from scratch on the labelled clips only, so the comparison is fair), and the base ensemble with and without E. 1800 clips give an uncertainty of roughly ±0.7 points on such a difference, so this catches a model that clearly doesn't work, not a small difference.


# %%
# ------------------------------------------------------------
# fold 1, then decide
# ------------------------------------------------------------
start = time.time()
stage1 = [train_stage1(1, folds[0])]
check = report_stage1(1, folds[0], stage1[0])
passed = check["E"] >= check["A"] or check["ensemble + E"] > check["ensemble"]
if passed or IGNORE_CHECK:
    print("check passed: training the other folds" if passed else "check not passed, IGNORE_CHECK is on: continuing")
else:
    raise RuntimeError("Fold 1 check not passed: E is weaker than A and doesn't improve the ensemble. "
                       "Stopped here on purpose; set IGNORE_CHECK = True to train the other folds anyway.")


# %% [markdown]
# ## Stage 1: the other folds


# %%
# ------------------------------------------------------------
# stage 1, folds 2-5
# ------------------------------------------------------------
def combine(results):
    """Out-of-fold array and fold-averaged test predictions of a list of 5 fold results."""
    oof = np.zeros(LABELLED, dtype=np.float32)
    for fold_indices, result in zip(folds, results):
        oof[fold_indices] = result["predictions"]["held_out"]
    return oof, {variant: np.mean([result["predictions"][variant] for result in results], axis=0)
                 for variant in ("swa_plain", "swa_tta", "swa_tta_adabn")}


for fold_number in range(2, FOLDS + 1):
    stage1.append(train_stage1(fold_number, folds[fold_number - 1]))
    report_stage1(fold_number, folds[fold_number - 1], stage1[-1])

stage1_oof, stage1_test = combine(stage1)
np.savez(STAGE1_PROBABILITIES, names=np.asarray(test_names), labels=labels, out_of_fold_swa=stage1_oof,
         **{f"test_{variant}": values for variant, values in stage1_test.items()})
print(f"stage 1, out of fold on all {LABELLED} clips: E {accuracy(stage1_oof, labels):.4f}, "
      f"original A {accuracy(members['A'][0], labels):.4f}; saved {STAGE1_PROBABILITIES.name}")


# %% [markdown]
# ## Stage 2: pseudo-labels
#
# The same clips as in tries 26 and 27: test clips on which submission 24's ensemble is at least 85% sure, as many *mask* as *no mask* (the most confident ones); 1088 expected. E is not part of that ensemble, so it learns from the other members, not from itself.


# %%
# ------------------------------------------------------------
# confident, balanced test clips from submission 24's ensemble
# ------------------------------------------------------------
source_oof, source_test = ensemble(PSEUDO_SOURCE)
low = 1 - PSEUDO_THRESHOLD
confident_mask = np.flatnonzero(source_test >= PSEUDO_THRESHOLD)
confident_no_mask = np.flatnonzero(source_test <= low)
count = min(len(confident_mask), len(confident_no_mask))
confident_mask = confident_mask[np.argsort(-source_test[confident_mask])[:count]]
confident_no_mask = confident_no_mask[np.argsort(source_test[confident_no_mask])[:count]]
pseudo_indices = np.concatenate((confident_mask, confident_no_mask))
pseudo_labels = np.concatenate((np.ones(count), np.zeros(count))).astype(np.float32)
sure = (source_oof >= PSEUDO_THRESHOLD) | (source_oof <= low)
print(f"pseudo-labelled clips: {count} mask + {count} no mask = {len(pseudo_indices)}; on labelled clips the "
      f"ensemble is right on {np.mean((source_oof[sure] >= 0.5) == labels[sure]):.2%} of those it is this sure about")


# %% [markdown]
# ## Stage 2: DANN fine-tuning
#
# As in tries 25 and 26. A small **domain head** learns to tell labelled from test recordings from E's 128-number embedding; the **gradient reversal** layer turns its gradient around, so E learns features in which the two can't be told apart. Every step: 64 labelled or pseudo-labelled clips (mixup + augmentation, mask loss), then 16 labelled + 16 test clips (augmentation, domain loss), two backward passes, one optimiser step. λ rises from 0 to 0.5, 30 epochs at the SWA learning rate, epochs 16–30 averaged.
#
# The **domain gap** is measured before and after with a fresh logistic regression on the frozen embeddings (held-out labelled clips vs test clips, AUC on halves it didn't fit; 0.5 = indistinguishable).


# %%
# ------------------------------------------------------------
# stage 2: DANN building blocks, one fold
# ------------------------------------------------------------
class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(context, inputs, strength):
        context.strength = strength
        return inputs.view_as(inputs)

    @staticmethod
    def backward(context, gradient):
        return -context.strength * gradient, None


class DomainHead(nn.Module):
    def __init__(self, inputs=128, hidden=256):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(inputs, hidden), nn.LeakyReLU(0.01, inplace=True),
                                    nn.Linear(hidden, 1))

    def forward(self, embedding):
        return self.layers(embedding).squeeze(1)


def lambda_at(progress):
    """DANN schedule: 0 at the start, LAMBDA_MAX at the end, steepest early."""
    return LAMBDA_MAX * (2.0 / (1.0 + np.exp(-LAMBDA_GAMMA * progress)) - 1.0)


def auc(scores, positive):
    """Area under the ROC curve (Mann-Whitney), positive = boolean array."""
    ranks = np.argsort(np.argsort(scores)) + 1
    n_positive, n_negative = positive.sum(), (~positive).sum()
    return float((ranks[positive].sum() - n_positive * (n_positive + 1) / 2) / (n_positive * n_negative))


def embeddings(model, indices, mean, std):
    model.eval()
    with torch.no_grad():
        return torch.cat([embed(model, (pick(batch) - mean) / std).cpu()
                          for batch in index_batches(indices, shuffle=False)])


def domain_gap(model, fold_indices, mean, std):
    """AUC of a fresh logistic regression telling held-out labelled from test embeddings."""
    source = embeddings(model, fold_indices, mean, std)
    target = embeddings(model, np.arange(LABELLED, len(features)), mean, std)
    generator = torch.Generator().manual_seed(SEED)
    source = source[torch.randperm(len(source), generator=generator)]
    target = target[torch.randperm(len(target), generator=generator)]
    half_s, half_t = len(source) // 2, len(target) // 2
    fit_x = torch.cat((source[:half_s], target[:half_t]))
    fit_y = torch.cat((torch.zeros(half_s), torch.ones(half_t)))
    score_x = torch.cat((source[half_s:], target[half_t:]))
    score_y = np.concatenate((np.zeros(len(source) - half_s), np.ones(len(target) - half_t))).astype(bool)
    center, scale = fit_x.mean(0), fit_x.std(0).clamp_min(1e-5)
    fit_x, score_x = (fit_x - center) / scale, (score_x - center) / scale
    probe = nn.Linear(fit_x.shape[1], 1)
    optimizer = torch.optim.Adam(probe.parameters(), lr=1e-2, weight_decay=1e-3)
    loss_function = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(half_s / half_t))
    for _ in range(PROBE_STEPS):
        optimizer.zero_grad()
        loss_function(probe(fit_x).squeeze(1), fit_y).backward()
        optimizer.step()
    with torch.no_grad():
        return auc(probe(score_x).squeeze(1).numpy(), score_y)


STAGE2_SETTINGS = {**STAGE1_SETTINGS, "finetune_epochs": FINETUNE_EPOCHS,
                   "finetune_swa_start": FINETUNE_SWA_START, "lambda_max": LAMBDA_MAX,
                   "domain_batch": DOMAIN_BATCH, "pseudo_source": PSEUDO_SOURCE,
                   "pseudo_threshold": PSEUDO_THRESHOLD, "pseudo_clips": len(pseudo_indices)}


def finetune_stage2(fold_number, fold_indices, base):
    path = OUTPUT_DIR / STAGE2_FOLD_MODEL.format(fold_number)
    saved = finished_fold(path, STAGE2_SETTINGS, fold_indices)
    if saved is not None:
        print(f"stage 2, fold {fold_number}: already trained, loaded from {path.name}")
        return saved

    torch.manual_seed(SEED + fold_number)
    labelled_indices = np.setdiff1d(np.arange(LABELLED), fold_indices)          # domain 0
    training_indices = np.concatenate((labelled_indices, LABELLED + pseudo_indices))   # mask loss
    targets_by_index = torch.full((len(features),), float("nan"))
    targets_by_index[:LABELLED] = torch.from_numpy(labels)
    targets_by_index[LABELLED + pseudo_indices] = torch.from_numpy(pseudo_labels)
    loss_function = m["make_loss_function"](targets_by_index[training_indices])

    mean, std = base["mean"].to(DEVICE), base["std"].to(DEVICE)
    model = LinearCNN().to(DEVICE)
    model.load_state_dict(base["swa_state"])
    gap_before = domain_gap(model, fold_indices, mean, std)
    domain_head = DomainHead().to(DEVICE)
    swa_model = AveragedModel(model)
    decay = [parameter for parameter in model.parameters() if parameter.ndim > 1]
    no_decay = [parameter for parameter in model.parameters() if parameter.ndim <= 1]
    model_optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": m["WEIGHT_DECAY"]},
                                         {"params": no_decay, "weight_decay": 0.0}], lr=m["SWA_LEARNING_RATE"])
    head_optimizer = torch.optim.Adam(domain_head.parameters(), lr=DOMAIN_HEAD_LR)
    domain_targets = torch.cat((torch.zeros(DOMAIN_BATCH), torch.ones(DOMAIN_BATCH))).to(DEVICE)
    total_steps, step = FINETUNE_EPOCHS * (len(training_indices) // BATCH_SIZE), 0
    history = {"mask_loss": [], "domain_accuracy": [], "held_out_accuracy": []}
    print(f"stage 2, fold {fold_number}/{FOLDS}: {FINETUNE_EPOCHS} epochs, {len(pseudo_indices)} pseudo-labelled clips")

    for epoch in range(1, FINETUNE_EPOCHS + 1):
        model.train()
        losses, right = [], []
        for batch in index_batches(training_indices, shuffle=True):
            strength = lambda_at(step / total_steps)
            raw, targets = m["mixup"](pick(batch), targets_by_index[batch].to(DEVICE))
            inputs = m["augment_batch"](raw, mean, std)
            domain_batch = np.concatenate((
                labelled_indices[torch.randint(len(labelled_indices), (DOMAIN_BATCH,)).numpy()],
                torch.randint(LABELLED, len(features), (DOMAIN_BATCH,)).numpy()))
            domain_inputs = m["augment_batch"](pick(domain_batch), mean, std)

            # two forward/backward passes, one optimiser step (fits the 4 GB GPU)
            model_optimizer.zero_grad(set_to_none=True)
            head_optimizer.zero_grad(set_to_none=True)
            mask_loss = loss_function(model(inputs), targets)
            mask_loss.backward()
            domain_logits = domain_head(GradientReversal.apply(embed(model, domain_inputs), strength))
            F.binary_cross_entropy_with_logits(domain_logits, domain_targets).backward()
            model_optimizer.step()
            head_optimizer.step()
            step += 1
            losses.append(mask_loss.item())
            right.append(((domain_logits >= 0) == domain_targets.bool()).float().mean().item())
        if epoch > FINETUNE_SWA_START:
            swa_model.update_parameters(model)
        history["mask_loss"].append(float(np.mean(losses)))
        history["domain_accuracy"].append(float(np.mean(right)))
        history["held_out_accuracy"].append(held_out_accuracy(model, fold_indices, mean, std))
        print(f"  epoch {epoch:02} | lambda {strength:.2f} | mask loss {history['mask_loss'][-1]:.4f} | domain head "
              f"right {history['domain_accuracy'][-1]:.1%} | held-out acc {history['held_out_accuracy'][-1]:.4f} | "
              f"{time.time() - start:.0f} s" + ("  [averaging]" if epoch > FINETUNE_SWA_START else ""))

    averaged = recompute_batchnorm(swa_model, training_indices, mean, std)
    result = {"swa_state": averaged.state_dict(), "domain_head_state": domain_head.state_dict(),
              "mean": mean.cpu(), "std": std.cpu(), "fold_indices": fold_indices, "architecture": "LinearCNN",
              "settings": STAGE2_SETTINGS, "pseudo_indices": pseudo_indices, "history": history,
              "gap_before": gap_before, "gap_after": domain_gap(averaged, fold_indices, mean, std),
              "predictions": predict_all(averaged, fold_indices, mean, std)}
    torch.save(result, path)
    torch.cuda.empty_cache()
    return result


# %% [markdown]
# ## Stage 2: all folds


# %%
# ------------------------------------------------------------
# stage 2, folds 1-5
# ------------------------------------------------------------
stage2 = []
for fold_number, (fold_indices, base) in enumerate(zip(folds, stage1), start=1):
    result = finetune_stage2(fold_number, fold_indices, base)
    stage2.append(result)
    truth = labels[fold_indices]
    print(f"stage 2, fold {fold_number}: held-out accuracy (SWA, TTA) "
          f"{accuracy(base['predictions']['held_out'], truth):.4f} -> "
          f"{accuracy(result['predictions']['held_out'], truth):.4f} | domain gap AUC "
          f"{result['gap_before']:.3f} -> {result['gap_after']:.3f} | {time.time() - start:.0f} s\n")

stage2_oof, stage2_test = combine(stage2)
np.savez(STAGE2_PROBABILITIES, names=np.asarray(test_names), labels=labels, out_of_fold_swa=stage2_oof,
         **{f"test_{variant}": values for variant, values in stage2_test.items()},
         pseudo_indices=pseudo_indices, pseudo_labels=pseudo_labels,
         domain_gap_before=np.array([result["gap_before"] for result in stage2]),
         domain_gap_after=np.array([result["gap_after"] for result in stage2]))
print(f"saved {STAGE2_PROBABILITIES.name}")


# %% [markdown]
# ## Results: how good is E, and how different?
#
# * **Out of fold** (9000 labelled clips, TTA): alone, E should be at least near A (0.863).
# * **Error correlation** with each member of the base ensemble: 0 = unrelated mistakes, 1 = the same mistakes. Within the old pairs it is 0.45 (A–B) and 0.56 (C–D), across them about 0.2. Low is what makes E useful.
# * If stage 2 raises these correlations a lot, the pseudo-labels have made E a copy of the ensemble, and `E_VERSION = "labelled"` is worth considering.


# %%
# ------------------------------------------------------------
# E after stage 1 and stage 2; error correlation with the other members
# ------------------------------------------------------------
versions = {"labelled": (stage1_oof, stage1_test["swa_tta_adabn"]),
            "pseudo_dann": (stage2_oof, stage2_test["swa_tta_adabn"])}
base_keys = ENSEMBLES[BASE_ENSEMBLE]
print(f"{'':<24} OOF acc   OOF log loss   test masked   error correlation with {', '.join(base_keys)}")
print(f"{'original A (try 8)':<24} {accuracy(members['A'][0], labels):.4f}   {log_loss(members['A'][0], labels):.4f}"
      f"         {np.mean(members['A'][1] >= 0.5):.3f}")
for name, (oof, test) in versions.items():
    wrong = (oof >= 0.5) != labels
    correlations = [np.corrcoef(wrong, (members[key][0] >= 0.5) != labels)[0, 1] for key in base_keys]
    print(f"{'E, ' + name:<24} {accuracy(oof, labels):.4f}   {log_loss(oof, labels):.4f}         "
          f"{np.mean(test >= 0.5):.3f}         {'  '.join(f'{value:.2f}' for value in correlations)}")
gaps = np.array([(result["gap_before"], result["gap_after"]) for result in stage2])
print(f"domain gap (probe AUC, 0.5 = none): {gaps[:, 0].mean():.3f} after stage 1 -> {gaps[:, 1].mean():.3f} after stage 2")


# %% [markdown]
# ## Training curves and domain gap


# %%
# ------------------------------------------------------------
# figure: held-out accuracy in both stages, domain gap
# ------------------------------------------------------------
figure, axes = plt.subplots(1, 3, figsize=(16, 4.3), constrained_layout=True)
for number, (first, second) in enumerate(zip(stage1, stage2)):
    label = "per fold" if number == 0 else None
    axes[0].plot(first["history"]["epoch"], first["history"]["held_out_accuracy"], color=BLUE, alpha=0.7, label=label)
    values = second["history"]["held_out_accuracy"]
    axes[1].plot(np.arange(1, len(values) + 1), values, color=BLUE, alpha=0.7, label=label)
for axis, title, marker in ((axes[0], "Stage 1: from scratch", SWA_START),
                            (axes[1], "Stage 2: pseudo-labels + DANN", FINETUNE_SWA_START)):
    axis.axhline(accuracy(members["A"][0], labels), color=GRAY, linestyle="--", label="original A, out of fold (SWA, TTA)")
    axis.axvline(marker + 0.5, color=GRAY, linewidth=0.8, linestyle=":", label="averaging starts")
    axis.set_title(title)
    axis.set_xlabel("epoch")
    axis.set_ylabel("held-out accuracy (no TTA)")
    axis.legend(frameon=False, loc="lower right")
positions = np.arange(1, FOLDS + 1)
axes[2].bar(positions - 0.2, gaps[:, 0], width=0.4, color=GRAY, label="after stage 1")
axes[2].bar(positions + 0.2, gaps[:, 1], width=0.4, color=GREEN, label="after stage 2")
axes[2].axhline(0.5, color=GRAY, linewidth=0.8, linestyle=":")
axes[2].set_ylim(0.4, 1.0)
axes[2].set_xticks(positions)
axes[2].set_xlabel("fold")
axes[2].set_ylabel("probe AUC")
axes[2].set_title("Domain gap, labelled vs test clips (0.5 = none)")
axes[2].legend(frameon=False)
for axis in axes:
    axis.grid(True, alpha=0.25)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
figure.savefig(TRAINING_PLOT, dpi=150)
plt.show()


# %% [markdown]
# ## The 5-member ensemble and the submission
#
# `submission27.csv` = the four members of `BASE_ENSEMBLE` + E (`E_VERSION`), 1/5 each, all with AdaBN. Printed for both versions of E: the ensemble's out-of-fold accuracy with and without it, how many labelled clips it fixes and breaks, and how many test labels change against the base submission.
#
# The out-of-fold gain is an optimistic guide: the folds share speakers with the training data, the test set doesn't. To use the other version of E or another base ensemble, change the setting here and run only this cell.


# %%
# ------------------------------------------------------------
# base ensemble + E, submission27.csv
# ------------------------------------------------------------
# BASE_ENSEMBLE, E_VERSION = "26", "pseudo_dann"      # uncomment to change them without retraining
base_oof, base_test = ensemble(BASE_ENSEMBLE)
base_labels = (base_test >= 0.5).astype(int)
base_right = (base_oof >= 0.5) == labels
print(f"submission {BASE_ENSEMBLE} (4 members): out of fold {accuracy(base_oof, labels):.4f}, "
      f"log loss {log_loss(base_oof, labels):.4f}, test masked {base_labels.mean():.3f}")
submissions = {}
for name, (oof, test) in versions.items():
    new_oof, new_test = (4 * base_oof + oof) / 5, (4 * base_test + test) / 5
    right = (new_oof >= 0.5) == labels
    submissions[name] = (new_test >= 0.5).astype(int)
    changed = submissions[name] != base_labels
    print(f"  + E, {name:<12} out of fold {accuracy(new_oof, labels):.4f} (fixes {np.sum(right & ~base_right)}, breaks "
          f"{np.sum(base_right & ~right)}), log loss {log_loss(new_oof, labels):.4f}, test masked "
          f"{submissions[name].mean():.3f}, {changed.sum()} test labels change "
          f"({np.sum(changed & (submissions[name] == 1))} to mask, {np.sum(changed & (submissions[name] == 0))} to no mask)")

with SUBMISSION_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(("name", "label"))
    writer.writerows(zip(test_names, submissions[E_VERSION]))
print(f"saved {SUBMISSION_FILE.name}: submission {BASE_ENSEMBLE}'s members + E ({E_VERSION})")
