# Converted from mask_detection_transformer_swa.ipynb (try 9).
# Writes submission11.csv.
#
# Every "# %%" line starts one notebook cell, in the notebook's order; "# %% [markdown]"
# cells hold the notebook's markdown text as comments. The code of every cell is the
# notebook's code, unchanged. The only addition is the block right below.
#
# Run it from the repository root, or from any folder inside it (the code finds the
# root by looking for train.txt):
#     python scripts/try09_mask_detection_transformer_swa.py
# It also runs cell by cell in VS Code's Interactive Window.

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
# # Surgical mask detection: try 9, the try 5 transformer retrained with SWA + mixup
#
# | try | method | public test |
# |---|---|---|
# | 1 | 5-fold CNN ensemble | 0.757 |
# | 2 | single CNN, 300 + 100 epochs | 0.730 |
# | 3 | 5-fold + SpecAugment + weight decay 1e-3 | 0.744 |
# | 4 | 5-fold, 128 mels, speaker/channel augmentation, TTA | 0.759 |
# | 5 | try 4 CNN + CNN-transformer, 50/50 | 0.770 |
# | 6 | single SincNet (train.txt only) + tries 4 and 5, 1/3 each | 0.800 |
# | 6b | the same SincNet alone | 0.782 |
# | 7b | 5-fold SincNet, SWA + mixup, 200 epochs + tries 4 and 5, 1/3 each | **0.803** |
# | 7b | the same 5-fold SincNet alone | (submission9) |
# | 8 | try 8 CNN (SWA + mixup) + try 5 transformer + try 7b SincNet, 1/3 each | (submission10) |
#
# Try 9 retrains try 5's CNN + transformer, unchanged in architecture, features and augmentation, with:
#
# **SWA (stochastic weight averaging).** No early stopping: each fold trains for a fixed 200 epochs. The learning rate warms up, follows a cosine curve down to `SWA_LEARNING_RATE` by epoch 160, then stays constant while the weights at the end of epochs 161–200 are averaged. The averaged model's BatchNorm statistics are then recomputed on the fold's clean training clips. The single best epoch (lowest validation-fold loss, as in tries 4 and 5) is kept for comparison; `NEW_VARIANT` chooses which one goes into the ensemble (default: SWA).
#
# **Mixup on spectrograms.** Each training clip is blended with a random partner from the batch, with weight λ ~ Beta(0.4, 0.4), and the label is blended the same way. The blend is done on *power*, not on log-power: `log(λ·e^a + (1−λ)·e^b)`, which is what the spectrogram of the two clips played together would roughly look like. The mix is then re-centred (the same per-clip loudness normalization as every clip gets), and the usual augmentation (tilt/EQ, time/frequency warp, SpecAugment) is applied on top.
#
# As in try 5: 5-epoch warmup, AdamW weight decay 0.01 (not on biases, norms or the position embedding), gradient clipping at 1.0.
#
# **Ensemble.** `submission11.csv` = 1/3 each of the three retrained 5-fold models, all with TTA:
# * try 8's CNN (SWA + mixup), read from `cnn_swa_probabilities.npz` (run `mask_detection_cnn_swa.ipynb` first);
# * this notebook's CNN + transformer (SWA + mixup);
# * try 7b's SincNet (SWA + mixup), read from `sincnet_long_probabilities.npz`.
#
# Fold models are saved as `transformer_swa_fold_model_{k}.pt`; try 5's `transformer_fold_model_{k}.pt` files are not touched.
#
# Runtime: see the per-epoch time in the training log.


# %%
"""Try 9: retrain the CNN + transformer with SWA + mixup on the 5 folds, then the 3-model ensemble."""

import copy
import csv
import time
import wave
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


# %%
# ------------------------------------------------------------
# paths and training settings
# ------------------------------------------------------------
# In notebooks, __file__ is unavailable. Locate the workspace by its manifests.
ROOT_DIR = Path.cwd().resolve()
if not (ROOT_DIR / "train.txt").exists():
    for parent in (ROOT_DIR, *ROOT_DIR.parents):
        if (parent / "train.txt").exists():
            ROOT_DIR = parent
            break
TRAIN_LABELS = ROOT_DIR / "train.txt"
VALIDATION_LABELS = ROOT_DIR / "validation.txt"
TEST_NAMES = ROOT_DIR / "test.txt"
TRAIN_DIR = ROOT_DIR / "train" / "train"
VALIDATION_DIR = ROOT_DIR / "validation" / "validation"
TEST_DIR = ROOT_DIR / "test" / "test"
OUTPUT_DIR = ROOT_DIR / "mask_model_output"
SUBMISSION_FILE = ROOT_DIR / "submission11.csv"
PREVIOUS_SUBMISSION = ROOT_DIR / "submission8.csv"   # try 7b ensemble, 0.803
TRY8_SUBMISSION = ROOT_DIR / "submission10.csv"     # try 8 ensemble

# inputs from earlier tries (must exist)
TRY4_FOLD_MODEL = OUTPUT_DIR / "fold_model_1.pt"                # used to check the folds match
TRY5_PROBABILITIES = OUTPUT_DIR / "ensemble_probabilities.npz"   # try 5 transformer (and try 4 CNN)
SINCNET_PROBABILITIES = OUTPUT_DIR / "sincnet_long_probabilities.npz"   # try 7b 5-fold SincNet
CNN_SWA_PROBABILITIES = OUTPUT_DIR / "cnn_swa_probabilities.npz"       # try 8 CNN
CNN_SWA_VARIANT = "swa"      # try 8 CNN member: "swa" | "best_epoch"

# try 9 outputs
CV_PLOT = OUTPUT_DIR / "transformer_swa_cv_train_validation.png"
ATTENTION_PLOT = OUTPUT_DIR / "transformer_swa_attention.png"
NEW_PROBABILITIES = OUTPUT_DIR / "transformer_swa_probabilities.npz"
FOLD_MODEL_NAME = "transformer_swa_fold_model_{}.pt"

# ensemble weights (CNN, transformer, SincNet), summing to 1;
# "auto" would pick the combination with the lowest out-of-fold log loss instead
ENSEMBLE_WEIGHTS = (1 / 3, 1 / 3, 1 / 3)
NEW_VARIANT = "swa"          # this notebook's member of the ensemble: "swa" | "best_epoch"

# features (identical to tries 4 and 5)
SAMPLE_RATE = 16_000
FFT_SIZE = 1024
HOP_SIZE = 160               # 10 ms -> 101 frames per 1 s clip
MEL_BINS = 128
FRAMES = 1 + SAMPLE_RATE // HOP_SIZE

# model
ACTIVATION = "leaky_relu"    # as tries 4 and 5
MODEL_DIM = 128              # transformer width
ATTENTION_HEADS = 4
TRANSFORMER_LAYERS = 2
FEEDFORWARD_DIM = 256
TRANSFORMER_DROPOUT = 0.1
HEAD_DROPOUT = 0.3

# training (fixed length: SWA replaces early stopping)
MODEL_CLASS = "MaskTransformer"
FOLDS = 5
BATCH_SIZE = 64
EPOCHS = 200                 # per fold
LEARNING_RATE = 1e-3         # peak, after warmup; cosine -> SWA_LEARNING_RATE
SWA_START = 160              # weights of every epoch after this one are averaged (161-200)
SWA_LEARNING_RATE = 2e-4     # constant learning rate during averaging
MIXUP_ALPHA = 0.4            # mixing weight ~ Beta(0.4, 0.4); 0 turns mixup off
WARMUP_EPOCHS = 5
WEIGHT_DECAY = 1e-2          # as try 5; AdamW, not on biases / norms / position
GRAD_CLIP = 1.0              # as try 5
LOG_EVERY = 5
SEED = 42

# augmentation (training only, same as try 4)
SPEED_RANGE = (0.85, 1.15)
MAX_SHIFT = 8
WARP_RANGE = (0.90, 1.10)
TILT_RANGE = 1.0
EQ_AMPLITUDE = 0.3
FREQ_MASKS, FREQ_MASK_WIDTH = 1, 12
TIME_MASKS, TIME_MASK_WIDTH = 1, 10

# test-time augmentation views: (speed, shift, frequency warp)
TTA_VIEWS = [
    (1.00, 0, 1.00),
    (1.00, -4, 1.00), (1.00, 4, 1.00),
    (0.95, 0, 1.00), (1.05, 0, 1.00),
    (1.00, 0, 0.96), (1.00, 0, 1.04),
]

# Series colors: training / "no mask" = blue, validation / "mask" = orange.
TRAIN_COLOR = "#257de0"
VALIDATION_COLOR = "#f47230"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(DEVICE)


# %% [markdown]
# ## Audio preparation and mel features


# %%
# ------------------------------------------------------------
# read manifests and convert audio into mel-spectrograms
# ------------------------------------------------------------
def read_manifest(path, has_labels):
    names = []
    labels = []

    with path.open("r", newline="", encoding="utf-8-sig") as file:
        for row in csv.reader(file):
            if not row:
                continue

            name = row[0].strip()
            if has_labels:
                try:
                    label = int(row[1])
                except (IndexError, ValueError):
                    if name.lower() in ("name", "filename"):
                        continue
                    raise ValueError(f"Invalid label row in {path}: {row}") from None

                if label not in (0, 1):
                    raise ValueError(f"Expected label 0 or 1, got {label}")
                labels.append(label)

            names.append(name)

    if not names:
        raise ValueError(f"No files listed in {path}")
    return names, np.asarray(labels, dtype=np.int64) if has_labels else None


def load_audio(path):
    with wave.open(str(path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        audio = np.frombuffer(
            wav_file.readframes(wav_file.getnframes()), dtype="<i2"
        ).astype(np.float32) / 32768.0

    if sample_width != 2:
        raise ValueError(f"Expected 16-bit PCM audio: {path}")
    if audio.size == 0:
        raise ValueError(f"Audio file is empty: {path}")
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    if sample_rate != SAMPLE_RATE:
        old_times = np.arange(audio.size) / sample_rate
        new_size = round(audio.size * SAMPLE_RATE / sample_rate)
        new_times = np.arange(new_size) / SAMPLE_RATE
        audio = np.interp(new_times, old_times, audio).astype(np.float32)

    if audio.size > SAMPLE_RATE:
        audio = audio[:SAMPLE_RATE]
    elif audio.size < SAMPLE_RATE:
        audio = np.pad(audio, (0, SAMPLE_RATE - audio.size))
    return audio.astype(np.float32)


def make_mel_filterbank():
    mel_max = 2595.0 * np.log10(1.0 + (SAMPLE_RATE / 2) / 700.0)
    mel_points = np.linspace(0.0, mel_max, MEL_BINS + 2)
    hz_points = 700.0 * (10.0 ** (mel_points / 2595.0) - 1.0)
    frequencies = np.linspace(0.0, SAMPLE_RATE / 2, FFT_SIZE // 2 + 1)
    filters = np.zeros((MEL_BINS, len(frequencies)), dtype=np.float32)

    for index in range(MEL_BINS):
        low, center, high = hz_points[index : index + 3]
        rising = (frequencies - low) / max(center - low, 1e-12)
        falling = (high - frequencies) / max(high - center, 1e-12)
        filters[index] = np.maximum(0.0, np.minimum(rising, falling))

    return filters


def make_spectrogram(audio, filters):
    padding = FFT_SIZE // 2
    audio = np.pad(audio, (padding, padding), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(audio, FFT_SIZE)[::HOP_SIZE]
    spectrum = np.fft.rfft(frames * np.hanning(FFT_SIZE), axis=1)
    power = spectrum.real**2 + spectrum.imag**2
    mel_power = power @ filters.T
    return np.log(np.maximum(mel_power, 1e-10)).T[np.newaxis].astype(np.float32)


def load_spectrograms(directory, names, filters):
    spectrograms = []
    for number, name in enumerate(names, start=1):
        audio = load_audio(directory / name)
        spectrograms.append(make_spectrogram(audio, filters))
        if number % 1000 == 0:
            print(f"processed {number}/{len(names)} files in {directory.name}")
    return np.stack(spectrograms)


# %% [markdown]
# ## Stratified cross-validation folds
#
# Same function and seed as tries 4, 5 and 7b, so the folds are identical; this is checked against a try 4 checkpoint below.


# %%
# ------------------------------------------------------------
# split the labelled data into balanced folds
# ------------------------------------------------------------
def make_folds(labels):
    rng = np.random.default_rng(SEED)
    folds = [[] for _ in range(FOLDS)]

    for label in (0, 1):
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        for position, index in enumerate(indices):
            folds[position % FOLDS].append(index)

    return [np.asarray(sorted(fold), dtype=np.int64) for fold in folds]


# %% [markdown]
# ## Residual CNN (try 4)


# %%
# ------------------------------------------------------------
# residual CNN for classifying a spectrogram
# ------------------------------------------------------------
def make_activation():
    if ACTIVATION == "relu":
        return nn.ReLU(inplace=True)
    if ACTIVATION == "leaky_relu":
        return nn.LeakyReLU(0.01, inplace=True)
    raise ValueError(f"unknown ACTIVATION {ACTIVATION!r}")


class ResidualBlock(nn.Module):
    def __init__(self, input_channels, output_channels, pool=2):
        super().__init__()
        self.convolutions = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            make_activation(),
            nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
        )

        if input_channels == output_channels:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(
                nn.Conv2d(input_channels, output_channels, 1, bias=False),
                nn.BatchNorm2d(output_channels),
            )

        self.activation = make_activation()
        self.pool = nn.MaxPool2d(pool)

    def forward(self, inputs):
        features = self.convolutions(inputs) + self.skip(inputs)
        return self.pool(self.activation(features))


class MaskCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            ResidualBlock(1, 32),
            ResidualBlock(32, 64),
            ResidualBlock(64, 128),
            nn.AdaptiveAvgPool2d((4, 6)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 6, 128),
            make_activation(),
            nn.Dropout(0.35),
            nn.Linear(128, 1),
        )

    def forward(self, inputs):
        return self.classifier(self.features(inputs)).squeeze(1)


# %% [markdown]
# ## CNN + transformer
#
# Shapes for one clip (128 mel bins × 101 frames):
#
# | stage | output |
# |---|---|
# | ResidualBlock 1 → 32 channels, pool 2×2 | 32 × 64 × 50 |
# | ResidualBlock 32 → 64, pool 2×2 | 64 × 32 × 25 |
# | ResidualBlock 64 → 128, pool 2×1 (frequency only) | 128 × 16 × 25 |
# | average into 4 frequency bands | 128 × 4 × 25 |
# | one token per time step, linear 512 → 128, + learned position embedding | 25 × 128 |
# | 2 transformer encoder layers (pre-norm, GELU) | 25 × 128 |
# | attention pooling: softmax weight per step, weighted average | 128 |
# | dropout 0.3, linear → 1 logit | 1 |


# %%
# ------------------------------------------------------------
# CNN front-end + transformer encoder + attention pooling
# ------------------------------------------------------------
class AttentionPooling(nn.Module):
    """Weighted average over time steps, with a learned weight per step."""

    def __init__(self, dim):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(dim, dim // 2), nn.Tanh(), nn.Linear(dim // 2, 1))

    def forward(self, tokens):                                   # (batch, steps, dim)
        weights = torch.softmax(self.score(tokens).squeeze(-1), dim=1)
        return torch.einsum("bt,btd->bd", weights, tokens), weights


class MaskTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.frontend = nn.Sequential(
            ResidualBlock(1, 32),                     # 128 x 101 -> 64 x 50
            ResidualBlock(32, 64),                    # -> 32 x 25
            ResidualBlock(64, 128, pool=(2, 1)),      # -> 16 x 25 (frequency only)
            nn.AdaptiveAvgPool2d((4, None)),          # -> 4 bands x 25 steps
        )
        self.frontend.eval()                          # shape probe without touching BN stats
        with torch.no_grad():
            _, channels, bands, steps = self.frontend(torch.zeros(1, 1, MEL_BINS, FRAMES)).shape
        self.frontend.train()

        self.project = nn.Linear(channels * bands, MODEL_DIM)
        self.position = nn.Parameter(torch.zeros(1, steps, MODEL_DIM))
        nn.init.trunc_normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(
            MODEL_DIM, ATTENTION_HEADS, FEEDFORWARD_DIM, TRANSFORMER_DROPOUT,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, TRANSFORMER_LAYERS, norm=nn.LayerNorm(MODEL_DIM), enable_nested_tensor=False,
        )
        self.pool = AttentionPooling(MODEL_DIM)
        self.head = nn.Sequential(nn.Dropout(HEAD_DROPOUT), nn.Linear(MODEL_DIM, 1))

    def forward(self, inputs, return_attention=False):
        features = self.frontend(inputs)                         # (batch, C, bands, steps)
        tokens = features.flatten(1, 2).transpose(1, 2)         # (batch, steps, C * bands)
        tokens = self.encoder(self.project(tokens) + self.position)
        pooled, weights = self.pool(tokens)
        logits = self.head(pooled).squeeze(1)
        return (logits, weights) if return_attention else logits


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters())


print(f"MaskTransformer: {count_parameters(MaskTransformer()):,} parameters "
      f"(try 4 CNN: {count_parameters(MaskCNN()):,})")


# %% [markdown]
# ## Augmentation and mixup
#
# The augmentation is identical to try 4: random tilt/EQ, time stretch/shift + frequency warp, and SpecAugment.
#
# `mixup` blends the raw log-mel clips in the power domain, re-centres each mix (per-clip loudness normalization), and blends the labels with the same weight. It runs before the augmentation.


# %%
# ------------------------------------------------------------
# augmentation helpers
# ------------------------------------------------------------
def random_eq(batch_size, mel_bins, device):
    """Random spectral tilt + smooth EQ curve, shape (batch, 1, mel_bins, 1), log units."""
    position = torch.linspace(-0.5, 0.5, mel_bins, device=device).view(1, -1)
    tilt = torch.empty(batch_size, 1, device=device).uniform_(-TILT_RANGE, TILT_RANGE)
    gain = tilt * position
    for k in (1, 2, 3):
        amplitude = torch.empty(batch_size, 1, device=device).uniform_(-EQ_AMPLITUDE, EQ_AMPLITUDE) / k
        phase = torch.rand(batch_size, 1, device=device) * 2 * np.pi
        gain = gain + amplitude * torch.cos(np.pi * k * (position + 0.5) + phase)
    return gain.view(batch_size, 1, mel_bins, 1)


def warp_spectrograms(spectrograms, speed=None, shift=None, freq_scale=None):
    """Time stretch + time shift + frequency warp in a single grid_sample."""
    batch_size, _, mel_bins, frames = spectrograms.shape
    device = spectrograms.device

    if speed is None:
        speed = torch.empty(batch_size, device=device).uniform_(*SPEED_RANGE)
    if shift is None:
        shift = torch.randint(-MAX_SHIFT, MAX_SHIFT + 1, (batch_size,), device=device)
    if freq_scale is None:
        freq_scale = torch.empty(batch_size, device=device).uniform_(*WARP_RANGE)

    def per_clip(value):
        value = torch.as_tensor(value, dtype=torch.float32, device=device).view(-1)
        return value.expand(batch_size).view(-1, 1)

    speed, shift, freq_scale = per_clip(speed), per_clip(shift), per_clip(freq_scale)
    time_axis = torch.arange(frames, device=device).float().view(1, -1)
    mel_axis = torch.arange(mel_bins, device=device).float().view(1, -1)
    source_time = (time_axis - shift) * speed                     # (batch, frames)
    source_mel = mel_axis / freq_scale                            # (batch, mel_bins)
    x_grid = (2.0 * source_time / max(frames - 1, 1) - 1.0).view(batch_size, 1, frames)
    y_grid = (2.0 * source_mel / max(mel_bins - 1, 1) - 1.0).view(batch_size, mel_bins, 1)
    grid = torch.stack(
        (x_grid.expand(-1, mel_bins, -1), y_grid.expand(-1, -1, frames)), dim=-1
    )
    # zeros = the per-bin mean after normalization
    return F.grid_sample(spectrograms, grid, padding_mode="zeros", align_corners=True)


def spec_augment(spectrograms):
    """SpecAugment: mask random mel bands and time spans, independently per clip."""
    batch_size, _, mel_bins, frames = spectrograms.shape
    device = spectrograms.device
    keep = torch.ones_like(spectrograms, dtype=torch.bool)

    for count, max_width, size, shape in (
        (FREQ_MASKS, FREQ_MASK_WIDTH, mel_bins, (batch_size, 1, mel_bins, 1)),
        (TIME_MASKS, TIME_MASK_WIDTH, frames, (batch_size, 1, 1, frames)),
    ):
        positions = torch.arange(size, device=device).view(1, -1)
        for _ in range(count):
            width = torch.randint(0, max_width + 1, (batch_size, 1), device=device)
            start = (torch.rand(batch_size, 1, device=device) * (size - width + 1)).floor()
            band = (positions >= start) & (positions < start + width)
            keep &= ~band.view(shape)

    return spectrograms.masked_fill(~keep, 0.0)


def augment_batch(raw, mean, std):
    """Full training augmentation: raw log-mel batch (on DEVICE) -> model input."""
    raw = raw + random_eq(raw.shape[0], raw.shape[2], raw.device)
    return spec_augment(warp_spectrograms((raw - mean) / std))


def mixup(raw, labels):
    """Blend every raw log-mel clip with a random partner from the batch, in the power domain."""
    if MIXUP_ALPHA <= 0:
        return raw, labels
    weight = torch.distributions.Beta(MIXUP_ALPHA, MIXUP_ALPHA).sample((raw.shape[0],)).to(raw.device)
    partner = torch.randperm(raw.shape[0], device=raw.device)
    w = weight.clamp(1e-6, 1 - 1e-6).view(-1, 1, 1, 1)
    mixed = torch.logaddexp(raw + w.log(), raw[partner] + (1 - w).log())
    mixed = mixed - mixed.mean(dim=(1, 2, 3), keepdim=True)    # per-clip loudness, as in load_split
    targets = weight * labels + (1 - weight) * labels[partner]
    return mixed, targets


# %% [markdown]
# ## Plots


# %%
# ------------------------------------------------------------
# plotting helpers
# ------------------------------------------------------------
def plot_augmentation_examples(features, labels, mean, std, file_path):
    """Two clips per class: the original next to each augmentation."""
    generator = np.random.default_rng(SEED)
    rows = []
    for label in (0, 1):
        candidates = np.flatnonzero(labels.numpy() == label)
        rows.extend((int(index), label) for index in generator.choice(candidates, 2, replace=False))

    mean, std = mean.cpu(), std.cpu()
    torch.manual_seed(SEED)
    fixed_eq = random_eq(1, MEL_BINS, "cpu")
    norm = lambda raw: (raw - mean) / std
    settings = [
        ("original", lambda raw: norm(raw)),
        ("time: speed 0.85, shift -8", lambda raw: warp_spectrograms(norm(raw), 0.85, -8, 1.0)),
        ("freq warp 0.90 (lower voice)", lambda raw: warp_spectrograms(norm(raw), 1.0, 0, 0.90)),
        ("freq warp 1.10 (higher voice)", lambda raw: warp_spectrograms(norm(raw), 1.0, 0, 1.10)),
        ("random tilt / EQ", lambda raw: norm(raw + fixed_eq)),
        ("SpecAugment", lambda raw: spec_augment(norm(raw))),
        ("all combined\n(random, as in training)", lambda raw: augment_batch(raw, mean, std)),
    ]
    figure, axes = plt.subplots(
        len(rows), len(settings), figsize=(22, 2.8 * len(rows)),
        sharex=True, sharey=True, constrained_layout=True,
    )

    for row, (index, label) in enumerate(rows):
        raw = features[index : index + 1]
        lower, upper = np.percentile(norm(raw).numpy(), (1, 99))
        for column, (title, transform) in enumerate(settings):
            axis = axes[row, column]
            plot = axis.imshow(
                transform(raw)[0, 0].numpy(), origin="lower", aspect="auto",
                interpolation="nearest", vmin=lower, vmax=upper, cmap="magma",
            )
            axis.set_title(title, fontsize=10)
            if column == 0:
                class_name = "mask" if label == 1 else "no mask"
                axis.set_ylabel(f"clip {index} ({class_name})\nmel bin")
            if row == len(rows) - 1:
                axis.set_xlabel("time frame (10 ms)")

    figure.colorbar(plot, ax=axes, label="normalized log-mel power", shrink=0.6)
    figure.suptitle("Training augmentation", fontsize=13)
    figure.savefig(file_path, dpi=130)
    plt.show()


def plot_eq_curves(file_path, count=12):
    """Random tilt/EQ gain curves, in dB, as applied to the spectrogram."""
    torch.manual_seed(SEED)
    gains_db = random_eq(count, MEL_BINS, "cpu")[:, 0, :, 0].numpy() * 10 / np.log(10)
    figure, axis = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for curve in gains_db:
        axis.plot(np.arange(MEL_BINS), curve, color=TRAIN_COLOR, alpha=0.5, linewidth=1.2)
    axis.axhline(0, color="#666666", linewidth=0.8)
    axis.set_xlabel("mel bin (low -> high frequency)")
    axis.set_ylabel("gain (dB)")
    axis.set_title(f"{count} random tilt/EQ curves (one is drawn per clip per batch)")
    axis.grid(True, alpha=0.25)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    figure.savefig(file_path, dpi=150)
    plt.show()


def plot_histories(histories, series, title, file_path, marker_epoch=None, marker_label=None):
    """Loss and accuracy side by side: thin line per run, bold line for the mean."""
    max_epochs = max(len(history["train_loss"]) for history in histories)
    epochs = np.arange(1, max_epochs + 1)
    figure, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)

    for axis, metric, y_label in (
        (axes[0], "loss", "BCE loss"), (axes[1], "accuracy", "accuracy"),
    ):
        for split, label, color in series:
            values = np.full((len(histories), max_epochs), np.nan)
            for run, history in enumerate(histories):
                curve = history[f"{split}_{metric}"]
                values[run, : len(curve)] = curve
                axis.plot(np.arange(1, len(curve) + 1), curve, color=color,
                          linewidth=0.8, alpha=0.3)
            axis.plot(epochs, np.nanmean(values, axis=0), color=color,
                      linewidth=2, label=f"{label} (mean of {len(histories)})")
        if marker_epoch is not None:
            axis.axvline(marker_epoch, color="#666666", linestyle=":", linewidth=1,
                         label=marker_label)
        axis.set_xlabel("epoch")
        axis.set_ylabel(y_label)
        axis.set_title("Loss" if metric == "loss" else "Accuracy")
        axis.grid(True, alpha=0.25)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)

    axes[0].legend(frameon=False)
    figure.suptitle(title, fontsize=13)
    figure.savefig(file_path, dpi=150)
    plt.show()


def plot_attention(model, features, labels, indices, mean, std, file_path):
    """Held-out clips with the attention weight the model gives each time step."""
    generator = np.random.default_rng(SEED)
    fold_labels = labels[indices].numpy()
    chosen = [int(index) for label in (0, 1)
              for index in generator.choice(indices[fold_labels == label], 2, replace=False)]

    model.eval()
    batch = (features[chosen].to(DEVICE) - mean) / std
    with torch.no_grad():
        logits, weights = model(batch, return_attention=True)
    probabilities = torch.sigmoid(logits).cpu().numpy()
    weights = weights.cpu().numpy()
    images = batch.cpu().numpy()
    frames, steps = images.shape[-1], weights.shape[1]
    centers = (np.arange(steps) + 0.5) * frames / steps

    figure, axes = plt.subplots(
        2, len(chosen), figsize=(18, 6), sharex=True, constrained_layout=True,
        gridspec_kw={"height_ratios": (3, 1)},
    )
    for column, index in enumerate(chosen):
        top, bottom = axes[0, column], axes[1, column]
        top.imshow(images[column, 0], origin="lower", aspect="auto", cmap="magma",
                   interpolation="nearest", vmin=-2.5, vmax=2.5)
        class_name = "mask" if int(labels[index]) == 1 else "no mask"
        top.set_title(f"clip {index} ({class_name})\nP(mask) = {probabilities[column]:.2f}",
                      fontsize=10)
        bottom.bar(centers, weights[column], width=0.8 * frames / steps, color=TRAIN_COLOR)
        bottom.axhline(1 / steps, color="#666666", linestyle=":", linewidth=1)
        bottom.set_xlim(-0.5, frames - 0.5)
        bottom.set_xlabel("time frame (10 ms)")
        for side in ("top", "right"):
            bottom.spines[side].set_visible(False)
    axes[0, 0].set_ylabel("mel bin")
    axes[1, 0].set_ylabel("attention weight")
    figure.suptitle("Attention pooling on held-out clips (dotted line = equal weight for every step)",
                    fontsize=13)
    figure.savefig(file_path, dpi=130)
    plt.show()


def plot_model_agreement(cnn, transformer, labels, file_path):
    """Out-of-fold probabilities of the two models against each other, by true label."""
    labels = labels.numpy()
    figure, axis = plt.subplots(figsize=(6.5, 6), constrained_layout=True)
    for label, name, color in ((0, "no mask", TRAIN_COLOR), (1, "mask", VALIDATION_COLOR)):
        chosen = labels == label
        axis.scatter(cnn[chosen], transformer[chosen], s=8, alpha=0.35, color=color,
                     edgecolors="none", label=f"{name} (true label)")
    axis.axhline(0.5, color="#666666", linewidth=0.8, linestyle=":")
    axis.axvline(0.5, color="#666666", linewidth=0.8, linestyle=":")
    axis.set_xlabel("CNN (try 4): P(mask)")
    axis.set_ylabel("CNN + transformer: P(mask)")
    correlation = np.corrcoef(cnn, transformer)[0, 1]
    axis.set_title(f"Out-of-fold predictions on {len(labels)} clips (correlation {correlation:.2f})\n"
                   "off-diagonal quadrants = clips where the models disagree", fontsize=11)
    axis.legend(frameon=False, markerscale=2.5, loc="upper left")
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    figure.savefig(file_path, dpi=150)
    plt.show()


# %% [markdown]
# ## Training, evaluation, and inference
#
# As in try 5, with these changes:
# * `train_epoch` applies mixup, then the augmentation. Training accuracy counts the label of the dominant clip in each mix. With mixup, training loss can't go near 0, because blended targets like 0.3 can't be predicted exactly;
# * `make_optimizer` warms the learning rate up, follows a cosine curve down to `SWA_LEARNING_RATE` by epoch `SWA_START`, then keeps it constant;
# * gradients are clipped only if `GRAD_CLIP` is set.


# %%
# ------------------------------------------------------------
# training, evaluation, and inference
# ------------------------------------------------------------
def train_epoch(model, loader, optimizer, loss_function, mean, std):
    """One epoch with mixup + augmentation. Accuracy counts the dominant clip's label."""
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for spectrograms, labels in loader:
        raw, targets = mixup(spectrograms.to(DEVICE), labels.to(DEVICE))
        spectrograms = augment_batch(raw, mean, std)

        optimizer.zero_grad(set_to_none=True)
        logits = model(spectrograms)
        loss = loss_function(logits, targets)
        loss.backward()
        if GRAD_CLIP:
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        total_loss += loss.item() * targets.size(0)
        correct += ((logits >= 0) == (targets >= 0.5)).sum().item()
        total += targets.size(0)

    return total_loss / total, correct / total


def evaluate(model, loader, loss_function, mean, std):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    probabilities = []

    with torch.no_grad():
        for spectrograms, labels in loader:
            spectrograms = (spectrograms.to(DEVICE) - mean) / std
            labels = labels.to(DEVICE)
            logits = model(spectrograms)

            total_loss += loss_function(logits, labels).item() * labels.size(0)
            correct += ((logits >= 0) == labels.bool()).sum().item()
            total += labels.size(0)
            probabilities.extend(torch.sigmoid(logits).cpu().numpy())

    return total_loss / total, correct / total, np.asarray(probabilities)


def predict(model, spectrograms, mean, std, view=None):
    """Probabilities for one view; view = (speed, shift, freq_scale) or None."""
    model.eval()
    loader = DataLoader(TensorDataset(spectrograms), batch_size=BATCH_SIZE, shuffle=False)
    predictions = []

    with torch.no_grad():
        for (batch,) in loader:
            batch = (batch.to(DEVICE) - mean) / std
            if view is not None and view != (1.0, 0, 1.0):
                batch = warp_spectrograms(batch, *view)
            predictions.extend(torch.sigmoid(model(batch)).cpu().numpy())

    return np.asarray(predictions)


def predict_tta(model, spectrograms, mean, std):
    return np.mean([predict(model, spectrograms, mean, std, view) for view in TTA_VIEWS], axis=0)


def adapt_batchnorm(model, spectrograms, mean, std):
    """AdaBN: copy of the model with BatchNorm statistics re-estimated on these clips."""
    adapted = copy.deepcopy(model)
    adapted.eval()
    for module in adapted.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.reset_running_stats()
            module.momentum = None          # cumulative average over all batches
            module.train()
    loader = DataLoader(TensorDataset(spectrograms), batch_size=BATCH_SIZE, shuffle=False)
    with torch.no_grad():
        for (batch,) in loader:
            adapted((batch.to(DEVICE) - mean) / std)
    adapted.eval()
    return adapted


def normalization_stats(features):
    mean = features.mean(dim=(0, 1, 3), keepdim=True).to(DEVICE)
    std = features.std(dim=(0, 1, 3), unbiased=False, keepdim=True).clamp_min(1e-5).to(DEVICE)
    return mean, std


def make_loss_function(labels):
    class_counts = torch.bincount(labels.long(), minlength=2).float()
    positive_weight = (class_counts[0] / class_counts[1]).to(DEVICE)
    return nn.BCEWithLogitsLoss(pos_weight=positive_weight)


def make_optimizer(model, epochs):
    """AdamW (no decay on biases, norms, position embedding); warmup, cosine to the SWA rate, constant."""
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        (no_decay if parameter.ndim <= 1 or name == "position" else decay).append(parameter)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": WEIGHT_DECAY},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=LEARNING_RATE,
    )
    floor = SWA_LEARNING_RATE / LEARNING_RATE

    def schedule(epoch):                      # epoch index: 0 = first epoch
        if epoch < WARMUP_EPOCHS:
            return (epoch + 1) / WARMUP_EPOCHS
        if epoch >= SWA_START:
            return floor
        progress = (epoch - WARMUP_EPOCHS) / max(SWA_START - WARMUP_EPOCHS, 1)
        return floor + (1.0 - floor) * 0.5 * (1.0 + np.cos(np.pi * progress))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)


def new_history():
    return {key: [] for key in (
        "train_loss", "validation_loss", "train_accuracy", "validation_accuracy"
    )}


def accuracy(probabilities, labels, threshold=0.5):
    return float(np.mean((probabilities >= threshold) == labels.numpy()))


def log_loss(probabilities, labels):
    probabilities = np.clip(probabilities, 1e-6, 1 - 1e-6)
    return float(-np.mean(labels * np.log(probabilities) + (1 - labels) * np.log(1 - probabilities)))


# %% [markdown]
# ## Load audio


# %%
# ------------------------------------------------------------
# load every split once (same features as tries 4 and 5)
# ------------------------------------------------------------
torch.manual_seed(SEED)
np.random.seed(SEED)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

train_names, train_labels = read_manifest(TRAIN_LABELS, has_labels=True)
validation_names, validation_labels = read_manifest(VALIDATION_LABELS, has_labels=True)
test_names, _ = read_manifest(TEST_NAMES, has_labels=False)

filters = make_mel_filterbank()
assert (filters.sum(axis=1) > 0).all(), "empty mel filter: raise FFT_SIZE or lower MEL_BINS"


def load_split(directory, names):
    features = torch.from_numpy(load_spectrograms(directory, names, filters))
    # Per-clip loudness normalization: remove each clip's overall level (one
    # number per clip). Spectral shape, which carries the mask cue, is kept.
    return features - features.mean(dim=(1, 2, 3), keepdim=True)


train_features = load_split(TRAIN_DIR, train_names)
validation_features = load_split(VALIDATION_DIR, validation_names)
test_features = load_split(TEST_DIR, test_names)
train_labels = torch.tensor(train_labels, dtype=torch.float32)
validation_labels = torch.tensor(validation_labels, dtype=torch.float32)

print(f"train {tuple(train_features.shape)}, validation {tuple(validation_features.shape)}, "
      f"test {tuple(test_features.shape)}")


# %% [markdown]
# ## Folds and the earlier models' predictions
#
# Checks that the folds match try 4's, and loads the out-of-fold (all 9000 clips) and test predictions of the other ensemble members: try 8's CNN and try 7b's SincNet. The try 4 CNN and try 5 transformer without SWA + mixup are loaded too, for comparison only.


# %%
# ------------------------------------------------------------
# same folds as before; earlier members' predictions
# ------------------------------------------------------------
all_features = torch.cat((train_features, validation_features))
all_labels = torch.cat((train_labels, validation_labels))
labels = all_labels.numpy()
folds = make_folds(labels)
checkpoint = torch.load(TRY4_FOLD_MODEL, map_location="cpu", weights_only=False)
assert np.array_equal(checkpoint["fold_indices"], folds[0]), "folds differ from try 4"
del checkpoint

previous = np.load(TRY5_PROBABILITIES)
assert np.array_equal(previous["labels"], labels) and list(previous["names"]) == list(test_names)
sincnet = np.load(SINCNET_PROBABILITIES)
assert np.array_equal(sincnet["labels"], labels) and list(sincnet["names"]) == list(test_names)
assert "SincNet" in str(sincnet["member_names"][2])
sincnet_out_of_fold, sincnet_test = sincnet["out_of_fold"][2], sincnet["test"][2]

cnn_swa = np.load(CNN_SWA_PROBABILITIES)
assert np.array_equal(cnn_swa["labels"], labels) and list(cnn_swa["names"]) == list(test_names)
cnn_swa_out_of_fold = cnn_swa[f"out_of_fold_{CNN_SWA_VARIANT}"]
cnn_swa_test = cnn_swa[f"test_{CNN_SWA_VARIANT}_tta"]

earlier = {
    "try 4 CNN": previous["cnn_out_of_fold"],
    "try 5 transformer": previous["transformer_out_of_fold"],
    f"try 8 CNN ({CNN_SWA_VARIANT})": cnn_swa_out_of_fold,
    "try 7b SincNet": sincnet_out_of_fold,
}
print(f"out-of-fold, {len(labels)} clips, TTA   accuracy   log loss")
for name, values in earlier.items():
    print(f"  {name:<28} {accuracy(values, all_labels):8.4f} {log_loss(values, labels):10.4f}")


# %% [markdown]
# ## 5-fold cross-validation of the CNN + transformer with SWA + mixup
#
# Same folds as before. Each fold:
# 1. trains for `EPOCHS` epochs with mixup + augmentation;
# 2. from epoch `SWA_START + 1` on, adds the current weights to a running average (SWA);
# 3. recomputes the averaged model's BatchNorm statistics on the clean, normalized training clips;
# 4. predicts its 1800 held-out clips (TTA) and the test set with both the SWA model and the single best epoch.
#
# The best epoch was *chosen* on those same held-out clips, so its held-out score is slightly optimistic. SWA involves no such choice.


# %%
# ------------------------------------------------------------
# 5-fold CV with SWA + mixup, on the same folds
# ------------------------------------------------------------
make_model = {"MaskCNN": MaskCNN, "MaskTransformer": MaskTransformer}[MODEL_CLASS]
all_indices = np.arange(len(all_labels))
out_of_fold_variants = {variant: np.zeros(len(labels), dtype=np.float32)
                        for variant in ("swa", "best_epoch")}
test_predictions = {"swa_plain": [], "swa_tta": [], "swa_tta_adabn": [], "best_epoch_tta": []}
fold_histories, best_epochs = [], []
start = time.time()
print(f"{MODEL_CLASS}: {FOLDS}-fold CV on {len(all_labels)} clips; "
      f"{EPOCHS} epochs per fold, averaging epochs {SWA_START + 1}-{EPOCHS}")

for fold_number, fold_indices in enumerate(folds, start=1):
    torch.manual_seed(SEED + fold_number)
    training_indices = np.setdiff1d(all_indices, fold_indices)
    fold_training_features = all_features[training_indices]
    fold_training_labels = all_labels[training_indices]

    mean, std = normalization_stats(fold_training_features)
    loss_function = make_loss_function(fold_training_labels)
    training_loader = DataLoader(
        TensorDataset(fold_training_features, fold_training_labels),
        batch_size=BATCH_SIZE, shuffle=True,
    )
    clean_training_loader = DataLoader(          # BatchNorm statistics for the SWA model
        TensorDataset((fold_training_features - mean.cpu()) / std.cpu()),
        batch_size=BATCH_SIZE, shuffle=False,
    )
    fold_loader = DataLoader(
        TensorDataset(all_features[fold_indices], all_labels[fold_indices]),
        batch_size=BATCH_SIZE, shuffle=False,
    )

    model = make_model().to(DEVICE)
    swa_model = AveragedModel(model)
    optimizer, scheduler = make_optimizer(model, EPOCHS)
    history = new_history()
    best_loss, best_epoch, best_state = float("inf"), 0, None
    print(f"\nfold {fold_number}/{FOLDS}")

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_accuracy = train_epoch(
            model, training_loader, optimizer, loss_function, mean, std
        )
        valid_loss, valid_accuracy, _ = evaluate(model, fold_loader, loss_function, mean, std)
        learning_rate = optimizer.param_groups[0]["lr"]
        scheduler.step()
        history["train_loss"].append(train_loss)
        history["validation_loss"].append(valid_loss)
        history["train_accuracy"].append(train_accuracy)
        history["validation_accuracy"].append(valid_accuracy)

        improved = valid_loss < best_loss
        if improved:
            best_loss, best_epoch = valid_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
        if epoch > SWA_START:
            swa_model.update_parameters(model)

        if improved or epoch % LOG_EVERY == 0:
            print(
                f"epoch {epoch:03} | train loss {train_loss:.4f}, acc {train_accuracy:.4f} | "
                f"val loss {valid_loss:.4f}, acc {valid_accuracy:.4f} | "
                f"lr {learning_rate:.2e} | {time.time() - start:.0f}s"
                + ("  *best" if improved else "") + ("  [averaging]" if epoch > SWA_START else "")
            )

    # SWA model: averaged weights + BatchNorm statistics recomputed on clean training clips
    update_bn(clean_training_loader, swa_model, device=DEVICE)
    averaged = swa_model.module
    swa_loss, swa_accuracy, _ = evaluate(averaged, fold_loader, loss_function, mean, std)
    model.load_state_dict(best_state)            # model = single best epoch from here on

    torch.save(
        {"swa_state": averaged.state_dict(), "best_epoch_state": best_state,
         "mean": mean.cpu(), "std": std.cpu(), "best_epoch": best_epoch,
         "fold_indices": fold_indices, "mel_bins": MEL_BINS, "fft_size": FFT_SIZE,
         "activation": ACTIVATION, "architecture": MODEL_CLASS},
        OUTPUT_DIR / FOLD_MODEL_NAME.format(fold_number),
    )
    fold_features = all_features[fold_indices]
    out_of_fold_variants["swa"][fold_indices] = predict_tta(averaged, fold_features, mean, std)
    out_of_fold_variants["best_epoch"][fold_indices] = predict_tta(model, fold_features, mean, std)
    test_predictions["swa_plain"].append(predict(averaged, test_features, mean, std))
    test_predictions["swa_tta"].append(predict_tta(averaged, test_features, mean, std))
    test_predictions["swa_tta_adabn"].append(predict_tta(
        adapt_batchnorm(averaged, test_features, mean, std), test_features, mean, std))
    test_predictions["best_epoch_tta"].append(predict_tta(model, test_features, mean, std))
    fold_histories.append(history)
    best_epochs.append(best_epoch)

    fold_labels = all_labels[fold_indices]
    held_out = lambda values: accuracy(values[fold_indices], fold_labels)
    print(f"fold {fold_number}: best single epoch {best_epoch} (val loss {best_loss:.4f}) | "
          f"SWA val loss {swa_loss:.4f}, acc {swa_accuracy:.4f}")
    print(f"  held-out accuracy with TTA: SWA {held_out(out_of_fold_variants['swa']):.4f}, "
          f"best epoch {held_out(out_of_fold_variants['best_epoch']):.4f}, "
          f"try 5 transformer (no SWA) {held_out(earlier['try 5 transformer']):.4f} | "
          f"{time.time() - start:.0f}s")

print(f"\nbest single epochs per fold: {best_epochs}")
print(f"out-of-fold, all {len(labels)} clips, TTA   accuracy   log loss")
for variant, values in out_of_fold_variants.items():
    note = "  (epoch chosen on these clips: slightly optimistic)" if variant == "best_epoch" else ""
    print(f"  {variant:<28} {accuracy(values, all_labels):8.4f} {log_loss(values, labels):10.4f}{note}")
print(f"  {'try 5 transformer (no SWA)':<28} {accuracy(earlier['try 5 transformer'], all_labels):8.4f} "
      f"{log_loss(earlier['try 5 transformer'], labels):10.4f}")
print("5-fold ensemble, predicted mask fraction on test:")
for variant, values in test_predictions.items():
    print(f"  {variant:<15} {np.mean(np.mean(values, axis=0) >= 0.5):.3f}")

plot_histories(
    fold_histories,
    (("train", "train (augmented + mixup)", TRAIN_COLOR),
     ("validation", "validation fold", VALIDATION_COLOR)),
    f"CNN + transformer with SWA + mixup: 5-fold cross-validation on all {len(labels)} labelled clips",
    CV_PLOT,
    marker_epoch=SWA_START,
    marker_label=f"weight averaging starts after epoch {SWA_START}",
)


# %% [markdown]
# ## What the attention pooling looks at
#
# Four clips held out from the last fold, with the SWA model's attention weight per time step (as in try 5).


# %%
plot_attention(averaged, all_features, all_labels, fold_indices, mean, std, ATTENTION_PLOT)


# %% [markdown]
# ## 3-model ensemble and submission
#
# `submission11.csv` averages the TTA probabilities of the three retrained models: try 8's CNN, this notebook's CNN + transformer and try 7b's SincNet, with weights `ENSEMBLE_WEIGHTS` (1/3 each), thresholded at 0.5.
#
# Printed first: each member's out-of-fold accuracy and log loss on all 9000 clips, then, for every pair, how often they disagree and how correlated their errors are. The weight table compares equal thirds with the try 8 ensemble (with the old try 5 transformer) and lists the 5 best combinations on a 0.1 grid, by out-of-fold log loss. It's for information only, unless `ENSEMBLE_WEIGHTS = "auto"`; out-of-fold scores come from seen speakers, so small gains are weak evidence for the test set.


# %%
# ------------------------------------------------------------
# compare the three members, write SUBMISSION_FILE
# ------------------------------------------------------------
new_test = {variant: np.mean(values, axis=0) for variant, values in test_predictions.items()}
members = {
    f"CNN {CNN_SWA_VARIANT} (try 8)": (cnn_swa_out_of_fold, cnn_swa_test),
    f"CNN+transformer {NEW_VARIANT} (try 9)": (out_of_fold_variants[NEW_VARIANT], new_test[f"{NEW_VARIANT}_tta"]),
    "SincNet (try 7b)": (sincnet_out_of_fold, sincnet_test),
}
references = {
    "try 8 ensemble (try 5 transformer instead)": (previous["transformer_out_of_fold"], previous["transformer_test_tta"]),
}
names = list(members)
out_of_fold = np.stack([values[0] for values in members.values()])
test = np.stack([values[1] for values in members.values()])

print(f"{'member':<32} OOF accuracy   OOF log loss   test mask fraction")
for name, oof, tst in zip(names, out_of_fold, test):
    print(f"  {name:<30} {accuracy(oof, all_labels):12.4f} {log_loss(oof, labels):14.4f} "
          f"{np.mean(tst >= 0.5):20.3f}")

wrong = (out_of_fold >= 0.5) != labels
print(f"\n{'pair':<62} disagree   both wrong   error corr.")
for first in range(3):
    for second in range(first + 1, 3):
        pair = f"{names[first]} / {names[second]}"
        print(f"  {pair:<60} {np.mean(wrong[first] != wrong[second]):7.1%} "
              f"{np.mean(wrong[first] & wrong[second]):11.1%} "
              f"{np.corrcoef(wrong[first], wrong[second])[0, 1]:12.2f}")

grid = [np.array((a, b, 10 - a - b)) / 10 for a in range(11) for b in range(11 - a)]
scores = [(log_loss(w @ out_of_fold, labels), w) for w in grid]
rows = [("equal thirds", out_of_fold.mean(axis=0), test.mean(axis=0))]
for name, (oof, tst) in references.items():          # swap one member for its earlier version
    index = 0 if "CNN instead" in name else 1
    swapped_oof, swapped_test = out_of_fold.copy(), test.copy()
    swapped_oof[index], swapped_test[index] = oof, tst
    rows.append((name, swapped_oof.mean(axis=0), swapped_test.mean(axis=0)))
for rank, (_, w) in enumerate(sorted(scores, key=lambda s: s[0])[:5], start=1):
    rows.append((f"best #{rank} {tuple(float(x) for x in np.round(w, 1))}", w @ out_of_fold, w @ test))
print(f"\n{'weights (' + ', '.join(n.split(' ')[0] for n in names) + ')':<46} OOF log loss   OOF accuracy   test mask fraction")
for name, oof, tst in rows:
    print(f"  {name:<44} {log_loss(oof, labels):12.4f} {accuracy(oof, all_labels):14.4f} "
          f"{np.mean(tst >= 0.5):20.3f}")

if ENSEMBLE_WEIGHTS == "auto":
    weights = min(scores, key=lambda s: s[0])[1]
else:
    weights = np.asarray(ENSEMBLE_WEIGHTS, dtype=float)
    assert weights.shape == (3,) and abs(weights.sum() - 1) < 1e-6 and (weights >= 0).all(), \
        "ENSEMBLE_WEIGHTS must be 'auto' or 3 non-negative numbers summing to 1"
ensemble_test = weights @ test
submission = (ensemble_test >= 0.5).astype(int)

with SUBMISSION_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(("name", "label"))
    writer.writerows(zip(test_names, submission))
np.savez(
    NEW_PROBABILITIES, names=np.asarray(test_names), labels=labels,
    **{f"out_of_fold_{variant}": values for variant, values in out_of_fold_variants.items()},
    **{f"test_{variant}": values for variant, values in new_test.items()},
    member_names=np.asarray(names), weights=weights, ensemble_test=ensemble_test,
)

print(f"\nsaved {SUBMISSION_FILE.name}: weights "
      f"{', '.join(f'{n} {w:.2f}' for n, w in zip(names, weights))} "
      f"({'auto' if ENSEMBLE_WEIGHTS == 'auto' else 'fixed'})")
print(f"mask fraction {submission.mean():.3f} (labelled data: {labels.mean():.3f})")
compare_with = {"submission8.csv (try 7b ensemble, 0.803)": PREVIOUS_SUBMISSION,
                "submission10.csv (try 8 ensemble)": TRY8_SUBMISSION}
for description, path in compare_with.items():
    if not path.exists():
        print(f"{path.name} not found, skipped")
        continue
    with path.open(encoding="utf-8") as file:
        other = {row["name"]: int(row["label"]) for row in csv.DictReader(file)}
    other = np.array([other[name] for name in test_names])
    print(f"labels changed vs {description}: {int((submission != other).sum())} of {len(submission)}")
