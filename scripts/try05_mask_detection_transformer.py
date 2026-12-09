# Converted from mask_detection_transformer.ipynb (try 5).
# Writes submission5.csv.
#
# Every "# %%" line starts one notebook cell, in the notebook's order; "# %% [markdown]"
# cells hold the notebook's markdown text as comments. The code of every cell is the
# notebook's code, unchanged. The only addition is the block right below.
#
# Run it from the repository root, or from any folder inside it (the code finds the
# root by looking for train.txt):
#     python scripts/try05_mask_detection_transformer.py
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
# # Surgical mask detection: try 5, CNN + transformer ensembled with try 4
#
# | try | method | public test |
# |---|---|---|
# | 1 | 5-fold CNN ensemble | 0.757 |
# | 2 | single CNN, 300 + 100 epochs | 0.730 |
# | 3 | 5-fold + SpecAugment + weight decay 1e-3 | 0.744 |
# | 4 | 5-fold, 128 mels, speaker/channel augmentation, TTA | similar to try 1 |
#
# Tuning the same CNN has stopped moving the test score. An ensemble only helps when its members make *different* mistakes, so try 5 adds a model that looks at the clip differently and averages it with try 4.
#
# ### The new model
# 1. **CNN front-end**: the same residual blocks as try 4, but the last block halves only the frequency axis. That leaves **25 time steps of 40 ms** each, summarised over 4 frequency bands.
# 2. **Transformer encoder** (2 layers, 4 heads, width 128): each time step can compare itself with every other step in the clip. The CNN only sees local patterns and averages them; the transformer can relate, say, a vowel at the start to one at the end.
# 3. **Attention pooling**: a learned weight per time step replaces the flatten layer. The model can focus on voiced frames, where the mask's muffling is audible, and ignore silence. It also drops the ~390K-parameter flatten head.
#
# The model is small (about 0.6M parameters), because a transformer trained from scratch on 9000 one-second clips overfits quickly. It uses a 5-epoch learning-rate warmup, gradient clipping, and AdamW weight decay 0.01 (excluding biases, norms, and the position embedding), the usual recipe for training transformers stably.
#
# ### Ensembling
# * The transformer is trained on **exactly the same 5 folds** as try 4, with the same features and augmentation. Try 4's saved fold models are reloaded, so both models have out-of-fold predictions for all 9000 clips, made by models that never trained on those clips.
# * Those predictions show how often the two models disagree, and which averaging weight works best. They measure seen speakers only, so they are a guide to the weight, not an estimate of the test score.
# * `submission5.csv` = weighted average of the two models' TTA probabilities, threshold 0.5.


# %%
"""Train a CNN + transformer on mel-spectrograms and ensemble it with the try 4 CNN."""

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
SUBMISSION_FILE = ROOT_DIR / "submission5.csv"

# try 4 outputs (must exist: run mask_detection_training.ipynb first)
CNN_MODEL_FILES = [OUTPUT_DIR / f"fold_model_{k}.pt" for k in range(1, 6)]
TRY4_PROBABILITIES = OUTPUT_DIR / "test_probabilities.npz"

# try 5 outputs
TRANSFORMER_CV_PLOT = OUTPUT_DIR / "transformer_cv_train_validation.png"
ATTENTION_PLOT = OUTPUT_DIR / "transformer_attention.png"
AGREEMENT_PLOT = OUTPUT_DIR / "cnn_vs_transformer.png"
ENSEMBLE_PROBABILITIES = OUTPUT_DIR / "ensemble_probabilities.npz"

# transformer's share of the averaged probability: "auto" picks the weight with
# the lowest out-of-fold log loss; a number from 0 to 1 fixes it
ENSEMBLE_WEIGHT = "auto"

# features (identical to try 4, so the try 4 models can be reused)
SAMPLE_RATE = 16_000
FFT_SIZE = 1024
HOP_SIZE = 160               # 10 ms -> 101 frames per 1 s clip
MEL_BINS = 128
FRAMES = 1 + SAMPLE_RATE // HOP_SIZE

# model
ACTIVATION = "leaky_relu"    # CNN blocks; must match try 4's checkpoints
MODEL_DIM = 128              # transformer width
ATTENTION_HEADS = 4
TRANSFORMER_LAYERS = 2
FEEDFORWARD_DIM = 256
TRANSFORMER_DROPOUT = 0.1
HEAD_DROPOUT = 0.3

# training
FOLDS = 5
BATCH_SIZE = 64
EPOCHS = 120                 # max epochs per fold
EARLY_STOPPING = 20          # patience on validation-fold loss
LEARNING_RATE = 1e-3         # peak, after warmup; cosine -> MIN_LEARNING_RATE
MIN_LEARNING_RATE = 1e-5
WARMUP_EPOCHS = 5
WEIGHT_DECAY = 1e-2          # AdamW, weight matrices only
GRAD_CLIP = 1.0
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
# Same function and seed as try 4, so the folds are identical; this is checked when the try 4 models are loaded.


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
#
# Unchanged, except that `ResidualBlock` now takes a pooling size (default 2, as before). Needed to reload try 4's fold models.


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
# ## Augmentation
#
# Identical to try 4: random tilt/EQ, time stretch/shift + frequency warp, and SpecAugment. The examples are plotted in the try 4 notebook (`augmentation_examples.png`).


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
# Same as try 4, with two changes for the transformer:
# * gradients are clipped to norm 1.0;
# * `make_optimizer` warms the learning rate up linearly over 5 epochs, then follows a cosine decay. Weight decay applies to weight matrices only.
#
# `adapt_batchnorm` (AdaBN) still works: it re-estimates the CNN front-end's BatchNorm statistics. The transformer uses LayerNorm, which normalizes each clip by itself and needs no adapting.


# %%
# ------------------------------------------------------------
# training, evaluation, and inference
# ------------------------------------------------------------
def train_epoch(model, loader, optimizer, loss_function, mean, std):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for spectrograms, labels in loader:
        spectrograms = augment_batch(spectrograms.to(DEVICE), mean, std)
        labels = labels.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)
        logits = model(spectrograms)
        loss = loss_function(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += ((logits >= 0) == labels.bool()).sum().item()
        total += labels.size(0)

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
    """AdamW (no decay on biases, norms, position embedding); linear warmup, then cosine."""
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        (no_decay if parameter.ndim <= 1 or name == "position" else decay).append(parameter)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": WEIGHT_DECAY},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=LEARNING_RATE,
    )
    floor = MIN_LEARNING_RATE / LEARNING_RATE

    def schedule(epoch):
        if epoch < WARMUP_EPOCHS:
            return (epoch + 1) / WARMUP_EPOCHS
        progress = min((epoch - WARMUP_EPOCHS) / max(epochs - WARMUP_EPOCHS, 1), 1.0)
        return floor + (1.0 - floor) * 0.5 * (1.0 + np.cos(np.pi * progress))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)


def new_history():
    return {key: [] for key in (
        "train_loss", "validation_loss", "train_accuracy", "validation_accuracy"
    )}


def accuracy(probabilities, labels, threshold=0.5):
    return float(np.mean((probabilities >= threshold) == labels.numpy()))


# %% [markdown]
# ## Load audio


# %%
# ------------------------------------------------------------
# load every split once (same features as try 4)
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
# ## Reload try 4's CNN fold models
#
# Each try 4 fold model predicts, with TTA, the 1800 clips it was held out from, and the test set. The cell checks that the folds match and that the test predictions reproduce try 4's saved probabilities.


# %%
# ------------------------------------------------------------
# try 4 CNN: out-of-fold and test predictions (TTA)
# ------------------------------------------------------------
all_features = torch.cat((train_features, validation_features))
all_labels = torch.cat((train_labels, validation_labels))
folds = make_folds(all_labels.numpy())
cnn_out_of_fold = np.zeros(len(all_labels), dtype=np.float32)
cnn_test_folds = []

for fold_number, (fold_indices, path) in enumerate(zip(folds, CNN_MODEL_FILES), start=1):
    checkpoint = torch.load(path, map_location=DEVICE, weights_only=False)
    assert np.array_equal(checkpoint["fold_indices"], fold_indices), f"{path.name}: different folds"
    assert (checkpoint["mel_bins"], checkpoint["fft_size"], checkpoint["activation"]) == (
        MEL_BINS, FFT_SIZE, ACTIVATION), f"{path.name}: different features or activation"
    cnn = MaskCNN().to(DEVICE)
    cnn.load_state_dict(checkpoint["model_state"])
    mean, std = checkpoint["mean"].to(DEVICE), checkpoint["std"].to(DEVICE)
    cnn_out_of_fold[fold_indices] = predict_tta(cnn, all_features[fold_indices], mean, std)
    cnn_test_folds.append(predict_tta(cnn, test_features, mean, std))
    print(f"fold {fold_number}: held-out accuracy (TTA) "
          f"{accuracy(cnn_out_of_fold[fold_indices], all_labels[fold_indices]):.4f}")

cnn_test = np.mean(cnn_test_folds, axis=0)
saved = np.load(TRY4_PROBABILITIES)
assert list(saved["names"]) == list(test_names)
print(f"\ntry 4 CNN: out-of-fold accuracy (TTA) {accuracy(cnn_out_of_fold, all_labels):.4f}, "
      f"test mask fraction {np.mean(cnn_test >= 0.5):.3f}")
print(f"largest difference from try 4's saved test probabilities: "
      f"{np.abs(saved['tta'] - cnn_test).max():.1e}")
del cnn


# %% [markdown]
# ## 5-fold cross-validation of the CNN + transformer
#
# Same loop as try 4: each fold trains on 7200 clips and keeps the weights with the lowest loss on the other 1800 (patience 20). The best weights then predict their held-out clips and the test set with TTA. Fold models are saved as `transformer_fold_model_{k}.pt`; try 4's files are not touched.


# %%
# ------------------------------------------------------------
# 5-fold CV of the transformer on the same folds
# ------------------------------------------------------------
all_indices = np.arange(len(all_labels))
transformer_out_of_fold = np.zeros(len(all_labels), dtype=np.float32)
test_predictions = {"plain": [], "tta": [], "tta_adabn": []}
fold_histories = []
best_epochs = []
start = time.time()
print(f"{FOLDS}-fold CV on {len(all_labels)} clips")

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
    fold_loader = DataLoader(
        TensorDataset(all_features[fold_indices], all_labels[fold_indices]),
        batch_size=BATCH_SIZE, shuffle=False,
    )

    model = MaskTransformer().to(DEVICE)
    optimizer, scheduler = make_optimizer(model, EPOCHS)
    history = new_history()
    best_loss, best_epoch, best_state, stale_epochs = float("inf"), 0, None, 0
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
            best_loss, best_epoch, stale_epochs = valid_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale_epochs += 1

        if improved or epoch % LOG_EVERY == 0:
            print(
                f"epoch {epoch:03} | train loss {train_loss:.4f}, acc {train_accuracy:.4f} | "
                f"val loss {valid_loss:.4f}, acc {valid_accuracy:.4f} | "
                f"lr {learning_rate:.2e} | {time.time() - start:.0f}s"
                + ("  *best" if improved else "")
            )
        if stale_epochs >= EARLY_STOPPING:
            break

    model.load_state_dict(best_state)
    torch.save(
        {"model_state": best_state, "mean": mean.cpu(), "std": std.cpu(),
         "best_epoch": best_epoch, "fold_indices": fold_indices,
         "mel_bins": MEL_BINS, "fft_size": FFT_SIZE, "activation": ACTIVATION,
         "architecture": "MaskTransformer"},
        OUTPUT_DIR / f"transformer_fold_model_{fold_number}.pt",
    )
    transformer_out_of_fold[fold_indices] = predict_tta(model, all_features[fold_indices], mean, std)
    test_predictions["plain"].append(predict(model, test_features, mean, std))
    test_predictions["tta"].append(predict_tta(model, test_features, mean, std))
    test_predictions["tta_adabn"].append(predict_tta(
        adapt_batchnorm(model, test_features, mean, std), test_features, mean, std
    ))
    fold_histories.append(history)
    best_epochs.append(best_epoch)
    fold_labels = all_labels[fold_indices]
    print(f"fold {fold_number}: best val loss {best_loss:.4f} at epoch {best_epoch} | "
          f"held-out accuracy (TTA): transformer "
          f"{accuracy(transformer_out_of_fold[fold_indices], fold_labels):.4f}, "
          f"try 4 CNN {accuracy(cnn_out_of_fold[fold_indices], fold_labels):.4f} | "
          f"test mask fraction {np.mean(test_predictions['tta'][-1] >= 0.5):.3f}")

print(f"\nbest epochs per fold: {best_epochs}")
print(f"out-of-fold accuracy (TTA) on all {len(all_labels)} clips: "
      f"transformer {accuracy(transformer_out_of_fold, all_labels):.4f}, "
      f"try 4 CNN {accuracy(cnn_out_of_fold, all_labels):.4f}")
print("transformer 5-fold ensemble, predicted mask fraction on test:")
for variant, values in test_predictions.items():
    print(f"  {variant:<10} {np.mean(np.mean(values, axis=0) >= 0.5):.3f}")

plot_histories(
    fold_histories,
    (("train", "train (augmented)", TRAIN_COLOR),
     ("validation", "validation fold", VALIDATION_COLOR)),
    f"CNN + transformer: 5-fold cross-validation on all {len(all_labels)} labelled clips",
    TRANSFORMER_CV_PLOT,
    marker_epoch=int(np.median(best_epochs)),
    marker_label=f"median best epoch ({int(np.median(best_epochs))})",
)


# %% [markdown]
# ## What the attention pooling looks at
#
# Four clips held out from the last fold: the normalized spectrogram, and below it the weight each of the 25 time steps gets in the final average. If the model has learned something sensible, weight should go to voiced frames and away from silence. Weights near the dotted line mean the model averages the whole clip evenly, like the CNN does.


# %%
plot_attention(model, all_features, all_labels, fold_indices, mean, std, ATTENTION_PLOT)


# %% [markdown]
# ## Ensemble and submission
#
# First, how different the two models' mistakes are, out-of-fold:
# * **disagreement**: the share of clips where they predict different labels; the averaging can only change a label where the models disagree;
# * **error correlation**: 1 would mean identical mistakes and nothing to gain.
#
# Then the table tries transformer weights from 0 (try 4 alone) to 1 (transformer alone). With `ENSEMBLE_WEIGHT = "auto"`, the weight with the lowest out-of-fold log loss is used; log loss is smoother than accuracy for picking a weight. These numbers come from seen speakers, so treat them as relative only. If the best weight is at 0 or 1, the ensemble isn't helping, and the scatter plot should show why.


# %%
# ------------------------------------------------------------
# compare the models, choose the weight, write submission5.csv
# ------------------------------------------------------------
def log_loss(probabilities, labels):
    probabilities = np.clip(probabilities, 1e-6, 1 - 1e-6)
    return float(-np.mean(labels * np.log(probabilities) + (1 - labels) * np.log(1 - probabilities)))


labels = all_labels.numpy()
transformer_test = {variant: np.mean(values, axis=0) for variant, values in test_predictions.items()}
cnn_wrong = (cnn_out_of_fold >= 0.5) != labels
transformer_wrong = (transformer_out_of_fold >= 0.5) != labels

print(f"out-of-fold, {len(labels)} clips, TTA   accuracy   log loss")
for name, values in (("try 4 CNN", cnn_out_of_fold), ("CNN + transformer", transformer_out_of_fold)):
    print(f"  {name:<22} {accuracy(values, all_labels):8.4f} {log_loss(values, labels):10.4f}")
print(f"\nmodels disagree on {np.mean(cnn_wrong != transformer_wrong):.1%} of clips out-of-fold "
      f"and {np.mean((cnn_test >= 0.5) != (transformer_test['tta'] >= 0.5)):.1%} of test clips")
print(f"both wrong on {np.mean(cnn_wrong & transformer_wrong):.1%} of clips; "
      f"error correlation {np.corrcoef(cnn_wrong, transformer_wrong)[0, 1]:.2f}")

weights = np.round(np.linspace(0.0, 1.0, 11), 1)
losses = []
print(f"\n{'weight':>6} | OOF accuracy | OOF log loss | test mask fraction")
for weight in weights:
    out_of_fold = (1 - weight) * cnn_out_of_fold + weight * transformer_out_of_fold
    test = (1 - weight) * cnn_test + weight * transformer_test["tta"]
    losses.append(log_loss(out_of_fold, labels))
    print(f"{weight:6.1f} | {accuracy(out_of_fold, all_labels):12.4f} | {losses[-1]:12.4f} | "
          f"{np.mean(test >= 0.5):18.3f}")

if ENSEMBLE_WEIGHT == "auto":
    weight = float(weights[int(np.argmin(losses))])
else:
    weight = float(ENSEMBLE_WEIGHT)
    assert 0.0 <= weight <= 1.0, "ENSEMBLE_WEIGHT must be 'auto' or between 0 and 1"
ensemble_test = (1 - weight) * cnn_test + weight * transformer_test["tta"]
submission = (ensemble_test >= 0.5).astype(int)

with SUBMISSION_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(("name", "label"))
    writer.writerows(zip(test_names, submission))
np.savez(
    ENSEMBLE_PROBABILITIES, names=np.asarray(test_names), labels=labels, weight=weight,
    cnn_out_of_fold=cnn_out_of_fold, transformer_out_of_fold=transformer_out_of_fold,
    cnn_test=cnn_test, ensemble_test=ensemble_test,
    **{f"transformer_test_{variant}": values for variant, values in transformer_test.items()},
)

print(f"\nsaved {SUBMISSION_FILE.name}: transformer weight {weight:.1f} "
      f"({'auto' if ENSEMBLE_WEIGHT == 'auto' else 'fixed'}), "
      f"mask fraction {submission.mean():.3f} (labelled data: {labels.mean():.3f})")
print(f"labels changed vs submission4 (try 4 alone): {int((submission != (cnn_test >= 0.5)).sum())} "
      f"of {len(submission)}")

plot_model_agreement(cnn_out_of_fold, transformer_out_of_fold, all_labels, AGREEMENT_PLOT)
