# Converted from mask_detection_training.ipynb (try 4).
# Writes submission4.csv.
#
# Every "# %%" line starts one notebook cell, in the notebook's order; "# %% [markdown]"
# cells hold the notebook's markdown text as comments. The code of every cell is the
# notebook's code, unchanged. The only addition is the block right below.
#
# Run it from the repository root, or from any folder inside it (the code finds the
# root by looking for train.txt):
#     python scripts/try04_mask_detection_training.py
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
# # Surgical mask detection: try 4, robustness to unseen speakers
#
# ### Why the earlier tries plateaued
# | try | method | local estimate | public test |
# |---|---|---|---|
# | 1 | 5-fold ensemble | 0.869 (out-of-fold) | **0.757** |
# | 2 | single model, 300 + 100 epochs | 0.863 (validation.txt) | 0.730 |
# | 3 | 5-fold + SpecAugment + weight decay 1e-3 | 0.882 (validation.txt) | 0.744 |
#
# The public leaderboard scores 900 clips, so ±1.4% is noise. The real problem is the 12-point gap between local and test accuracy. To measure it, a classifier was trained to tell clips from two splits apart, using simple spectrogram statistics (AUC 0.5 = indistinguishable):
# * **train vs validation: AUC 0.54.** They come from the same distribution, so `validation.txt` cannot predict the test score.
# * **train vs test: AUC 0.96**, and still 0.89 after per-clip normalization. The test set most likely contains **different speakers**.
# * Test clips have less energy above ~4 kHz. That shift correlates 0.61 with the mask effect, so every try over-predicts masks on test (54–59% vs 51% in the labels).
#
# ### What changes in try 4 (based on try 1)
# **Features**
# * 128 mel bins, with the FFT size raised to 1024; at 512, 26 of the 128 filters would cover one frequency bin or less.
# * Each clip's overall loudness is normalized (a single number per clip). The spectral shape is kept, because full per-bin normalization removed too much of the mask signal.
#
# **Training augmentation**, aimed at speaker and channel differences
# * frequency warping, a form of vocal tract length perturbation (VTLP) that simulates different voices;
# * a random spectral tilt and smooth EQ curve, so the absolute high-frequency level is unreliable;
# * the existing time stretch/shift, plus milder SpecAugment (1 frequency mask + 1 time mask);
# * weight decay 5e-4, between try 1 (1e-4) and try 3 (1e-3).
#
# **Training.** 5-fold CV runs on all 9000 labelled clips (train + validation), and the 5 early-stopped fold models are the final ensemble. Tries 1–3 instead retrained 5 new models on all data for a fixed number of epochs; dropping that step halves the runtime.
#
# **Inference.** `submission4.csv` uses the variant chosen by `SUBMISSION_VARIANT`:
# * `"plain"`: a single pass, as in tries 1–3.
# * `"tta"` (default): test-time augmentation, averaging 7 shifted, stretched and warped copies of each clip. It rarely hurts, so it's the safe choice when only one submission is possible.
# * `"tta_adabn"`: TTA + AdaBN, where BatchNorm statistics are recomputed on the test audio (no labels used). This targets the shift directly but changes many labels, so it's a bigger bet.
# * `"tta_adabn_prior"`: as `tta_adabn`, with the threshold set so the predicted mask fraction matches the training labels (51.2%).
#
# Probabilities for every variant are saved to `mask_model_output/test_probabilities.npz`, so a later submission can use a different variant without retraining.


# %%
"""Train a residual CNN ensemble on audio mel-spectrograms and save local predictions."""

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

SUBMISSION_FILE = ROOT_DIR / "submission4.csv"
# which inference variant goes into SUBMISSION_FILE:
# "plain" | "tta" | "tta_adabn" | "tta_adabn_prior"
SUBMISSION_VARIANT = "tta"

AUGMENTATION_PLOT = OUTPUT_DIR / "augmentation_examples.png"
EQ_PLOT = OUTPUT_DIR / "eq_curves.png"
CV_PLOT = OUTPUT_DIR / "cv_train_validation.png"
TEST_PROBABILITIES = OUTPUT_DIR / "test_probabilities.npz"

# features
SAMPLE_RATE = 16_000
FFT_SIZE = 1024              # was 512; needed for 128 non-degenerate mel filters
HOP_SIZE = 160               # 10 ms -> 101 frames per 1 s clip
MEL_BINS = 128               # was 64

# training
FOLDS = 5
BATCH_SIZE = 64
EPOCHS = 100                 # max epochs per fold
EARLY_STOPPING = 15          # patience on validation-fold loss
LEARNING_RATE = 1e-3         # cosine -> MIN_LEARNING_RATE
MIN_LEARNING_RATE = 1e-5
WEIGHT_DECAY = 5e-4          # try 1: 1e-4, try 3: 1e-3
ACTIVATION = "leaky_relu"    # "relu" (tries 1-2) | "leaky_relu"
LOG_EVERY = 5
SEED = 42

# augmentation (training only)
SPEED_RANGE = (0.85, 1.15)   # time stretch
MAX_SHIFT = 8                # time shift, frames
WARP_RANGE = (0.90, 1.10)    # frequency warp (VTLP): simulates a different vocal tract
TILT_RANGE = 1.0             # max edge-to-edge spectral tilt, natural-log units (~4.3 dB)
EQ_AMPLITUDE = 0.3           # max amplitude of the smooth random EQ curve (~1.3 dB)
FREQ_MASKS, FREQ_MASK_WIDTH = 1, 12   # SpecAugment (milder than try 3)
TIME_MASKS, TIME_MASK_WIDTH = 1, 10

# test-time augmentation views: (speed, shift, frequency warp)
TTA_VIEWS = [
    (1.00, 0, 1.00),
    (1.00, -4, 1.00), (1.00, 4, 1.00),
    (0.95, 0, 1.00), (1.05, 0, 1.00),
    (1.00, 0, 0.96), (1.00, 0, 1.04),
]

# Series colors: training = blue, validation / held-out = orange.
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
# ## Residual CNN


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
    def __init__(self, input_channels, output_channels):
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
        self.pool = nn.MaxPool2d(2)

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
# ## Augmentation
#
# All augmentations are redrawn for every clip in every batch:
# 1. **Tilt/EQ** (in log-power units, before normalization): adds a random straight line across the mel axis plus a smooth random curve, made of 3 cosine components. This imitates a different microphone or channel, and the high-frequency level differences between train and test.
# 2. **Time stretch/shift and frequency warp**, done in one resampling step. The warp stretches or squeezes the mel axis by 0.9 to 1.1×, moving formants and harmonics up or down the way a different vocal tract length would.
# 3. **SpecAugment**: 1 frequency band (up to 12 of 128 mel bins) and 1 time span (up to 10 frames) set to the mean.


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


# %% [markdown]
# ## Training, evaluation, and inference
#
# Prediction has three variants:
# * `predict`: a single pass, as in tries 1–3;
# * `predict_tta`: the average over the `TTA_VIEWS` copies;
# * `adapt_batchnorm` (AdaBN): returns a copy of the model whose BatchNorm statistics are recomputed on the given unlabelled clips. The network was trained with BatchNorm statistics from the training speakers. Re-estimating them on the test audio lets the model adjust to the test distribution's feature levels without using any labels.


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
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=MIN_LEARNING_RATE
    )
    return optimizer, scheduler


def new_history():
    return {key: [] for key in (
        "train_loss", "validation_loss", "train_accuracy", "validation_accuracy"
    )}


def accuracy(probabilities, labels, threshold=0.5):
    return float(np.mean((probabilities >= threshold) == labels.numpy()))


# %% [markdown]
# ## Load audio and plot the augmentation


# %%
# ------------------------------------------------------------
# load every split once and show what the augmentation does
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
plot_augmentation_examples(
    train_features, train_labels, *normalization_stats(train_features), AUGMENTATION_PLOT
)
plot_eq_curves(EQ_PLOT)


# %% [markdown]
# ## 5-fold cross-validation on all 9000 labelled clips
#
# `train.txt` and `validation.txt` are combined: they come from the same distribution, so keeping `validation.txt` separate gained nothing. Each fold trains on 7200 clips, validates on the other 1800, and keeps the weights with the lowest validation loss (patience 15).
#
# There is no refit step: **the 5 fold models are the final ensemble**. Each one predicts the test set three ways (plain, TTA, and TTA after AdaBN on the test audio). Every model in the ensemble has been early-stopped and scored on clips it never trained on.
#
# The out-of-fold accuracy covers all 9000 clips, but it measures seen speakers only and will be well above the leaderboard score. The more useful number is the **predicted mask fraction on test** for each variant, as a check on the over-predicted masks (51.2% in the labels).


# %%
# ------------------------------------------------------------
# 5-fold CV on train + validation; the fold models predict the test set
# ------------------------------------------------------------
all_features = torch.cat((train_features, validation_features))
all_labels = torch.cat((train_labels, validation_labels))
folds = make_folds(all_labels.numpy())
all_indices = np.arange(len(all_labels))
out_of_fold = np.zeros(len(all_labels), dtype=np.float32)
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

    model = MaskCNN().to(DEVICE)
    optimizer, scheduler = make_optimizer(model, EPOCHS)
    history = new_history()
    best_loss, best_epoch, best_state, stale_epochs = float("inf"), 0, None, 0
    print(f"\nfold {fold_number}/{FOLDS}")

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_accuracy = train_epoch(
            model, training_loader, optimizer, loss_function, mean, std
        )
        valid_loss, valid_accuracy, valid_probabilities = evaluate(
            model, fold_loader, loss_function, mean, std
        )
        scheduler.step()
        history["train_loss"].append(train_loss)
        history["validation_loss"].append(valid_loss)
        history["train_accuracy"].append(train_accuracy)
        history["validation_accuracy"].append(valid_accuracy)

        improved = valid_loss < best_loss
        if improved:
            best_loss, best_epoch, stale_epochs = valid_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
            out_of_fold[fold_indices] = valid_probabilities
        else:
            stale_epochs += 1

        if improved or epoch % LOG_EVERY == 0:
            print(
                f"epoch {epoch:03} | train loss {train_loss:.4f}, acc {train_accuracy:.4f} | "
                f"val loss {valid_loss:.4f}, acc {valid_accuracy:.4f} | "
                f"lr {optimizer.param_groups[0]['lr']:.2e} | {time.time() - start:.0f}s"
                + ("  *best" if improved else "")
            )
        if stale_epochs >= EARLY_STOPPING:
            break

    model.load_state_dict(best_state)
    torch.save(
        {"model_state": best_state, "mean": mean.cpu(), "std": std.cpu(),
         "best_epoch": best_epoch, "fold_indices": fold_indices,
         "mel_bins": MEL_BINS, "fft_size": FFT_SIZE, "activation": ACTIVATION},
        OUTPUT_DIR / f"fold_model_{fold_number}.pt",
    )
    test_predictions["plain"].append(predict(model, test_features, mean, std))
    test_predictions["tta"].append(predict_tta(model, test_features, mean, std))
    test_predictions["tta_adabn"].append(predict_tta(
        adapt_batchnorm(model, test_features, mean, std), test_features, mean, std
    ))
    fold_histories.append(history)
    best_epochs.append(best_epoch)
    print(f"fold {fold_number}: best val loss {best_loss:.4f} at epoch {best_epoch}, "
          f"fold acc {history['validation_accuracy'][best_epoch - 1]:.4f} | "
          f"test mask fraction plain {np.mean(test_predictions['plain'][-1] >= 0.5):.3f}, "
          f"TTA+AdaBN {np.mean(test_predictions['tta_adabn'][-1] >= 0.5):.3f}")

print(f"\nbest epochs per fold: {best_epochs}")
print(f"out-of-fold accuracy on all {len(all_labels)} labelled clips: "
      f"{accuracy(out_of_fold, all_labels):.4f}  (seen speakers; expect test to be lower)")
print("5-fold ensemble, predicted mask fraction on test:")
for variant, values in test_predictions.items():
    print(f"  {variant:<10} {np.mean(np.mean(values, axis=0) >= 0.5):.3f}")

plot_histories(
    fold_histories,
    (("train", "train (augmented)", TRAIN_COLOR),
     ("validation", "validation fold", VALIDATION_COLOR)),
    f"5-fold cross-validation on all {len(all_labels)} labelled clips",
    CV_PLOT,
    marker_epoch=int(np.median(best_epochs)),
    marker_label=f"median best epoch ({int(np.median(best_epochs))})",
)


# %% [markdown]
# ## Write the submission
#
# The 5 models' probabilities are averaged for each inference variant. The variant named in `SUBMISSION_VARIANT` goes into `submission4.csv`. The summary below shows how far the others would differ, to help choose the next submission. All variants' probabilities are saved for later use.


# %%
# ------------------------------------------------------------
# average the 5 models and write the chosen variant to submission4.csv
# ------------------------------------------------------------
prior = all_labels.mean().item()
probabilities = {variant: np.mean(values, axis=0) for variant, values in test_predictions.items()}
prior_threshold = float(np.quantile(probabilities["tta_adabn"], 1.0 - prior))
variants = {
    "plain": (probabilities["plain"], 0.5),
    "tta": (probabilities["tta"], 0.5),
    "tta_adabn": (probabilities["tta_adabn"], 0.5),
    "tta_adabn_prior": (probabilities["tta_adabn"], prior_threshold),
}
assert SUBMISSION_VARIANT in variants, f"unknown SUBMISSION_VARIANT {SUBMISSION_VARIANT!r}"
predictions = {name: (values >= threshold).astype(int) for name, (values, threshold) in variants.items()}

chosen = predictions[SUBMISSION_VARIANT]
with SUBMISSION_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(("name", "label"))
    writer.writerows(zip(test_names, chosen))
np.savez(TEST_PROBABILITIES, names=np.asarray(test_names), prior_threshold=prior_threshold,
         **probabilities)

print(f"saved {SUBMISSION_FILE.name} using variant '{SUBMISSION_VARIANT}'")
print(f"labelled mask fraction (train+val): {prior:.3f}\n")
print(f"{'variant':<17} threshold | mask fraction | labels differing from submission")
for name, (values, threshold) in variants.items():
    marker = "  <- submitted" if name == SUBMISSION_VARIANT else ""
    print(f"{name:<17} {threshold:9.3f} | {predictions[name].mean():13.3f} | "
          f"{int((predictions[name] != chosen).sum()):5d}{marker}")
