# Script version of mask_detection_random_sincnets.ipynb (try 13).
# Writes submission17.csv (random-SincNet ensemble alone) and submission18.csv (5-member
# ensemble), both with AdaBN.
#
# Every "# %%" line starts one notebook cell, in the notebook's order; "# %% [markdown]"
# cells hold the notebook's markdown text as comments. The only addition is the block
# right below.
#
# Run it from the repository root, or from any folder inside it (the code finds the
# root by looking for train.txt):
#     python scripts/try13_mask_detection_random_sincnets.py
# Set the environment variable RANDOM_SINCNET_QUICK_TEST=1 for a few-minute smoke test on a
# small subset; it writes only to mask_model_output/random_sincnet_quicktest/.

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
# # Surgical mask detection: try 13, random search over SincNets with attention
#
# | submission | method | public test |
# |---|---|---|
# | 9 | 5-fold SincNet (member C), SWA + mixup | 0.814 |
# | 13 | 5-fold SincNet + SE + attentive pooling (member D) | 0.813 |
# | 14 | members A + B + C + D, 1/4 each | 0.830 |
# | 16 | submission 14 with AdaBN | **0.836** |
#
# The best results so far came from averaging models that make *different* mistakes. Try 13 makes many different models on purpose: it samples **30 random SincNet architectures and training settings**, trains each one, and averages the best of them.
#
# **Every model is a SincNet with convolutions and attention.** A learnable sinc filterbank reads the raw waveform, residual 1D convolution blocks (optionally with squeeze-and-excitation channel attention) turn it into a sequence of 62 or 125 time steps, then 0–3 transformer encoder layers let every time step attend to every other, and an attention-based pooling (or plain statistics pooling after a transformer) summarises the clip. Every model has at least one attention mechanism over time.
#
# **What is randomised** (see `sample_config`): the sinc layer (number of filters, filter length, minimum band width), the convolution blocks (number, widths, kernel sizes, squeeze-and-excitation), the time resolution, the transformer (layers, width, heads, feed-forward size, dropout), the pooling, the classifier head (width, dropout), the optimiser (learning rate, weight decay), mixup strength, and the augmentation strengths.
#
# **How each model is trained: early stopping, then SWA.** Augmentation and mixup as in tries 7b–11, in two phases:
# 1. **Early stopping.** After a short warmup the model trains at its peak learning rate; whenever its held-out loss has not improved for 5 epochs the learning rate is halved, and after 15 epochs without improvement this phase ends (at most 120 epochs). So every model trains exactly as long as it keeps improving.
# 2. **SWA.** Training restarts from the epoch with the lowest held-out loss and runs 15 more epochs at a constant learning rate of 20% of the model's peak (as try 7b's averaging phase). The weights of those 15 epochs are averaged and the BatchNorm statistics recomputed on the clean training clips.
#
# Both the best epoch and the SWA average are saved; the ensemble uses the SWA average (`ENSEMBLE_VARIANT`). The best epoch is chosen on the held-out clips, so its held-out score is slightly optimistic; the SWA average is not chosen on them (only its starting point is). A model whose held-out loss is still above 0.55 at epoch 40 is dropped (the try 7b SincNet was at 0.42–0.46 by then).
#
# **Folds.** The same 5 folds as tries 4–11. Model *k* trains on all folds except fold *k* mod 5 and is scored on that fold's 1800 clips, so every fold gets 6 models. Each model's held-out log loss is compared with member C's on the *same* clips, which removes the "some folds are easier" effect.
#
# **Selecting the ensemble.** Per fold, the 3 models with the lowest held-out log loss are kept. Averaging them gives, for every labelled clip, a prediction from models that never trained on it: an out-of-fold prediction for the random ensemble (called R) that can be compared and combined with members A–D. The selection uses the same held-out clips, so R's out-of-fold score is slightly optimistic; the notebook also reports the average of *all* finished models, which involves no selection.
#
# **Submissions** (both use AdaBN, as submission 16):
# * `submission17.csv`: R alone;
# * `submission18.csv`: members A, B, C, D and R, 1/5 each.
#
# **Running it.** About 1–1.5 hours per model on a GTX 1650. Each model's results are saved as soon as it finishes, and a restarted run skips the models already done, so the notebook can be stopped and resumed. The final cells work with however many models have finished, so they can also be run on a partial search.


# %%
"""Try 13: random search over SincNet + convolution + attention architectures, and their ensemble."""

import copy
import csv
import json
import os
import time
import wave
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, update_bn
from torch.utils.data import DataLoader, TensorDataset


# %% [markdown]
# ## Settings and paths


# %%
# ------------------------------------------------------------
# paths and settings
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

# A quick end-to-end check on a small subset (a few minutes): set the environment variable
# RANDOM_SINCNET_QUICK_TEST=1. It writes only to a separate folder and no submission.
QUICK_TEST = os.environ.get("RANDOM_SINCNET_QUICK_TEST") == "1"
TRIAL_DIR = OUTPUT_DIR / ("random_sincnet_quicktest" if QUICK_TEST else "random_sincnet")
ALONE_SUBMISSION_FILE = (TRIAL_DIR if QUICK_TEST else ROOT_DIR) / "submission17.csv"
ENSEMBLE_SUBMISSION_FILE = (TRIAL_DIR if QUICK_TEST else ROOT_DIR) / "submission18.csv"
TRIALS_TABLE = TRIAL_DIR / "trials.csv"
SEARCH_PLOT = (TRIAL_DIR if QUICK_TEST else OUTPUT_DIR) / "random_sincnet_search.png"
ENSEMBLE_PROBABILITIES = OUTPUT_DIR / "random_sincnet_probabilities.npz"

# inputs from earlier tries (must exist)
TRY5_FOLD_MODEL = OUTPUT_DIR / "transformer_fold_model_1.pt"                    # fold check
CNN_SWA_PROBABILITIES = OUTPUT_DIR / "cnn_swa_probabilities.npz"                # member A
TRANSFORMER_SWA_PROBABILITIES = OUTPUT_DIR / "transformer_swa_probabilities.npz"  # member B
SINCNET_LONG_PROBABILITIES = OUTPUT_DIR / "sincnet_long_probabilities.npz"      # member C
SINCNET_ATTENTION_PROBABILITIES = OUTPUT_DIR / "sincnet_attention_probabilities.npz"  # D

# search
TRIALS = 30                  # random models to train
SEARCH_SEED = 2026           # config of trial k is drawn from a generator seeded SEARCH_SEED + k
MODELS_PER_FOLD = 3          # ensemble: the best models of each fold (held-out log loss)

# training (the same for every model; the randomised settings are in sample_config)
SAMPLE_RATE = 16_000
SAMPLES = SAMPLE_RATE        # every clip is cut / padded to 1 s
FOLDS = 5
BATCH_SIZE = 64
EPOCHS = 120                 # maximum; early stopping usually ends a model sooner
PATIENCE = 15                # early stopping: epochs without a lower held-out loss
LR_PATIENCE = 5              # halve the learning rate after this many epochs without one
LR_FACTOR = 0.5
MIN_LEARNING_RATE = 1e-5
SWA_EPOCHS = 15              # after early stopping: epochs averaged, starting from the best epoch
SWA_LR_FRACTION = 0.2        # constant learning rate during averaging = 0.2 x the model's peak
ENSEMBLE_VARIANT = "swa"     # which weights each model contributes: "swa" | "best_epoch"
PRUNE_EPOCH = 40             # stop a model whose best validation loss by this epoch ...
PRUNE_LOSS = 0.55            # ... is still above this (try 7b: 0.42-0.46 at epoch 40)
LOG_EVERY = 10
SEED = 42                    # folds; must stay 42 (same folds as tries 4-11)

MAX_SHIFT = 1280             # time shift in training, samples (80 ms)
UPSAMPLE = 4                 # band-limited oversampling before resampling

# test-time augmentation views: (speed, shift in samples), as tries 7b-11
TTA_VIEWS = [
    (1.00, 0),
    (1.00, -640), (1.00, 640),
    (0.95, 0), (1.05, 0),
    (0.97, 0), (1.03, 0),
]

if QUICK_TEST:               # tiny run: 3 models, 4 epochs, 600 labelled + 300 test clips
    TRIALS, EPOCHS, SWA_EPOCHS, PRUNE_EPOCH, LOG_EVERY = 3, 4, 2, 10_000, 1

SELECTED_COLOR = "#257de0"
OTHER_COLOR = "#9a9a9a"
REFERENCE_COLOR = "#f47230"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(DEVICE, "| quick test" if QUICK_TEST else "")


# %% [markdown]
# ## The search space
#
# `sample_config(trial)` draws one model. The generator is seeded with the trial number, so trial *k* always gets the same configuration, including after a restart.
#
# | part | randomised setting | values |
# |---|---|---|
# | sinc layer | filters | 64, 80, 96 |
# | | filter length (taps) | 129, 191, 251, 321, 401 (8–25 ms) |
# | | minimum band width | 25, 50, 100 Hz |
# | convolutions | residual blocks | 3, 4, 5 |
# | | width of the first / last block | 48, 64, 80 / 128, 192, 256 (geometric in between) |
# | | kernel size, first two blocks / later blocks | 3, 5, 7 / 3, 5 |
# | | squeeze-and-excitation | on (60%) / off; reduction 4 or 8 |
# | time resolution | steps after the convolutions | 62 (16 ms each) or 125 (8 ms each) |
# | attention over time | transformer encoder layers | 0 (15%), 1 (30%), 2 (35%), 3 (20%) |
# | | width / heads / feed-forward | 128, 192, 256 / 2, 4, 8 / 2× or 4× width |
# | | attention dropout | 0.1, 0.2 |
# | pooling | how the sequence becomes one vector | attentive statistics, attention pooling, or (only after a transformer) plain mean + std |
# | head | hidden units / dropout | 64, 128, 256 / 0.2–0.5 |
# | optimiser | peak learning rate | 4e-4 to 2e-3 (log-uniform) |
# | | weight decay | 1e-4 to 5e-3 (log-uniform) |
# | mixup | Beta(α, α) | α = 0.2 to 0.6 |
# | augmentation | speed range | ±8%, ±12%, ±15% |
# | | tilt / EQ strength | tilt 0.5–1.5, EQ 0.2–0.4 |
# | | frequency mask / time mask | up to 5–13% of the mel axis / 50–150 ms |
#
# Fixed for every model: batch size 64, at most 120 epochs with early stopping (patience 15) and the learning rate halved after 5 epochs without improvement, then 15 SWA epochs from the best epoch at 0.2× the peak learning rate, AdamW, the class-weighted BCE loss, the time shift (±80 ms), the TTA views. Transformers get a 5-epoch warmup and gradient clipping at 1.0 (as try 9); models without one get 3 epochs and 5.0 (as try 7b).


# %%
# ------------------------------------------------------------
# random configuration of one model
# ------------------------------------------------------------
# Max-pooling after each block, chosen so the sequence ends at 62 or 125 steps.
# The sinc layer's 16000 samples are first max-pooled by 4 -> 4000.
POOL_PLANS = {
    62: {3: [4, 4, 4], 4: [4, 4, 2, 2], 5: [4, 2, 2, 2, 2]},       # 4000 / 64 -> 62
    125: {3: [4, 4, 2], 4: [4, 2, 2, 2], 5: [2, 2, 2, 2, 2]},      # 4000 / 32 -> 125
}


def sample_config(trial):
    """Draw one model + training configuration; the same trial number gives the same draw."""
    rng = np.random.default_rng(SEARCH_SEED + trial)

    def pick(options, p=None):
        return options[int(rng.choice(len(options), p=p))]

    def log_uniform(low, high):
        return float(10 ** rng.uniform(np.log10(low), np.log10(high)))

    blocks = pick([3, 4, 5])
    steps = pick([62, 125])
    first_width, last_width = pick([48, 64, 80]), pick([128, 192, 256])
    # widths grow geometrically from the first to the last block, in multiples of 16
    widths = [int(round(w / 16) * 16) for w in np.geomspace(first_width, last_width, blocks)]
    early_kernel, late_kernel = pick([3, 5, 7]), pick([3, 5])
    layers = pick([0, 1, 2, 3], p=[0.15, 0.30, 0.35, 0.20])
    # without a transformer, the pooling itself must attend over time
    pooling = pick(["attentive_stats", "attention"] if layers == 0
                   else ["stats", "attentive_stats", "attention"])
    model_dim = pick([128, 192, 256])

    return {
        "trial": trial,
        "fold": trial % FOLDS,                        # held-out fold (0-based)
        "seed": SEARCH_SEED * 100 + trial,            # weight initialisation and batch order
        # sinc front-end
        "sinc_filters": pick([64, 80, 96]),
        "sinc_kernel": pick([129, 191, 251, 321, 401]),
        "sinc_min_band_hz": pick([25, 50, 100]),
        # convolution blocks
        "widths": widths,
        "kernels": [early_kernel if i < 2 else late_kernel for i in range(blocks)],
        "pools": POOL_PLANS[steps][blocks],
        "steps": steps,
        "squeeze_excitation": bool(rng.random() < 0.6),
        "se_reduction": pick([4, 8]),
        # attention over time
        "transformer_layers": layers,
        "model_dim": model_dim,
        "heads": pick([2, 4, 8]),
        "feedforward_multiplier": pick([2, 4]),
        "attention_dropout": pick([0.1, 0.2]),
        "pooling": pooling,
        # head
        "head_hidden": pick([64, 128, 256]),
        "dropout": float(rng.uniform(0.2, 0.5)),
        # optimisation
        "learning_rate": log_uniform(4e-4, 2e-3),
        "weight_decay": log_uniform(1e-4, 5e-3),
        "warmup_epochs": 5 if layers > 0 else 3,
        "grad_clip": 1.0 if layers > 0 else 5.0,
        "mixup_alpha": float(rng.uniform(0.2, 0.6)),
        # augmentation
        "speed_range": pick([0.08, 0.12, 0.15]),
        "tilt_range": float(rng.uniform(0.5, 1.5)),
        "eq_amplitude": pick([0.2, 0.3, 0.4]),
        "freq_mask_fraction": pick([0.05, 0.09, 0.13]),
        "time_mask_samples": pick([800, 1600, 2400]),
    } | (LARGEST_SETTINGS if QUICK_TEST and trial == 0 else {})


# the quick test's first model is the largest possible one, to check it fits in GPU memory
LARGEST_SETTINGS = {
    "sinc_filters": 96, "sinc_kernel": 401, "widths": [80, 112, 144, 192, 256],
    "kernels": [7, 7, 5, 5, 5], "pools": POOL_PLANS[125][5], "steps": 125,
    "squeeze_excitation": True, "transformer_layers": 3, "model_dim": 256, "heads": 8,
    "feedforward_multiplier": 4, "pooling": "attentive_stats", "head_hidden": 256,
    "warmup_epochs": 5, "grad_clip": 1.0,
}


def describe(config):
    """One-line summary of an architecture."""
    attention = (f"{config['transformer_layers']}x transformer d{config['model_dim']}"
                 f"/h{config['heads']}" if config["transformer_layers"] else "no transformer")
    return (f"sinc {config['sinc_filters']}x{config['sinc_kernel']} | "
            f"conv {'-'.join(map(str, config['widths']))} k{config['kernels'][0]}/"
            f"{config['kernels'][-1]}{' +SE' if config['squeeze_excitation'] else ''} | "
            f"{config['steps']} steps | {attention} | {config['pooling']} | "
            f"lr {config['learning_rate']:.1e} wd {config['weight_decay']:.1e} "
            f"mixup {config['mixup_alpha']:.2f}")


for trial in range(min(TRIALS, 5)):
    print(f"trial {trial}: {describe(sample_config(trial))}")


# %% [markdown]
# ## Reading audio
#
# The same reader as every earlier try: 16-bit PCM, mono, cut or zero-padded to 1 s.


# %%
# ------------------------------------------------------------
# read manifests and audio
# ------------------------------------------------------------
def read_manifest(path, has_labels):
    """File names (and 0/1 labels) from a manifest such as train.txt."""
    names, labels = [], []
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
                        continue                      # header line
                    raise ValueError(f"Invalid label row in {path}: {row}") from None
                if label not in (0, 1):
                    raise ValueError(f"Expected label 0 or 1, got {label}")
                labels.append(label)
            names.append(name)
    if not names:
        raise ValueError(f"No files listed in {path}")
    return names, np.asarray(labels, dtype=np.int64) if has_labels else None


def load_audio(path):
    """One clip as float32 in [-1, 1), mono, 16 kHz, exactly 1 s."""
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
    if sample_rate != SAMPLE_RATE:                    # linear resampling (not needed here)
        old_times = np.arange(audio.size) / sample_rate
        new_size = round(audio.size * SAMPLE_RATE / sample_rate)
        new_times = np.arange(new_size) / SAMPLE_RATE
        audio = np.interp(new_times, old_times, audio).astype(np.float32)
    if audio.size > SAMPLES:
        audio = audio[:SAMPLES]
    elif audio.size < SAMPLES:
        audio = np.pad(audio, (0, SAMPLES - audio.size))
    return audio.astype(np.float32)


def make_folds(labels):
    """5 stratified folds, identical to tries 4-11 (seed 42)."""
    rng = np.random.default_rng(SEED)
    folds = [[] for _ in range(FOLDS)]
    for label in (0, 1):
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        for position, index in enumerate(indices):
            folds[position % FOLDS].append(index)
    return [np.asarray(sorted(fold), dtype=np.int64) for fold in folds]


# %% [markdown]
# ## Building blocks
#
# * `SincConv`: the learnable band-pass filterbank of tries 6–11 (only the two cutoffs of each filter are learned; the convolution is done by FFT). Its number of filters, filter length and minimum band width now come from the configuration.
# * `ResidualBlock1d`: two 1D convolutions with BatchNorm and LeakyReLU, a skip connection, optional squeeze-and-excitation (channel attention), then max pooling.
# * `AttentiveStatsPooling` (try 11) gives a weight to every channel at every time step and returns the weighted mean and standard deviation; `AttentionPooling` (try 9) gives one weight per time step and returns the weighted mean; `StatsPooling` (try 7b) is the plain mean and standard deviation.
# * `RandomSincNet` puts them together: sinc → max pool 4 → BatchNorm → convolution blocks → (1×1 projection + learned position embedding + transformer encoder) → pooling → head.


# %%
# ------------------------------------------------------------
# model parts (all written from scratch; nothing pretrained)
# ------------------------------------------------------------
def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


class SincConv(nn.Module):
    """Band-pass filterbank whose only learned parameters are each filter's cutoffs."""

    def __init__(self, filters, kernel_size, min_low_hz=30, min_band_hz=50):
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size must be odd"
        self.kernel_size = kernel_size
        self.min_low_hz = min_low_hz
        self.min_band_hz = min_band_hz
        # initial bands: mel-spaced and adjacent, from min_low_hz up to Nyquist
        top = SAMPLE_RATE / 2 - (min_low_hz + min_band_hz)
        edges = mel_to_hz(np.linspace(hz_to_mel(min_low_hz), hz_to_mel(top), filters + 1))
        # cutoffs stored in kHz, so Adam's step size (~ the learning rate) moves them by Hz
        self.low_khz = nn.Parameter(torch.tensor(edges[:-1] / 1000, dtype=torch.float32).view(-1, 1))
        self.band_khz = nn.Parameter(torch.tensor(np.diff(edges) / 1000, dtype=torch.float32).view(-1, 1))
        half = (kernel_size - 1) // 2
        time = torch.arange(-half, 0, dtype=torch.float32).view(1, -1) / SAMPLE_RATE
        window = torch.hamming_window(kernel_size, periodic=False)[:half].view(1, -1)
        self.register_buffer("angular_time", 2 * np.pi * time)    # 2*pi*t, left half only
        self.register_buffer("window", window)

    def cutoffs(self):
        """Low and high cutoff of every filter, in Hz, shape (filters, 1)."""
        low = self.min_low_hz + 1000 * self.low_khz.abs()
        high = torch.clamp(low + self.min_band_hz + 1000 * self.band_khz.abs(),
                           self.min_low_hz, SAMPLE_RATE / 2)
        return low, high

    def kernels(self):
        low, high = self.cutoffs()
        band = high - low
        # difference of two windowed sinc low-pass filters; symmetric, so build the left half
        left = (torch.sin(high * self.angular_time) - torch.sin(low * self.angular_time)) \
            / (self.angular_time / 2) * self.window
        kernels = torch.cat((left, 2 * band, left.flip(1)), dim=1) / (2 * band)   # peak 1
        return kernels.unsqueeze(1)                                # (filters, 1, taps)

    def forward(self, audio):                                      # (batch, 1, samples)
        # same as F.conv1d(audio, kernels, padding=taps // 2), computed by FFT (much faster)
        samples = audio.shape[-1]
        size = 1 << (samples + self.kernel_size - 2).bit_length()
        spectrum = torch.fft.rfft(audio, n=size)
        response = torch.fft.rfft(self.kernels(), n=size)
        filtered = torch.fft.irfft(spectrum * response.transpose(0, 1), n=size)
        half = self.kernel_size // 2
        return filtered[..., half : half + samples]                # (batch, filters, samples)


class SqueezeExcitation(nn.Module):
    """Channel attention: rescale every channel by a weight computed from the whole clip."""

    def __init__(self, channels, reduction):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(channels, max(channels // reduction, 8)), nn.ReLU(inplace=True),
            nn.Linear(max(channels // reduction, 8), channels), nn.Sigmoid(),
        )

    def forward(self, features):                                   # (batch, channels, steps)
        return features * self.gate(features.mean(dim=2)).unsqueeze(2)


class ResidualBlock1d(nn.Module):
    """conv-BN-LeakyReLU-conv-BN (+ optional SE) + skip, LeakyReLU, max pool."""

    def __init__(self, input_channels, output_channels, kernel_size, pool, se_reduction=None):
        super().__init__()
        padding = kernel_size // 2
        self.convolutions = nn.Sequential(
            nn.Conv1d(input_channels, output_channels, kernel_size, padding=padding, bias=False),
            nn.BatchNorm1d(output_channels),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv1d(output_channels, output_channels, kernel_size, padding=padding, bias=False),
            nn.BatchNorm1d(output_channels),
        )
        self.skip = nn.Identity() if input_channels == output_channels else nn.Sequential(
            nn.Conv1d(input_channels, output_channels, 1, bias=False),
            nn.BatchNorm1d(output_channels),
        )
        self.excitation = (SqueezeExcitation(output_channels, se_reduction)
                           if se_reduction else nn.Identity())
        self.activation = nn.LeakyReLU(0.01, inplace=True)
        self.pool = nn.MaxPool1d(pool)

    def forward(self, inputs):
        features = self.excitation(self.convolutions(inputs)) + self.skip(inputs)
        return self.pool(self.activation(features))


class StatsPooling(nn.Module):
    """Plain mean and standard deviation of each channel over time (try 7b)."""

    def forward(self, features):                                   # (batch, channels, steps)
        return torch.cat((features.mean(dim=2), features.std(dim=2).clamp_min(1e-5)), dim=1)


class AttentiveStatsPooling(nn.Module):
    """Weighted mean and std over time, with a learned weight per channel and step (try 11)."""

    def __init__(self, channels, hidden=128):
        super().__init__()
        self.score = nn.Sequential(
            nn.Conv1d(3 * channels, hidden, 1), nn.Tanh(), nn.Conv1d(hidden, channels, 1),
        )

    def forward(self, features):
        steps = features.shape[2]
        mean = features.mean(dim=2, keepdim=True)
        std = features.std(dim=2, keepdim=True).clamp_min(1e-5)
        # every step sees the clip's global mean and std as context
        context = torch.cat((features, mean.expand(-1, -1, steps), std.expand(-1, -1, steps)), dim=1)
        weights = torch.softmax(self.score(context), dim=2)        # sums to 1 over time
        weighted_mean = (weights * features).sum(dim=2)
        weighted_var = (weights * features ** 2).sum(dim=2) - weighted_mean ** 2
        return torch.cat((weighted_mean, weighted_var.clamp_min(1e-5).sqrt()), dim=1)


class AttentionPooling(nn.Module):
    """One learned weight per time step; returns the weighted mean (try 9)."""

    def __init__(self, channels, hidden=64):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(channels, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, features):                                   # (batch, channels, steps)
        tokens = features.transpose(1, 2)                          # (batch, steps, channels)
        weights = torch.softmax(self.score(tokens), dim=1)         # (batch, steps, 1)
        return (weights * tokens).sum(dim=1)


class RandomSincNet(nn.Module):
    """SincNet front-end + residual convolutions + optional transformer + attention pooling."""

    def __init__(self, config):
        super().__init__()
        filters = config["sinc_filters"]
        self.sinc = SincConv(filters, config["sinc_kernel"], min_band_hz=config["sinc_min_band_hz"])
        self.after_sinc = nn.Sequential(
            nn.MaxPool1d(4), nn.BatchNorm1d(filters), nn.LeakyReLU(0.01, inplace=True),
        )
        se_reduction = config["se_reduction"] if config["squeeze_excitation"] else None
        blocks, channels = [], filters
        for width, kernel, pool in zip(config["widths"], config["kernels"], config["pools"]):
            blocks.append(ResidualBlock1d(channels, width, kernel, pool, se_reduction))
            channels = width
        self.blocks = nn.Sequential(*blocks)

        steps = SAMPLES // 4
        for pool in config["pools"]:
            steps //= pool                                         # MaxPool1d rounds down
        self.transformer = None
        if config["transformer_layers"] > 0:
            dim = config["model_dim"]
            self.projection = nn.Conv1d(channels, dim, 1)          # channels -> model width
            self.position = nn.Parameter(torch.zeros(1, steps, dim))
            nn.init.normal_(self.position, std=0.02)
            layer = nn.TransformerEncoderLayer(
                dim, config["heads"], dim_feedforward=dim * config["feedforward_multiplier"],
                dropout=config["attention_dropout"], activation="gelu",
                batch_first=True, norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(
                layer, config["transformer_layers"], enable_nested_tensor=False)
            self.final_norm = nn.LayerNorm(dim)
            channels = dim

        pooling = config["pooling"]
        if pooling == "stats":
            self.pooling, pooled = StatsPooling(), 2 * channels
        elif pooling == "attentive_stats":
            self.pooling, pooled = AttentiveStatsPooling(channels), 2 * channels
        else:
            self.pooling, pooled = AttentionPooling(channels), channels
        hidden, dropout = config["head_hidden"], config["dropout"]
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(pooled, hidden), nn.LeakyReLU(0.01, inplace=True),
            nn.Dropout(dropout), nn.Linear(hidden, 1),
        )

    def forward(self, audio):                                      # (batch, samples)
        if audio.dim() == 2:
            audio = audio.unsqueeze(1)
        features = self.blocks(self.after_sinc(self.sinc(audio)))  # (batch, channels, steps)
        if self.transformer is not None:
            tokens = self.projection(features).transpose(1, 2) + self.position
            tokens = self.final_norm(self.transformer(tokens))     # (batch, steps, dim)
            features = tokens.transpose(1, 2)
        return self.head(self.pooling(features)).squeeze(1)        # one logit per clip


for trial in range(min(TRIALS, 5)):
    model = RandomSincNet(sample_config(trial))
    print(f"trial {trial}: {sum(p.numel() for p in model.parameters()):,} parameters")


# %% [markdown]
# ## Waveform augmentation
#
# The augmentation of tries 6–11, with its strengths taken from the model's configuration. One pass per batch, on the GPU:
# 1. FFT of the clip; multiply by a random tilt/EQ curve over the mel axis (a different microphone or channel) and zero one random frequency band.
# 2. Inverse FFT at 4× the length (band-limited upsampling).
# 3. Read the upsampled signal at new positions: a speed change (tempo and pitch together, like a different speaker) and a time shift.
# 4. Normalise loudness again and silence one random time span.
#
# The same function with a fixed speed and shift and nothing else gives the TTA views.


# %%
# ------------------------------------------------------------
# waveform augmentation
# ------------------------------------------------------------
def normalize_loudness(audio):
    """Remove DC and scale every clip to unit RMS. audio: (batch, samples)."""
    audio = audio - audio.mean(dim=1, keepdim=True)
    return audio / audio.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-4)


def mel_position(bins, device):
    """Position of each rFFT bin on the mel axis, from -0.5 (0 Hz) to 0.5 (Nyquist)."""
    frequencies = torch.linspace(0, SAMPLE_RATE / 2, bins, device=device)
    mel = 2595.0 * torch.log10(1.0 + frequencies / 700.0)
    return (mel / mel[-1] - 0.5).view(1, -1)


def random_eq(batch_size, position, tilt_range, eq_amplitude):
    """Random straight tilt + smooth 3-cosine EQ curve, in natural-log power units."""
    device = position.device
    tilt = torch.empty(batch_size, 1, device=device).uniform_(-tilt_range, tilt_range)
    gain = tilt * position
    for k in (1, 2, 3):
        amplitude = torch.empty(batch_size, 1, device=device).uniform_(-eq_amplitude, eq_amplitude) / k
        phase = torch.rand(batch_size, 1, device=device) * 2 * np.pi
        gain = gain + amplitude * torch.cos(np.pi * k * (position + 0.5) + phase)
    return gain


def frequency_mask(batch_size, position, fraction):
    """Zero one random band of up to `fraction` of the mel axis, per clip."""
    width = torch.rand(batch_size, 1, device=position.device) * fraction
    start = torch.rand(batch_size, 1, device=position.device) * (1 - width) - 0.5
    return ~((position >= start) & (position < start + width))


def time_mask(audio, max_samples):
    """Silence one random span of up to `max_samples`, per clip."""
    batch_size, samples = audio.shape
    positions = torch.arange(samples, device=audio.device).view(1, -1)
    width = torch.randint(0, max_samples + 1, (batch_size, 1), device=audio.device)
    start = (torch.rand(batch_size, 1, device=audio.device) * (samples - width + 1)).floor()
    return audio.masked_fill((positions >= start) & (positions < start + width), 0.0)


def transform_waveforms(audio, speed, shift, config=None):
    """Speed change + time shift; with a config, also random EQ and masks (training).

    audio: (batch, samples). speed / shift: a fixed value, or a tensor with one value per clip.
    """
    batch_size, samples = audio.shape
    device = audio.device
    speed = torch.as_tensor(speed, dtype=torch.float32, device=device).view(-1).expand(batch_size).view(-1, 1)
    shift = torch.as_tensor(shift, dtype=torch.float32, device=device).view(-1).expand(batch_size).view(-1, 1)

    spectrum = torch.fft.rfft(audio, dim=1)
    if config is not None:
        position = mel_position(spectrum.shape[1], device)
        spectrum = spectrum * torch.exp(
            random_eq(batch_size, position, config["tilt_range"], config["eq_amplitude"]) / 2)
        spectrum = spectrum * frequency_mask(batch_size, position, config["freq_mask_fraction"])
    long_length = samples * UPSAMPLE
    upsampled = torch.fft.irfft(spectrum, n=long_length, dim=1) * UPSAMPLE

    # read the upsampled clip at new positions (linear interpolation); outside = silence
    time = torch.arange(samples, device=device, dtype=torch.float32).view(1, -1)
    center = (samples - 1) / 2
    source = (center + (time - center - shift) * speed) * UPSAMPLE
    valid = (source >= 0) & (source <= long_length - 1)
    lower = source.floor().clamp(0, long_length - 2)
    fraction = source - lower
    lower = lower.long()
    resampled = (upsampled.gather(1, lower) * (1 - fraction)
                 + upsampled.gather(1, lower + 1) * fraction) * valid

    resampled = normalize_loudness(resampled)
    return time_mask(resampled, config["time_mask_samples"]) if config is not None else resampled


def augment_batch(audio, config):
    """Full training augmentation with the model's own strengths."""
    batch_size = audio.shape[0]
    speed = torch.empty(batch_size, device=audio.device).uniform_(
        1 - config["speed_range"], 1 + config["speed_range"])
    shift = torch.randint(-MAX_SHIFT, MAX_SHIFT + 1, (batch_size,), device=audio.device)
    return transform_waveforms(audio, speed, shift, config)


# %% [markdown]
# ## Training, evaluation, inference
#
# The loop of tries 7b–11: augmentation, then mixup (every clip blended with a random partner, the labels blended with the same weight), class-weighted BCE, AdamW without weight decay on biases, norms, the sinc cutoffs and the position embedding. The learning rate warms up linearly, stays at the peak, and is halved by `ReduceLROnPlateau` whenever the held-out loss stops improving; early stopping and the SWA phase are in the search loop below. `adapt_batchnorm` (AdaBN) re-estimates them on the test audio instead, as in submission 16.


# %%
# ------------------------------------------------------------
# training, evaluation and inference
# ------------------------------------------------------------
def mixup(audio, labels, alpha):
    """Blend every clip with a random partner from the batch; blend the labels the same way."""
    weight = torch.distributions.Beta(alpha, alpha).sample((audio.shape[0], 1)).to(audio.device)
    partner = torch.randperm(audio.shape[0], device=audio.device)
    mixed = normalize_loudness(weight * audio + (1 - weight) * audio[partner])
    targets = weight[:, 0] * labels + (1 - weight[:, 0]) * labels[partner]
    return mixed, targets


def train_epoch(model, loader, optimizer, loss_function, config):
    """One epoch with augmentation + mixup. Accuracy counts the dominant clip's label."""
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for audio, labels in loader:
        audio, targets = mixup(augment_batch(audio.to(DEVICE), config), labels.to(DEVICE),
                               config["mixup_alpha"])
        optimizer.zero_grad(set_to_none=True)
        logits = model(audio)
        loss = loss_function(logits, targets)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
        optimizer.step()
        total_loss += loss.item() * targets.size(0)
        correct += ((logits >= 0) == (targets >= 0.5)).sum().item()
        total += targets.size(0)
    return total_loss / total, correct / total


def evaluate(model, loader, loss_function):
    """Loss and accuracy on clean (not augmented) clips."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for audio, labels in loader:
            audio, labels = audio.to(DEVICE), labels.to(DEVICE)
            logits = model(audio)
            total_loss += loss_function(logits, labels).item() * labels.size(0)
            correct += ((logits >= 0) == labels.bool()).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def predict(model, audio, view=(1.0, 0)):
    """P(mask) for every clip, for one TTA view (speed, shift)."""
    model.eval()
    predictions = []
    with torch.no_grad():
        for (batch,) in DataLoader(TensorDataset(audio), batch_size=BATCH_SIZE, shuffle=False):
            batch = batch.to(DEVICE)
            if tuple(view) != (1.0, 0):
                batch = transform_waveforms(batch, *view)
            predictions.append(torch.sigmoid(model(batch)).cpu().numpy())
    return np.concatenate(predictions)


def predict_tta(model, audio):
    """Average of the 7 test-time augmentation views."""
    return np.mean([predict(model, audio, view) for view in TTA_VIEWS], axis=0)


def adapt_batchnorm(model, audio):
    """AdaBN: copy of the model with BatchNorm statistics re-estimated on these clips."""
    adapted = copy.deepcopy(model)
    adapted.eval()                                     # dropout off
    for module in adapted.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.reset_running_stats()               # forget the training statistics
            module.momentum = None                     # cumulative average over all batches
            module.train()                             # measure statistics in the pass below
    with torch.no_grad():
        for (batch,) in DataLoader(TensorDataset(audio), batch_size=BATCH_SIZE, shuffle=False):
            adapted(batch.to(DEVICE))
    adapted.eval()
    return adapted


def make_loss_function(labels):
    """BCE on the logit, positive class weighted by n(no mask) / n(mask)."""
    counts = torch.bincount(labels.long(), minlength=2).float()
    return nn.BCEWithLogitsLoss(pos_weight=(counts[0] / counts[1]).to(DEVICE))


def make_optimizer(model, config):
    """AdamW, and a scheduler that halves the learning rate when the held-out loss plateaus.

    The warmup (linear, first warmup_epochs epochs) is done in the training loop.
    """
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        skip = parameter.ndim <= 1 or name.startswith("sinc.") or name == "position"
        (no_decay if skip else decay).append(parameter)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": config["weight_decay"]},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=config["learning_rate"],
    )
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=LR_FACTOR, patience=LR_PATIENCE, min_lr=MIN_LEARNING_RATE)
    return optimizer, plateau


def accuracy(probabilities, labels):
    return float(np.mean((probabilities >= 0.5) == labels))


def log_loss(probabilities, labels):
    probabilities = np.clip(probabilities, 1e-6, 1 - 1e-6)
    return float(-np.mean(labels * np.log(probabilities) + (1 - labels) * np.log(1 - probabilities)))


# %% [markdown]
# ## Load the audio, the folds and members A–D
#
# All 9000 labelled clips (train + validation) and the 3000 test clips, loudness-normalised. The folds are checked against a try 5 checkpoint, and the saved predictions of members A–D are loaded: their out-of-fold predictions are the reference for every random model, and they join the final ensemble.


# %%
# ------------------------------------------------------------
# data, folds and the earlier members
# ------------------------------------------------------------
TRIAL_DIR.mkdir(parents=True, exist_ok=True)
train_names, train_labels = read_manifest(TRAIN_LABELS, has_labels=True)
validation_names, validation_labels = read_manifest(VALIDATION_LABELS, has_labels=True)
test_names, _ = read_manifest(TEST_NAMES, has_labels=False)


def load_waveforms(directory, names):
    audio = np.stack([load_audio(directory / name) for name in names])
    print(f"loaded {len(names)} clips from {directory.name}")
    return normalize_loudness(torch.from_numpy(audio))


all_audio = torch.cat((load_waveforms(TRAIN_DIR, train_names),
                       load_waveforms(VALIDATION_DIR, validation_names)))
test_audio = load_waveforms(TEST_DIR, test_names)
all_labels = torch.tensor(np.concatenate((train_labels, validation_labels)), dtype=torch.float32)
labels = all_labels.numpy()
folds = make_folds(labels)
checkpoint = torch.load(TRY5_FOLD_MODEL, map_location="cpu", weights_only=False)
assert np.array_equal(checkpoint["fold_indices"], folds[0]), "folds differ from tries 4-11"
del checkpoint


def load_member(path):
    saved = np.load(path)
    assert np.array_equal(saved["labels"], labels), f"{path.name}: label order differs"
    assert list(saved["names"]) == list(test_names), f"{path.name}: test order differs"
    return saved


cnn, transformer = load_member(CNN_SWA_PROBABILITIES), load_member(TRANSFORMER_SWA_PROBABILITIES)
sincnet, attention = load_member(SINCNET_LONG_PROBABILITIES), load_member(SINCNET_ATTENTION_PROBABILITIES)
# name: (out-of-fold on 9000 clips, test with TTA, test with TTA + AdaBN)
members = {
    "A. CNN (try 8)": (cnn["out_of_fold_swa"], cnn["test_swa_tta"], cnn["test_swa_tta_adabn"]),
    "B. CNN + transformer (try 9)": (transformer["out_of_fold_swa"], transformer["test_swa_tta"],
                                     transformer["test_swa_tta_adabn"]),
    "C. SincNet (try 7b)": (sincnet["out_of_fold"][2], sincnet["sincnet_test_swa_tta"],
                            sincnet["sincnet_test_swa_tta_adabn"]),
    "D. SincNet + attention (try 11)": (attention["out_of_fold_swa"], attention["test_swa_tta"],
                                        attention["test_swa_tta_adabn"]),
}
reference = members["C. SincNet (try 7b)"][0]          # every random model is compared with C

if QUICK_TEST:                                          # small subset, same folds
    generator = np.random.default_rng(0)
    folds = [np.sort(generator.choice(fold, 120, replace=False)) for fold in folds]
    keep = np.concatenate(folds)
    remap = {old: new for new, old in enumerate(keep)}
    folds = [np.array([remap[i] for i in fold]) for fold in folds]
    all_audio, all_labels, labels = all_audio[keep], all_labels[keep], labels[keep]
    reference = reference[keep]
    members = {name: (oof[keep], tta[:300], adabn[:300]) for name, (oof, tta, adabn) in members.items()}
    test_audio, test_names = test_audio[:300], test_names[:300]

print(f"labelled {tuple(all_audio.shape)}, test {tuple(test_audio.shape)}")
for name, (out_of_fold, _, _) in members.items():
    print(f"  {name:<32} OOF accuracy {accuracy(out_of_fold, labels):.4f}, "
          f"log loss {log_loss(out_of_fold, labels):.4f}")


# %% [markdown]
# ## Random search
#
# For every trial not done yet: draw its configuration, train it on its 4 folds until early stopping (at most 120 epochs, or until pruned), go back to the epoch with the lowest held-out loss, run the 15 SWA epochs from there, then save to `mask_model_output/random_sincnet/trial_NN.npz`, for both the SWA average and the best epoch:
# * held-out predictions on its fold (TTA), and test predictions with TTA and with TTA + AdaBN;
# * its held-out accuracy and log loss;
#
# plus the configuration, the training curves (SWA epochs included) and member C's held-out accuracy and log loss on the same clips. Both sets of weights are saved as `trial_NN.pt`. A model that runs out of GPU memory or produces NaN is recorded as failed, and the search moves on.


# %%
# ------------------------------------------------------------
# train every trial (skips the ones already saved)
# ------------------------------------------------------------
def trial_path(trial):
    return TRIAL_DIR / f"trial_{trial:02d}.npz"


def run_trial(config):
    """Train one random model on its 4 folds; return a dict of results to save."""
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"] % 2**32)
    fold_indices = folds[config["fold"]]
    training_indices = np.setdiff1d(np.arange(len(labels)), fold_indices)
    loss_function = make_loss_function(all_labels[training_indices])
    training_loader = DataLoader(TensorDataset(all_audio[training_indices], all_labels[training_indices]),
                                 batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    fold_loader = DataLoader(TensorDataset(all_audio[fold_indices], all_labels[fold_indices]),
                             batch_size=BATCH_SIZE, shuffle=False)
    clean_loader = DataLoader(TensorDataset(all_audio[training_indices]),   # SWA BatchNorm
                              batch_size=BATCH_SIZE, shuffle=False)

    model = RandomSincNet(config).to(DEVICE)
    optimizer, plateau = make_optimizer(model, config)
    history = {key: [] for key in ("train_loss", "train_accuracy", "validation_loss",
                                   "validation_accuracy", "learning_rate")}
    best_loss, best_epoch, best_state, status = float("inf"), 0, None, "done"
    for epoch in range(1, EPOCHS + 1):
        if epoch <= config["warmup_epochs"]:            # linear warmup to the peak rate
            for group in optimizer.param_groups:
                group["lr"] = config["learning_rate"] * epoch / config["warmup_epochs"]
        learning_rate = optimizer.param_groups[0]["lr"]
        train_loss, train_accuracy = train_epoch(model, training_loader, optimizer,
                                                 loss_function, config)
        valid_loss, valid_accuracy = evaluate(model, fold_loader, loss_function)
        if epoch > config["warmup_epochs"]:
            plateau.step(valid_loss)                    # halve the rate after a plateau
        for key, value in zip(history, (train_loss, train_accuracy, valid_loss, valid_accuracy,
                                        learning_rate)):
            history[key].append(value)

        improved = valid_loss < best_loss
        if improved:                                    # keep the best epoch's weights
            best_loss, best_epoch = valid_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
        if epoch % LOG_EVERY == 0 or epoch == 1 or improved:
            print(f"  epoch {epoch:03} | train loss {train_loss:.4f}, acc {train_accuracy:.4f} | "
                  f"val loss {valid_loss:.4f}, acc {valid_accuracy:.4f} | lr {learning_rate:.1e}"
                  + ("  *best" if improved else ""))
        if not np.isfinite(train_loss):
            status = "failed: loss is not finite"
            break
        if epoch == PRUNE_EPOCH and best_loss > PRUNE_LOSS:
            status = f"pruned at epoch {epoch} (best val loss {best_loss:.3f})"
            break
        if epoch - best_epoch >= PATIENCE:              # early stopping
            print(f"  early stop at epoch {epoch}: no improvement for {PATIENCE} epochs")
            break

    main_epochs = epoch
    if status != "done":
        return {"config": json.dumps(config), "status": status, "fold_indices": fold_indices,
                "best_epoch": best_epoch, "epochs_trained": main_epochs,
                **{key: np.asarray(value) for key, value in history.items()}}

    # SWA phase: restart from the best epoch, train SWA_EPOCHS more epochs at a constant,
    # lower learning rate, and average the weights of those epochs. The held-out clips are
    # only evaluated for the training curves here; nothing is chosen on them.
    model.load_state_dict(best_state)
    best_model = copy.deepcopy(model)                   # the best epoch, kept as it is
    swa_model = AveragedModel(model)
    swa_learning_rate = SWA_LR_FRACTION * config["learning_rate"]
    for group in optimizer.param_groups:
        group["lr"] = swa_learning_rate
    print(f"  averaging {SWA_EPOCHS} epochs from the best epoch ({best_epoch}), "
          f"lr {swa_learning_rate:.1e}")
    for swa_epoch in range(1, SWA_EPOCHS + 1):
        train_loss, train_accuracy = train_epoch(model, training_loader, optimizer,
                                                 loss_function, config)
        swa_model.update_parameters(model)              # running average of the weights
        valid_loss, valid_accuracy = evaluate(model, fold_loader, loss_function)
        for key, value in zip(history, (train_loss, train_accuracy, valid_loss, valid_accuracy,
                                        swa_learning_rate)):
            history[key].append(value)
        if swa_epoch % 5 == 0 or swa_epoch == SWA_EPOCHS:
            print(f"  swa epoch {swa_epoch:02} | train loss {train_loss:.4f} | "
                  f"val loss {valid_loss:.4f}, acc {valid_accuracy:.4f}")
    update_bn(clean_loader, swa_model, device=DEVICE)   # BatchNorm statistics for the average
    averaged = swa_model.module

    result = {"config": json.dumps(config), "status": status, "fold_indices": fold_indices,
              "best_epoch": best_epoch, "epochs_trained": main_epochs,
              **{key: np.asarray(value) for key, value in history.items()},
              "reference_accuracy": accuracy(reference[fold_indices], labels[fold_indices]),
              "reference_log_loss": log_loss(reference[fold_indices], labels[fold_indices])}
    for variant, variant_model in (("swa", averaged), ("best_epoch", best_model)):
        held_out = predict_tta(variant_model, all_audio[fold_indices])
        result.update({
            f"held_out_{variant}": held_out,
            f"test_tta_{variant}": predict_tta(variant_model, test_audio),
            f"test_tta_adabn_{variant}": predict_tta(adapt_batchnorm(variant_model, test_audio),
                                                     test_audio),
            f"held_out_accuracy_{variant}": accuracy(held_out, labels[fold_indices]),
            f"held_out_log_loss_{variant}": log_loss(held_out, labels[fold_indices]),
        })
    torch.save({"config": config, "swa_state": averaged.state_dict(), "best_epoch_state": best_state,
                "best_epoch": best_epoch}, TRIAL_DIR / f"trial_{config['trial']:02d}.pt")
    return result


search_start = time.time()
for trial in range(TRIALS):
    if trial_path(trial).exists():
        continue                                        # done in an earlier session
    config = sample_config(trial)
    print(f"\ntrial {trial}/{TRIALS - 1} (held-out fold {config['fold'] + 1}): {describe(config)}")
    start = time.time()
    try:
        result = run_trial(config)
    except torch.OutOfMemoryError:
        result = {"config": json.dumps(config), "status": "failed: out of GPU memory"}
    torch.cuda.empty_cache()
    result["seconds"] = time.time() - start
    np.savez(trial_path(trial), **result)
    summary = (f"held-out accuracy / log loss: SWA {result['held_out_accuracy_swa']:.4f} / "
               f"{result['held_out_log_loss_swa']:.4f}, best epoch "
               f"{result['held_out_accuracy_best_epoch']:.4f} / "
               f"{result['held_out_log_loss_best_epoch']:.4f} (C on the same clips: "
               f"{result['reference_accuracy']:.4f} / {result['reference_log_loss']:.4f})"
               if result["status"] == "done" else result["status"])
    print(f"trial {trial}: {summary} | {result['seconds'] / 60:.0f} min "
          f"| {(time.time() - search_start) / 3600:.1f} h since this session started")


# %% [markdown]
# ## Results of every trial
#
# One row per model, sorted by **Δ log loss**: its held-out log loss minus member C's on the same 1800 clips (negative = better than C). The table is also written to `mask_model_output/random_sincnet/trials.csv`.


# %%
# ------------------------------------------------------------
# collect the saved trials
# ------------------------------------------------------------
trials = []
for trial in range(TRIALS):
    if not trial_path(trial).exists():
        continue
    saved = np.load(trial_path(trial))
    entry = {"config": json.loads(str(saved["config"])), "status": str(saved["status"]),
             "minutes": float(saved["seconds"]) / 60,
             "best_epoch": int(saved["best_epoch"]) if "best_epoch" in saved else 0,
             "epochs_trained": int(saved["epochs_trained"]) if "epochs_trained" in saved else 0}
    if entry["status"] == "done":
        # the variant used in the ensemble (ENSEMBLE_VARIANT), without suffix
        v = ENSEMBLE_VARIANT
        entry.update({key: saved[f"{key}_{v}"] for key in ("held_out", "test_tta", "test_tta_adabn")})
        entry.update({key: float(saved[f"{key}_{v}"])
                      for key in ("held_out_accuracy", "held_out_log_loss")})
        entry.update({key: float(saved[key]) for key in ("reference_accuracy", "reference_log_loss")})
        entry["delta_log_loss"] = entry["held_out_log_loss"] - entry["reference_log_loss"]
        entry["delta_accuracy"] = entry["held_out_accuracy"] - entry["reference_accuracy"]
        entry["log_loss_by_variant"] = {variant: float(saved[f"held_out_log_loss_{variant}"])
                                        for variant in ("swa", "best_epoch")}
    trials.append(entry)
finished = [entry for entry in trials if entry["status"] == "done"]
print(f"{len(trials)} trials saved: {len(finished)} finished, "
      f"{len(trials) - len(finished)} pruned or failed; ensemble variant: {ENSEMBLE_VARIANT}")
if finished:
    swa_losses = np.array([e["log_loss_by_variant"]["swa"] for e in finished])
    best_losses = np.array([e["log_loss_by_variant"]["best_epoch"] for e in finished])
    print(f"held-out log loss, mean over finished models: SWA {swa_losses.mean():.4f}, "
          f"best epoch {best_losses.mean():.4f} (best epoch chosen on these clips); "
          f"SWA lower for {np.sum(swa_losses < best_losses)} of {len(finished)}")

# the best MODELS_PER_FOLD of each fold, by held-out log loss
selected = []
for fold in range(FOLDS):
    in_fold = sorted((e for e in finished if e["config"]["fold"] == fold),
                     key=lambda e: e["held_out_log_loss"])
    selected += in_fold[:MODELS_PER_FOLD]
selected_trials = {e["config"]["trial"] for e in selected}

columns = ["trial", "fold", "status", "selected", "accuracy", "log_loss", "delta_accuracy",
           "delta_log_loss", "best_epoch", "epochs_trained", "minutes", "architecture"]
rows = []
for entry in sorted(trials, key=lambda e: e.get("delta_log_loss", np.inf)):
    config = entry["config"]
    rows.append({
        "trial": config["trial"], "fold": config["fold"] + 1, "status": entry["status"],
        "selected": config["trial"] in selected_trials,
        "accuracy": entry.get("held_out_accuracy", np.nan),
        "log_loss": entry.get("held_out_log_loss", np.nan),
        "delta_accuracy": entry.get("delta_accuracy", np.nan),
        "delta_log_loss": entry.get("delta_log_loss", np.nan),
        "best_epoch": entry["best_epoch"], "epochs_trained": entry["epochs_trained"],
        "minutes": entry["minutes"], "architecture": describe(config),
    })
with TRIALS_TABLE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)

print(f"\n{'trial':>5} {'fold':>4} {'sel':>3} {'acc':>7} {'logloss':>8} {'d_acc':>7} {'d_logloss':>9} "
      f"{'best/ran':>8} {'min':>4}  architecture / status")
for row in rows:
    epochs = f"{row['best_epoch']}/{row['epochs_trained']}"
    if row["status"] == "done":
        print(f"{row['trial']:>5} {row['fold']:>4} {'*' if row['selected'] else '':>3} "
              f"{row['accuracy']:7.4f} {row['log_loss']:8.4f} {row['delta_accuracy']:+7.4f} "
              f"{row['delta_log_loss']:+9.4f} {epochs:>8} {row['minutes']:4.0f}  {row['architecture']}")
    else:
        print(f"{row['trial']:>5} {row['fold']:>4} {'':>3} {'':>7} {'':>8} {'':>7} {'':>9} "
              f"{epochs:>8} {row['minutes']:4.0f}  {row['status']}")


# %% [markdown]
# ## Which settings mattered?
#
# Δ log loss (vs. member C on the same clips) of every finished model, against the settings that were randomised. With 30 models these are hints, not proof: every model changes many settings at once.


# %%
# ------------------------------------------------------------
# plot the search
# ------------------------------------------------------------
if finished:
    panels = [
        ("learning rate", lambda c: c["learning_rate"], "log"),
        ("weight decay", lambda c: c["weight_decay"], "log"),
        ("transformer layers", lambda c: c["transformer_layers"], "linear"),
        ("mixup α", lambda c: c["mixup_alpha"], "linear"),
        ("sinc filter length (taps)", lambda c: c["sinc_kernel"], "linear"),
        ("parameters (millions)",
         lambda c: sum(p.numel() for p in RandomSincNet(c).parameters()) / 1e6, "linear"),
    ]
    figure, axes = plt.subplots(2, 3, figsize=(14, 7.5), sharey=True, constrained_layout=True)
    deltas = np.array([e["delta_log_loss"] for e in finished])
    chosen = np.array([e["config"]["trial"] in selected_trials for e in finished])
    for axis, (title, value, scale) in zip(axes.ravel(), panels):
        x = np.array([value(e["config"]) for e in finished], dtype=float)
        axis.scatter(x[~chosen], deltas[~chosen], s=40, color=OTHER_COLOR, edgecolors="white",
                     label="not selected")
        axis.scatter(x[chosen], deltas[chosen], s=40, color=SELECTED_COLOR, edgecolors="white",
                     label="selected")
        axis.axhline(0, color=REFERENCE_COLOR, linewidth=1, linestyle="--",
                     label="member C (same clips)")
        axis.set_xscale(scale)
        axis.set_xlabel(title)
        axis.grid(True, alpha=0.25)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    for axis in axes[:, 0]:
        axis.set_ylabel("Δ held-out log loss vs. C (lower is better)")
    axes[0, 0].legend(frameon=False, fontsize=9)
    figure.suptitle(f"Random search: {len(finished)} finished SincNets", fontsize=13)
    figure.savefig(SEARCH_PLOT, dpi=150)
    plt.show()


# %% [markdown]
# ## The random ensemble R, and the final ensemble
#
# * **R**: for every fold, the average of its selected models. Every labelled clip is then predicted only by models that never trained on it, so R has an out-of-fold prediction for all 9000 clips, like members A–D. On the test set R is the average of all selected models.
# * **all finished**: the same with every finished model of each fold, no selection (an honest check on R's score).
#
# The table compares them with members C and D, then compares ensembles. `submission17.csv` is R alone and `submission18.csv` is A + B + C + D + R, 1/5 each, both with AdaBN.


# %%
# ------------------------------------------------------------
# build R, compare, and write the submissions
# ------------------------------------------------------------
def fold_ensemble(entries):
    """Out-of-fold average per fold, and the test average (TTA and TTA + AdaBN) of all entries."""
    out_of_fold = np.full(len(labels), np.nan)
    for fold, fold_indices in enumerate(folds):
        in_fold = [e["held_out"] for e in entries if e["config"]["fold"] == fold]
        if in_fold:
            out_of_fold[fold_indices] = np.mean(in_fold, axis=0)
    return (out_of_fold, np.mean([e["test_tta"] for e in entries], axis=0),
            np.mean([e["test_tta_adabn"] for e in entries], axis=0))


def error_correlation(first, second, truth):
    """Correlation between two models' mistakes (1 = they are wrong on the same clips)."""
    return float(np.corrcoef((first >= 0.5) != truth, (second >= 0.5) != truth)[0, 1])


if not selected:
    raise RuntimeError("no finished trials yet")
random_ensemble = fold_ensemble(selected)
all_finished = fold_ensemble(finished)
covered = ~np.isnan(random_ensemble[0])
if not covered.all():
    print(f"warning: {np.sum(~covered)} clips belong to folds without a finished model; "
          "out-of-fold scores below use the other folds only")

print(f"out-of-fold, {covered.sum()} clips        accuracy  log loss")
candidates = {**{name: value for name, value in members.items()},
              f"R: best {MODELS_PER_FOLD} per fold ({len(selected)} models)": random_ensemble,
              f"all finished ({len(finished)} models)": all_finished}
for name, (out_of_fold, _, _) in candidates.items():
    print(f"  {name:<34} {accuracy(out_of_fold[covered], labels[covered]):.4f}  "
          f"{log_loss(out_of_fold[covered], labels[covered]):.4f}")

print("\nerror correlation of R with each member (out-of-fold; 1 = same mistakes)")
for name, (out_of_fold, _, _) in members.items():
    print(f"  {name:<34} "
          f"{error_correlation(random_ensemble[0][covered], out_of_fold[covered], labels[covered]):.2f}")

A, B, C, D = members.values()
R = random_ensemble
ensembles = {
    "A + B + C + D (submission 16)": [A, B, C, D],
    "A + B + C + D + R (submission 18)": [A, B, C, D, R],
    "A + B + R": [A, B, R],
    "A + B + D + R": [A, B, D, R],
    "R alone (submission 17)": [R],
}
print(f"\nequal-weight ensembles            OOF acc  OOF log loss  test masked (AdaBN)  "
      "labels changed vs. sub. 16")
submission16 = np.mean([m[2] for m in (A, B, C, D)], axis=0) >= 0.5
for name, parts in ensembles.items():
    out_of_fold = np.mean([p[0] for p in parts], axis=0)[covered]
    test = np.mean([p[2] for p in parts], axis=0)
    print(f"  {name:<34} {accuracy(out_of_fold, labels[covered]):.4f}   "
          f"{log_loss(out_of_fold, labels[covered]):.4f}        {np.mean(test >= 0.5):.3f}"
          f"                {np.sum((test >= 0.5) != submission16)}")


def write_submission(path, probabilities):
    predicted = (probabilities >= 0.5).astype(int)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("name", "label"))
        writer.writerows(zip(test_names, predicted))
    print(f"saved {path.name}: {len(predicted)} rows, mask fraction {predicted.mean():.3f}")


write_submission(ALONE_SUBMISSION_FILE, R[2])
write_submission(ENSEMBLE_SUBMISSION_FILE, np.mean([m[2] for m in (A, B, C, D, R)], axis=0))
if not QUICK_TEST:
    np.savez(ENSEMBLE_PROBABILITIES, names=np.asarray(test_names), labels=labels,
             selected_trials=np.asarray(sorted(selected_trials)),
             out_of_fold=R[0], test_tta=R[1], test_tta_adabn=R[2],
             all_finished_out_of_fold=all_finished[0], all_finished_test_tta_adabn=all_finished[2])
