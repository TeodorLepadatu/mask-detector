# Converted from mask_detection_sincnet_attention.ipynb (try 11).
# Writes submission13.csv and submission14.csv.
#
# Every "# %%" line starts one notebook cell, in the notebook's order; "# %% [markdown]"
# cells hold the notebook's markdown text as comments. The code of every cell is the
# notebook's code, unchanged. The only addition is the block right below.
#
# Run it from the repository root, or from any folder inside it (the code finds the
# root by looking for train.txt):
#     python scripts/try11_mask_detection_sincnet_attention.py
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
# # Surgical mask detection: try 11, 5-fold SincNet with attention (SWA + mixup)
#
# | submission | method | public test |
# |---|---|---|
# | 9 | 5-fold SincNet, SWA + mixup, 200 epochs (try 7b) | 0.814 |
# | 10 | try 8 CNN (SWA + mixup) + try 5 transformer + try 7b SincNet | 0.813 |
# | 11 | try 8 CNN + try 9 transformer (both SWA + mixup) + try 7b SincNet | **0.820** |
# | 12 | one SincNet, train → validation (no folds) | 0.768 |
#
# Try 11 is try 7b's SincNet with two kinds of attention added. Everything else is unchanged: same folds, augmentation, mixup, 200 epochs, cosine to 2e-4 by epoch 160, weights of epochs 161–200 averaged (SWA).
#
# **1. Squeeze-and-excitation (SE) in every residual block: attention over channels.** Each block averages each of its channels over time, passes those averages through a small 2-layer network, and gets back a weight between 0 and 1 per channel, which rescales that channel. Early channels correspond roughly to frequency bands, so the block can turn up the bands where a mask removes energy, *for this clip*.
#
# **2. Attentive statistics pooling: attention over time.** Try 7b ends with the plain mean and standard deviation of each channel over all 62 time steps, silence included. Here a small network looks at each time step (together with the clip's overall mean and std, for context) and gives it a weight per channel; the weights sum to 1 over time. The pooled features are the *weighted* mean and std. The model can concentrate on voiced frames, where the mask's muffling is audible. Both pieces come from ECAPA-TDNN, a strong speaker-recognition model, rewritten here from scratch.
#
# The attention adds about 0.2M parameters to SincNet's 0.68M.
#
# **Two submissions:**
# * `submission13.csv`: the attention SincNet alone (5 folds averaged, SWA, TTA). Compare with `submission9.csv` (0.814), the same thing without attention.
# * `submission14.csv`: 4-member ensemble, 1/4 each: try 8 CNN, try 9 transformer, try 7b SincNet and this attention SincNet. That's submission 11's ensemble plus the new model. The two SincNets will make similar mistakes, so together they get half of the vote.
#
# The notebook prints the out-of-fold accuracy (all 9000 clips) of every member first. If the attention SincNet's is clearly below try 7b's (0.900), it isn't worth submitting.
#
# Runtime: somewhat longer than try 7b (about 1.8 h per fold), so roughly 10 hours.


# %%
"""Try 11: 5-fold SincNet with SE + attentive statistics pooling (SWA + mixup), alone and in a 4-model ensemble."""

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
SUBMISSION_FILE = ROOT_DIR / "submission14.csv"                # 4-model ensemble
SINCNET_ONLY_SUBMISSION_FILE = ROOT_DIR / "submission13.csv"   # attention SincNet alone
COMPARE_SUBMISSIONS = {
    "submission9.csv (try 7b SincNet alone, 0.814)": ROOT_DIR / "submission9.csv",
    "submission11.csv (3-model ensemble, 0.820)": ROOT_DIR / "submission11.csv",
}

# inputs from earlier tries (must exist)
TRY5_FOLD_MODEL = OUTPUT_DIR / "transformer_fold_model_1.pt"           # used to check the folds match
CNN_SWA_PROBABILITIES = OUTPUT_DIR / "cnn_swa_probabilities.npz"       # try 8
TRANSFORMER_SWA_PROBABILITIES = OUTPUT_DIR / "transformer_swa_probabilities.npz"   # try 9
SINCNET_LONG_PROBABILITIES = OUTPUT_DIR / "sincnet_long_probabilities.npz"         # try 7b

# try 11 outputs
AUGMENTATION_PLOT = OUTPUT_DIR / "sincnet_attention_augmentation_examples.png"
SINCNET_CV_PLOT = OUTPUT_DIR / "sincnet_attention_cv_train_validation.png"
FILTER_PLOT = OUTPUT_DIR / "sincnet_attention_learned_filters.png"
AGREEMENT_PLOT = OUTPUT_DIR / "sincnet_attention_vs_try7b.png"
POOLING_PLOT = OUTPUT_DIR / "sincnet_attention_pooling.png"
SINCNET_PROBABILITIES = OUTPUT_DIR / "sincnet_attention_probabilities.npz"

# ensemble weights (try 8 CNN, try 9 transformer, try 7b SincNet, attention SincNet), summing to 1;
# "auto" would pick the combination with the lowest out-of-fold log loss instead
ENSEMBLE_WEIGHTS = (0.25, 0.25, 0.25, 0.25)
SINCNET_VARIANT = "swa"      # attention SincNet member: "swa" | "best_epoch"

# audio
SAMPLE_RATE = 16_000
SAMPLES = SAMPLE_RATE        # every clip is cut / padded to 1 s

# model
SINC_FILTERS = 80
SINC_KERNEL = 251            # taps (odd), 15.7 ms
SINC_MIN_LOW_HZ = 30
SINC_MIN_BAND_HZ = 50
DROPOUT = 0.35
SE_REDUCTION = 8             # squeeze-and-excitation bottleneck: channels / 8
ATTENTION_HIDDEN = 128       # attentive statistics pooling: hidden width

# training
FOLDS = 5
BATCH_SIZE = 64
EPOCHS = 200                 # per fold, fixed: SWA replaces early stopping
LEARNING_RATE = 1e-3         # peak, after warmup; cosine -> SWA_LEARNING_RATE
SWA_START = 160              # weights of every epoch after this one are averaged (161-200)
SWA_LEARNING_RATE = 2e-4     # constant learning rate during averaging
MIXUP_ALPHA = 0.4            # mixing weight ~ Beta(0.4, 0.4); 0 turns mixup off
WARMUP_EPOCHS = 3
WEIGHT_DECAY = 5e-4          # as tries 4 and 6; not applied to biases, norms or sinc cutoffs
GRAD_CLIP = 5.0
LOG_EVERY = 5
SEED = 42

# augmentation (training only), the waveform versions of try 4's
SPEED_RANGE = (0.88, 1.12)   # tempo + pitch
MAX_SHIFT = 1280             # samples (80 ms)
UPSAMPLE = 4                 # band-limited oversampling before interpolation
TILT_RANGE = 1.0             # as try 4: natural-log power units over the mel axis
EQ_AMPLITUDE = 0.3
FREQ_MASKS, FREQ_MASK_FRACTION = 1, 0.09   # band up to 9% of the mel axis (~12 of 128 bins)
TIME_MASKS, TIME_MASK_SAMPLES = 1, 1600    # up to 100 ms

# test-time augmentation views: (speed, shift in samples)
TTA_VIEWS = [
    (1.00, 0),
    (1.00, -640), (1.00, 640),
    (0.95, 0), (1.05, 0),
    (0.97, 0), (1.03, 0),
]

TRAIN_COLOR = "#257de0"
VALIDATION_COLOR = "#f47230"
INITIAL_COLOR = "#9a9a9a"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(DEVICE)


# %% [markdown]
# ## Reading audio
#
# The same reader as before. The mel-spectrogram functions in this cell are not used in this notebook.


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
# Same function and seed as tries 4 and 5; the folds are checked against a try 5 checkpoint before training.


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
# ## SincNet, written from scratch
#
# `SincConv` builds its 80 kernels on every forward pass from the learned cutoffs. A band-pass filter from `low` to `high` Hz, sampled at time `t`, is
#
# $$h(t) = \frac{\sin(2\pi f_{high} t) - \sin(2\pi f_{low} t)}{\pi t},$$
#
# the difference between two ideal low-pass (sinc) filters. It is multiplied by a Hamming window, so the 251-tap version doesn't ripple, and divided by its center value, as in the original SincNet. Narrow filters therefore have a higher gain; the BatchNorm right after the layer evens out the 80 output levels. The cutoffs are stored in kHz. Adam moves each parameter by roughly the learning rate per step, so in Hz they would barely move. In kHz they can move by a few hundred Hz over training.
#
# ### Attention (new in try 11)
#
# * `SqueezeExcitation`: per channel, the mean over time → linear (C → C/8) → ReLU → linear (C/8 → C) → sigmoid = a weight in (0, 1) that rescales that channel. Applied to each residual block's convolution branch, before the skip connection is added.
# * `AttentiveStatsPooling`: for every time step, the features are concatenated with the clip's mean and std (global context), then a 1×1 convolution → tanh → 1×1 convolution gives one score per channel and time step. A softmax over time turns the scores into weights, and the output is the weighted mean and weighted std of every channel.


# %%
# ------------------------------------------------------------
# SincNet-style network (implemented here; nothing pretrained)
# ------------------------------------------------------------
def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


class SincConv(nn.Module):
    """Band-pass filterbank whose only learned parameters are each filter's cutoffs."""

    def __init__(self, filters, kernel_size, sample_rate, min_low_hz, min_band_hz):
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size must be odd"
        self.kernel_size = kernel_size
        self.sample_rate = sample_rate
        self.min_low_hz = min_low_hz
        self.min_band_hz = min_band_hz

        # initial bands: mel-spaced and adjacent, from min_low_hz up to Nyquist
        top = sample_rate / 2 - (min_low_hz + min_band_hz)
        edges = mel_to_hz(np.linspace(hz_to_mel(min_low_hz), hz_to_mel(top), filters + 1))
        self.low_khz = nn.Parameter(torch.tensor(edges[:-1] / 1000, dtype=torch.float32).view(-1, 1))
        self.band_khz = nn.Parameter(torch.tensor(np.diff(edges) / 1000, dtype=torch.float32).view(-1, 1))

        half = (kernel_size - 1) // 2
        time = torch.arange(-half, 0, dtype=torch.float32).view(1, -1) / sample_rate
        window = torch.hamming_window(kernel_size, periodic=False)[:half].view(1, -1)
        self.register_buffer("angular_time", 2 * np.pi * time)    # 2*pi*t, left half only
        self.register_buffer("window", window)

    def cutoffs(self):
        """Low and high cutoff of every filter, in Hz, shape (filters, 1)."""
        low = self.min_low_hz + 1000 * self.low_khz.abs()
        high = torch.clamp(low + self.min_band_hz + 1000 * self.band_khz.abs(),
                           self.min_low_hz, self.sample_rate / 2)
        return low, high

    def kernels(self):
        low, high = self.cutoffs()
        band = high - low
        # the filters are symmetric: compute the left half and mirror it
        left = (torch.sin(high * self.angular_time) - torch.sin(low * self.angular_time)) \
            / (self.angular_time / 2) * self.window
        center = 2 * band
        kernels = torch.cat((left, center, left.flip(1)), dim=1) / (2 * band)
        return kernels.unsqueeze(1)                              # (filters, 1, kernel_size)

    def forward(self, audio):                                    # (batch, 1, samples)
        # Same result as F.conv1d(audio, kernels, padding=kernel_size // 2), computed
        # by FFT: a 251-tap direct convolution over 16000 samples is very slow on GPU.
        samples = audio.shape[-1]
        size = 1 << (samples + self.kernel_size - 2).bit_length()   # power of 2 >= linear length
        spectrum = torch.fft.rfft(audio, n=size)                    # (batch, 1, bins)
        response = torch.fft.rfft(self.kernels(), n=size)           # (filters, 1, bins)
        filtered = torch.fft.irfft(spectrum * response.transpose(0, 1), n=size)
        half = self.kernel_size // 2
        return filtered[..., half : half + samples]                 # (batch, filters, samples)


class SqueezeExcitation(nn.Module):
    """Channel attention: rescale every channel by a weight computed from the whole clip."""

    def __init__(self, channels, reduction):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(channels, channels // reduction), nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels), nn.Sigmoid(),
        )

    def forward(self, features):                                 # (batch, channels, steps)
        return features * self.gate(features.mean(dim=2)).unsqueeze(2)


class AttentiveStatsPooling(nn.Module):
    """Weighted mean and std over time, with a learned weight per channel and time step."""

    def __init__(self, channels, hidden):
        super().__init__()
        self.score = nn.Sequential(
            nn.Conv1d(3 * channels, hidden, 1), nn.Tanh(), nn.Conv1d(hidden, channels, 1),
        )

    def forward(self, features):                                 # (batch, channels, steps)
        steps = features.shape[2]
        mean = features.mean(dim=2, keepdim=True)
        std = features.std(dim=2, keepdim=True).clamp_min(1e-5)
        context = torch.cat((features, mean.expand(-1, -1, steps), std.expand(-1, -1, steps)), dim=1)
        weights = torch.softmax(self.score(context), dim=2)      # sums to 1 over time
        weighted_mean = (weights * features).sum(dim=2)
        weighted_var = (weights * features ** 2).sum(dim=2) - weighted_mean ** 2
        return torch.cat((weighted_mean, weighted_var.clamp_min(1e-5).sqrt()), dim=1), weights


class ResidualBlock1d(nn.Module):
    def __init__(self, input_channels, output_channels, kernel_size, pool):
        super().__init__()
        padding = kernel_size // 2
        self.convolutions = nn.Sequential(
            nn.Conv1d(input_channels, output_channels, kernel_size, padding=padding, bias=False),
            nn.BatchNorm1d(output_channels),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv1d(output_channels, output_channels, kernel_size, padding=padding, bias=False),
            nn.BatchNorm1d(output_channels),
        )
        if input_channels == output_channels:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(
                nn.Conv1d(input_channels, output_channels, 1, bias=False),
                nn.BatchNorm1d(output_channels),
            )
        self.excitation = SqueezeExcitation(output_channels, SE_REDUCTION)
        self.activation = nn.LeakyReLU(0.01, inplace=True)
        self.pool = nn.MaxPool1d(pool)

    def forward(self, inputs):
        features = self.excitation(self.convolutions(inputs)) + self.skip(inputs)
        return self.pool(self.activation(features))


class SincNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.sinc = SincConv(SINC_FILTERS, SINC_KERNEL, SAMPLE_RATE,
                             SINC_MIN_LOW_HZ, SINC_MIN_BAND_HZ)
        self.after_sinc = nn.Sequential(
            nn.MaxPool1d(4), nn.BatchNorm1d(SINC_FILTERS), nn.LeakyReLU(0.01, inplace=True),
        )
        self.blocks = nn.Sequential(
            ResidualBlock1d(SINC_FILTERS, 64, 5, 4),   # 4000 -> 1000
            ResidualBlock1d(64, 128, 5, 4),            # -> 250
            ResidualBlock1d(128, 128, 3, 2),           # -> 125
            ResidualBlock1d(128, 256, 3, 2),           # -> 62
        )
        self.pooling = AttentiveStatsPooling(256, ATTENTION_HIDDEN)
        self.head = nn.Sequential(
            nn.Dropout(DROPOUT), nn.Linear(2 * 256, 128), nn.LeakyReLU(0.01, inplace=True),
            nn.Dropout(DROPOUT), nn.Linear(128, 1),
        )

    def forward(self, audio, return_attention=False):           # (batch, samples)
        if audio.dim() == 2:
            audio = audio.unsqueeze(1)
        features = self.blocks(self.after_sinc(self.sinc(audio)))
        pooled, weights = self.pooling(features)
        logits = self.head(pooled).squeeze(1)
        return (logits, weights) if return_attention else logits


print(f"SincNet with attention: {sum(p.numel() for p in SincNet().parameters()):,} parameters "
      f"({2 * SINC_FILTERS} of them in the sinc layer)")


# %% [markdown]
# ## Waveform augmentation
#
# `transform_waveforms` does everything in one pass per batch, on the GPU:
# 1. FFT of the clip. In training, multiply by a random tilt/EQ curve and zero one random frequency band.
# 2. Inverse FFT at 4× the length, a band-limited upsampling.
# 3. Read the upsampled signal at the new positions, giving the speed change and time shift; positions outside the clip become silence.
# 4. Normalize loudness again. In training, silence one random time span.
#
# The same function with fixed `speed` and `shift` and no EQ or masks gives the TTA views.


# %%
# ------------------------------------------------------------
# waveform augmentation helpers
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


def random_eq(batch_size, position):
    """Random tilt + smooth EQ curve over the mel axis, natural-log power units (as try 4)."""
    device = position.device
    tilt = torch.empty(batch_size, 1, device=device).uniform_(-TILT_RANGE, TILT_RANGE)
    gain = tilt * position
    for k in (1, 2, 3):
        amplitude = torch.empty(batch_size, 1, device=device).uniform_(-EQ_AMPLITUDE, EQ_AMPLITUDE) / k
        phase = torch.rand(batch_size, 1, device=device) * 2 * np.pi
        gain = gain + amplitude * torch.cos(np.pi * k * (position + 0.5) + phase)
    return gain


def frequency_mask(batch_size, position):
    keep = torch.ones(batch_size, position.shape[1], dtype=torch.bool, device=position.device)
    for _ in range(FREQ_MASKS):
        width = torch.rand(batch_size, 1, device=position.device) * FREQ_MASK_FRACTION
        start = torch.rand(batch_size, 1, device=position.device) * (1 - width) - 0.5
        keep &= ~((position >= start) & (position < start + width))
    return keep


def time_mask(audio):
    batch_size, samples = audio.shape
    positions = torch.arange(samples, device=audio.device).view(1, -1)
    for _ in range(TIME_MASKS):
        width = torch.randint(0, TIME_MASK_SAMPLES + 1, (batch_size, 1), device=audio.device)
        start = (torch.rand(batch_size, 1, device=audio.device) * (samples - width + 1)).floor()
        audio = audio.masked_fill((positions >= start) & (positions < start + width), 0.0)
    return audio


def transform_waveforms(audio, speed=None, shift=None, eq=False, masks=False):
    """Speed change (tempo + pitch) and time shift; optionally random EQ and masking.

    audio: (batch, samples). speed / shift: None = random per clip, or a fixed value.
    """
    batch_size, samples = audio.shape
    device = audio.device
    if speed is None:
        speed = torch.empty(batch_size, device=device).uniform_(*SPEED_RANGE)
    if shift is None:
        shift = torch.randint(-MAX_SHIFT, MAX_SHIFT + 1, (batch_size,), device=device)

    def per_clip(value):
        value = torch.as_tensor(value, dtype=torch.float32, device=device).view(-1)
        return value.expand(batch_size).view(-1, 1)

    speed, shift = per_clip(speed), per_clip(shift)

    spectrum = torch.fft.rfft(audio, dim=1)
    if eq or masks:
        position = mel_position(spectrum.shape[1], device)
        if eq:
            spectrum = spectrum * torch.exp(random_eq(batch_size, position) / 2)
        if masks:
            spectrum = spectrum * frequency_mask(batch_size, position)
    long_length = samples * UPSAMPLE
    upsampled = torch.fft.irfft(spectrum, n=long_length, dim=1) * UPSAMPLE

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
    return time_mask(resampled) if masks else resampled


def augment_batch(audio):
    """Full training augmentation."""
    return transform_waveforms(audio, eq=True, masks=True)


# %% [markdown]
# ## Plots


# %%
# ------------------------------------------------------------
# plotting helpers
# ------------------------------------------------------------
def log_spectrogram(audio):
    """Log-power STFT for display only (linear frequency axis, 0-8 kHz)."""
    window = torch.hann_window(512)
    power = torch.stft(audio, 512, 160, window=window, return_complex=True).abs().pow(2)
    return (10 * torch.log10(power.clamp_min(1e-10))).numpy()


def plot_augmentation_examples(audio, labels, file_path):
    """Two clips per class, original next to each augmentation (shown as spectrograms)."""
    generator = np.random.default_rng(SEED)
    rows = []
    for label in (0, 1):
        candidates = np.flatnonzero(labels.numpy() == label)
        rows.extend((int(index), label) for index in generator.choice(candidates, 2, replace=False))

    settings = [
        ("original", lambda x: x),
        ("speed 0.88\n(slower, lower voice)", lambda x: transform_waveforms(x, 0.88, 0)),
        ("speed 1.12\n(faster, higher voice)", lambda x: transform_waveforms(x, 1.12, 0)),
        ("random tilt / EQ", lambda x: transform_waveforms(x, 1.0, 0, eq=True)),
        ("frequency + time mask", lambda x: transform_waveforms(x, 1.0, 0, masks=True)),
        ("all combined\n(random, as in training)", augment_batch),
    ]
    figure, axes = plt.subplots(
        len(rows), len(settings), figsize=(20, 2.8 * len(rows)),
        sharex=True, sharey=True, constrained_layout=True,
    )
    torch.manual_seed(SEED)
    for row, (index, label) in enumerate(rows):
        clip = audio[index : index + 1]
        lower, upper = np.percentile(log_spectrogram(clip[0]), (5, 99.5))
        for column, (title, transform) in enumerate(settings):
            axis = axes[row, column]
            image = axis.imshow(
                log_spectrogram(transform(clip)[0]), origin="lower", aspect="auto",
                interpolation="nearest", cmap="magma", vmin=lower, vmax=upper,
                extent=(0, SAMPLES / SAMPLE_RATE, 0, SAMPLE_RATE / 2000),
            )
            axis.set_title(title, fontsize=10)
            if column == 0:
                class_name = "mask" if label == 1 else "no mask"
                axis.set_ylabel(f"clip {index} ({class_name})\nfrequency (kHz)")
            if row == len(rows) - 1:
                axis.set_xlabel("time (s)")
    figure.colorbar(image, ax=axes, label="power (dB)", shrink=0.6)
    figure.suptitle("Waveform augmentation, shown as spectrograms of the augmented audio", fontsize=13)
    figure.savefig(file_path, dpi=130)
    plt.show()


def plot_learned_filters(initial, learned, file_path):
    """Sinc filter bands before training vs after (each fold), and where their centers sit."""
    figure, axes = plt.subplots(1, 2, figsize=(15, 5), constrained_layout=True)

    def sorted_bands(bands):
        low, high = bands
        order = np.argsort((low + high) / 2)
        return low[order] / 1000, high[order] / 1000

    filters = np.arange(len(initial[0]))
    low, high = sorted_bands(initial)
    axes[0].fill_between(filters, low, high, color=INITIAL_COLOR, alpha=0.45, step="mid",
                         label="initial (mel spacing)")
    low, high = sorted_bands(learned[-1])
    axes[0].fill_between(filters, low, high, color=TRAIN_COLOR, alpha=0.45, step="mid",
                         label=f"learned (fold {len(learned)})")
    axes[0].set_xlabel("filter, sorted by center frequency")
    axes[0].set_ylabel("pass band (kHz)")
    axes[0].set_title("Pass band of every sinc filter")
    axes[0].legend(frameon=False, loc="upper left")

    edges = np.arange(0, SAMPLE_RATE / 2 + 1, 500) / 1000
    centers = lambda bands: (bands[0] + bands[1]) / 2000
    initial_counts, _ = np.histogram(centers(initial), edges)
    learned_counts = np.mean([np.histogram(centers(bands), edges)[0] for bands in learned], axis=0)
    axes[1].stairs(initial_counts, edges, color=INITIAL_COLOR, linewidth=2, label="initial")
    axes[1].stairs(learned_counts, edges, color=TRAIN_COLOR, linewidth=2,
                   label=f"learned (mean of {len(learned)} folds)")
    axes[1].set_xlabel("filter center frequency (kHz)")
    axes[1].set_ylabel("filters per 500 Hz")
    axes[1].set_title("Where the filters are concentrated")
    axes[1].legend(frameon=False)

    for axis in axes:
        axis.grid(True, alpha=0.25)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    figure.suptitle("What the SincNet front-end learned to listen to", fontsize=13)
    figure.savefig(file_path, dpi=150)
    plt.show()


def plot_model_agreement(first, second, labels, first_name, second_name, file_path):
    """Out-of-fold probabilities of two models against each other, by true label."""
    labels = labels.numpy()
    figure, axis = plt.subplots(figsize=(6.5, 6), constrained_layout=True)
    for label, name, color in ((0, "no mask", TRAIN_COLOR), (1, "mask", VALIDATION_COLOR)):
        chosen = labels == label
        axis.scatter(first[chosen], second[chosen], s=8, alpha=0.35, color=color,
                     edgecolors="none", label=f"{name} (true label)")
    axis.axhline(0.5, color="#666666", linewidth=0.8, linestyle=":")
    axis.axvline(0.5, color="#666666", linewidth=0.8, linestyle=":")
    axis.set_xlabel(f"{first_name}: P(mask)")
    axis.set_ylabel(f"{second_name}: P(mask)")
    correlation = np.corrcoef(first, second)[0, 1]
    axis.set_title(f"Out-of-fold predictions on {len(labels)} clips (correlation {correlation:.2f})\n"
                   "off-diagonal quadrants = clips where the models disagree", fontsize=11)
    axis.legend(frameon=False, markerscale=2.5, loc="upper left")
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
# The same loop as tries 4 and 5, on waveforms: there is no per-bin mean/std, because every clip is already loudness-normalized. Training uses mixup, a 3-epoch warmup, then a cosine decay to the SWA learning rate, which then stays constant. Weight decay is not applied to biases, norms, or the sinc cutoffs, since it would pull every cutoff toward 0 Hz. `adapt_batchnorm` (AdaBN) works on the 1D BatchNorm layers.


# %%
# ------------------------------------------------------------
# training, evaluation, and inference
# ------------------------------------------------------------
def mixup(audio, labels):
    """Blend every clip with a random partner from the batch; blend the labels the same way."""
    if MIXUP_ALPHA <= 0:
        return audio, labels
    weight = torch.distributions.Beta(MIXUP_ALPHA, MIXUP_ALPHA).sample((audio.shape[0], 1))
    weight = weight.to(audio.device)
    partner = torch.randperm(audio.shape[0], device=audio.device)
    mixed = normalize_loudness(weight * audio + (1 - weight) * audio[partner])
    targets = weight[:, 0] * labels + (1 - weight[:, 0]) * labels[partner]
    return mixed, targets


def train_epoch(model, loader, optimizer, loss_function):
    """One epoch with augmentation + mixup. Accuracy counts the dominant clip's label."""
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for audio, labels in loader:
        audio, targets = mixup(augment_batch(audio.to(DEVICE)), labels.to(DEVICE))
        optimizer.zero_grad(set_to_none=True)
        logits = model(audio)
        loss = loss_function(logits, targets)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        total_loss += loss.item() * targets.size(0)
        correct += ((logits >= 0) == (targets >= 0.5)).sum().item()
        total += targets.size(0)
    return total_loss / total, correct / total


def evaluate(model, loader, loss_function):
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


def predict(model, audio, view=None):
    """Probabilities for one view; view = (speed, shift) or None."""
    model.eval()
    loader = DataLoader(TensorDataset(audio), batch_size=BATCH_SIZE, shuffle=False)
    predictions = []
    with torch.no_grad():
        for (batch,) in loader:
            batch = batch.to(DEVICE)
            if view is not None and tuple(view) != (1.0, 0):
                batch = transform_waveforms(batch, *view)
            predictions.extend(torch.sigmoid(model(batch)).cpu().numpy())
    return np.asarray(predictions)


def predict_tta(model, audio):
    return np.mean([predict(model, audio, view) for view in TTA_VIEWS], axis=0)


def adapt_batchnorm(model, audio):
    """AdaBN: copy of the model with BatchNorm statistics re-estimated on these clips."""
    adapted = copy.deepcopy(model)
    adapted.eval()
    for module in adapted.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.reset_running_stats()
            module.momentum = None
            module.train()
    with torch.no_grad():
        for (batch,) in DataLoader(TensorDataset(audio), batch_size=BATCH_SIZE, shuffle=False):
            adapted(batch.to(DEVICE))
    adapted.eval()
    return adapted


def make_loss_function(labels):
    class_counts = torch.bincount(labels.long(), minlength=2).float()
    return nn.BCEWithLogitsLoss(pos_weight=(class_counts[0] / class_counts[1]).to(DEVICE))


def make_optimizer(model, epochs):
    """AdamW (no decay on biases, norms, sinc cutoffs); warmup, cosine to the SWA rate, constant."""
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        (no_decay if parameter.ndim <= 1 or name.startswith("sinc.") else decay).append(parameter)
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
    labels = labels.numpy() if torch.is_tensor(labels) else labels
    return float(np.mean((probabilities >= threshold) == labels))


def log_loss(probabilities, labels):
    probabilities = np.clip(probabilities, 1e-6, 1 - 1e-6)
    return float(-np.mean(labels * np.log(probabilities) + (1 - labels) * np.log(1 - probabilities)))


def sinc_bands(model):
    low, high = model.sinc.cutoffs()
    return low.detach().cpu().numpy().ravel(), high.detach().cpu().numpy().ravel()


# %% [markdown]
# ## Load audio and plot the augmentation


# %%
# ------------------------------------------------------------
# load every split as loudness-normalized waveforms
# ------------------------------------------------------------
torch.manual_seed(SEED)
np.random.seed(SEED)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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
print(f"labelled {tuple(all_audio.shape)}, test {tuple(test_audio.shape)}")

plot_augmentation_examples(all_audio, all_labels, AUGMENTATION_PLOT)


# %% [markdown]
# ## Load the other ensemble members' predictions
#
# Checks that the labels, test order and folds match, then loads the out-of-fold (all 9000 clips) and test predictions of the try 8 CNN, the try 9 transformer and the try 7b SincNet, all with SWA + mixup.


# %%
# ------------------------------------------------------------
# out-of-fold and test probabilities of tries 8, 9 and 7b
# ------------------------------------------------------------
folds = make_folds(all_labels.numpy())
labels = all_labels.numpy()
try5_checkpoint = torch.load(TRY5_FOLD_MODEL, map_location="cpu", weights_only=False)
assert np.array_equal(try5_checkpoint["fold_indices"], folds[0]), "folds differ from tries 4-9"
del try5_checkpoint


def load_member(path):
    saved = np.load(path)
    assert np.array_equal(saved["labels"], labels), f"{path.name}: label order differs"
    assert list(saved["names"]) == list(test_names), f"{path.name}: test order differs"
    return saved


cnn_swa = load_member(CNN_SWA_PROBABILITIES)
transformer_swa = load_member(TRANSFORMER_SWA_PROBABILITIES)
sincnet_long = load_member(SINCNET_LONG_PROBABILITIES)
assert "SincNet" in str(sincnet_long["member_names"][2])
sincnet_long_out_of_fold = sincnet_long["out_of_fold"][2]

previous_members = {
    "CNN swa (try 8)": (cnn_swa["out_of_fold_swa"], cnn_swa["test_swa_tta"]),
    "transformer swa (try 9)": (transformer_swa["out_of_fold_swa"], transformer_swa["test_swa_tta"]),
    "SincNet swa (try 7b)": (sincnet_long_out_of_fold, sincnet_long["test"][2]),
}
print(f"out-of-fold, {len(labels)} clips, TTA   accuracy   log loss")
for name, (out_of_fold, test) in previous_members.items():
    print(f"  {name:<28} {accuracy(out_of_fold, labels):8.4f} {log_loss(out_of_fold, labels):10.4f}")


# %% [markdown]
# ## 5-fold cross-validation of the attention SincNet with SWA
#
# Same folds as tries 4 and 5. Each fold:
# 1. trains for 200 epochs with augmentation + mixup;
# 2. from epoch 161 on, adds the current weights to a running average (SWA);
# 3. recomputes the averaged model's BatchNorm statistics on the clean training clips;
# 4. predicts its 1800 held-out clips (TTA) and the test set with both the SWA model and the single best epoch (lowest validation loss).
#
# The held-out scores of the two can be compared directly. One caveat: the best epoch was *chosen* using those same held-out clips, so its score is slightly optimistic. SWA involves no such choice.
#
# With mixup, training loss can't go near 0, because blended targets like 0.3 can't be predicted exactly. Training accuracy counts the label of the dominant clip in each mix.


# %%
# ------------------------------------------------------------
# 5-fold CV of the attention SincNet with SWA + mixup, on the same folds
# ------------------------------------------------------------
from torch.optim.swa_utils import AveragedModel, update_bn

all_indices = np.arange(len(all_labels))
out_of_fold_variants = {variant: np.zeros(len(labels), dtype=np.float32)
                        for variant in ("swa", "best_epoch")}
test_predictions = {"swa_plain": [], "swa_tta": [], "swa_tta_adabn": [], "best_epoch_tta": []}
fold_histories, best_epochs, learned_bands = [], [], []
initial_bands = sinc_bands(SincNet())
start = time.time()
print(f"{FOLDS}-fold CV on {len(all_labels)} clips; "
      f"{EPOCHS} epochs per fold, averaging epochs {SWA_START + 1}-{EPOCHS}")

for fold_number, fold_indices in enumerate(folds, start=1):
    torch.manual_seed(SEED + fold_number)
    training_indices = np.setdiff1d(all_indices, fold_indices)
    loss_function = make_loss_function(all_labels[training_indices])
    training_loader = DataLoader(
        TensorDataset(all_audio[training_indices], all_labels[training_indices]),
        batch_size=BATCH_SIZE, shuffle=True,
    )
    clean_training_loader = DataLoader(          # BatchNorm statistics for the SWA model
        TensorDataset(all_audio[training_indices]), batch_size=BATCH_SIZE, shuffle=False,
    )
    fold_loader = DataLoader(
        TensorDataset(all_audio[fold_indices], all_labels[fold_indices]),
        batch_size=BATCH_SIZE, shuffle=False,
    )

    model = SincNet().to(DEVICE)
    swa_model = AveragedModel(model)
    optimizer, scheduler = make_optimizer(model, EPOCHS)
    history = new_history()
    best_loss, best_epoch, best_state = float("inf"), 0, None
    print(f"\nfold {fold_number}/{FOLDS}")

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_accuracy = train_epoch(model, training_loader, optimizer, loss_function)
        valid_loss, valid_accuracy = evaluate(model, fold_loader, loss_function)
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
    swa_loss, swa_accuracy = evaluate(averaged, fold_loader, loss_function)
    model.load_state_dict(best_state)            # model = single best epoch from here on

    torch.save(
        {"swa_state": averaged.state_dict(), "best_epoch_state": best_state,
         "best_epoch": best_epoch, "fold_indices": fold_indices, "architecture": "SincNet"},
        OUTPUT_DIR / f"sincnet_attention_fold_model_{fold_number}.pt",
    )
    out_of_fold_variants["swa"][fold_indices] = predict_tta(averaged, all_audio[fold_indices])
    out_of_fold_variants["best_epoch"][fold_indices] = predict_tta(model, all_audio[fold_indices])
    test_predictions["swa_plain"].append(predict(averaged, test_audio))
    test_predictions["swa_tta"].append(predict_tta(averaged, test_audio))
    test_predictions["swa_tta_adabn"].append(
        predict_tta(adapt_batchnorm(averaged, test_audio), test_audio))
    test_predictions["best_epoch_tta"].append(predict_tta(model, test_audio))
    learned_bands.append(sinc_bands(averaged))
    fold_histories.append(history)
    best_epochs.append(best_epoch)

    fold_labels = labels[fold_indices]
    held_out = lambda values: accuracy(values[fold_indices], fold_labels)
    print(f"fold {fold_number}: best single epoch {best_epoch} (val loss {best_loss:.4f}) | "
          f"SWA val loss {swa_loss:.4f}, acc {swa_accuracy:.4f}")
    print(f"  held-out accuracy with TTA: SWA {held_out(out_of_fold_variants['swa']):.4f}, "
          f"best epoch {held_out(out_of_fold_variants['best_epoch']):.4f}, "
          f"try 7b SincNet (no attention) {held_out(sincnet_long_out_of_fold):.4f} | "
          f"{time.time() - start:.0f}s")

print(f"\nbest single epochs per fold: {best_epochs}")
print(f"attention SincNet out-of-fold, all {len(labels)} clips, TTA   accuracy   log loss")
for variant, values in out_of_fold_variants.items():
    note = "  (epoch chosen on these clips: slightly optimistic)" if variant == "best_epoch" else ""
    print(f"  {variant:<32} {accuracy(values, labels):23.4f} {log_loss(values, labels):10.4f}{note}")
print(f"  {'try 7b SincNet (no attention)':<32} {accuracy(sincnet_long_out_of_fold, labels):23.4f} "
      f"{log_loss(sincnet_long_out_of_fold, labels):10.4f}")

assert SINCNET_VARIANT in out_of_fold_variants, f"unknown SINCNET_VARIANT {SINCNET_VARIANT!r}"
sinc_out_of_fold = out_of_fold_variants[SINCNET_VARIANT]
print(f"\nensemble member: attention SincNet '{SINCNET_VARIANT}'")
print("attention SincNet 5-fold ensemble, predicted mask fraction on test:")
for variant, values in test_predictions.items():
    print(f"  {variant:<15} {np.mean(np.mean(values, axis=0) >= 0.5):.3f}")

plot_histories(
    fold_histories,
    (("train", "train (augmented + mixup)", TRAIN_COLOR),
     ("validation", "validation fold", VALIDATION_COLOR)),
    f"SincNet with attention, SWA + mixup: 5-fold cross-validation on all {len(labels)} labelled clips",
    SINCNET_CV_PLOT,
    marker_epoch=SWA_START,
    marker_label=f"weight averaging starts after epoch {SWA_START}",
)


# %% [markdown]
# ## What the sinc filters and the attentive pooling learned
#
# Left: the pass band of each of the 80 filters, before training (gray, mel spacing) and after training (blue, last fold's SWA model). Right: how many filters have their center in each 500 Hz band, before training and averaged over the 5 trained folds. If the blue line rises above the gray one somewhere, the network moved filters there to get finer frequency detail in that range.
#
# Below that: four clips held out from the last fold, with the weight the attentive pooling gives each of the 62 time steps (averaged over channels). If it works as intended, the weight should sit on speech and avoid silence.


# %%
plot_learned_filters(initial_bands, learned_bands, FILTER_PLOT)


def plot_pooling_attention(model, audio, labels, indices, file_path):
    """Held-out clips: waveform envelope and the pooling weight per time step (mean over channels)."""
    generator = np.random.default_rng(SEED)
    fold_labels = labels[indices]
    chosen = [int(index) for label in (0, 1)
              for index in generator.choice(indices[fold_labels == label], 2, replace=False)]
    model.eval()
    with torch.no_grad():
        logits, weights = model(audio[chosen].to(DEVICE), return_attention=True)
    probabilities = torch.sigmoid(logits).cpu().numpy()
    weights = weights.mean(dim=1).cpu().numpy()                 # (clips, steps)
    steps = weights.shape[1]
    figure, axes = plt.subplots(2, len(chosen), figsize=(18, 5.5), sharex=True,
                                constrained_layout=True, gridspec_kw={"height_ratios": (2, 1)})
    for column, index in enumerate(chosen):
        top, bottom = axes[0, column], axes[1, column]
        clip = audio[index].numpy()
        top.plot(np.arange(len(clip)) / SAMPLE_RATE, clip, color="#666666", linewidth=0.4)
        class_name = "mask" if labels[index] == 1 else "no mask"
        top.set_title(f"clip {index} ({class_name})\nP(mask) = {probabilities[column]:.2f}", fontsize=10)
        centers = (np.arange(steps) + 0.5) / steps
        bottom.bar(centers, weights[column], width=0.8 / steps, color=TRAIN_COLOR)
        bottom.axhline(1 / steps, color="#666666", linestyle=":", linewidth=1)
        bottom.set_xlabel("time (s)")
        for axis in (top, bottom):
            for side in ("top", "right"):
                axis.spines[side].set_visible(False)
    axes[0, 0].set_ylabel("waveform")
    axes[1, 0].set_ylabel("pooling weight")
    figure.suptitle("Attentive pooling on held-out clips, last fold's SWA model "
                    "(dotted line = equal weight for every step)", fontsize=13)
    figure.savefig(file_path, dpi=130)
    plt.show()


plot_pooling_attention(averaged, all_audio, labels, fold_indices, POOLING_PLOT)


# %% [markdown]
# ## The two submissions
#
# `submission13.csv`: the attention SincNet alone (5 folds averaged, `SINCNET_VARIANT`, TTA), thresholded at 0.5.
#
# `submission14.csv`: weighted average (`ENSEMBLE_WEIGHTS`, 1/4 each) of the try 8 CNN, the try 9 transformer, the try 7b SincNet and the attention SincNet, thresholded at 0.5.
#
# Printed first: each member's out-of-fold accuracy and log loss on all 9000 clips, then, for every pair, how often they disagree and how correlated their errors are. The weight table shows a few reference combinations (including submission 11's 3-model ensemble) and the 5 best weightings on a 0.1 grid, by out-of-fold log loss. It's for information only, unless `ENSEMBLE_WEIGHTS = "auto"`; out-of-fold scores come from seen speakers, so small differences are weak evidence for the test set.


# %%
# ------------------------------------------------------------
# write submission13.csv (attention SincNet) and submission14.csv (4-model ensemble)
# ------------------------------------------------------------
sinc_test = {variant: np.mean(values, axis=0) for variant, values in test_predictions.items()}
sinc_member_test = sinc_test[f"{SINCNET_VARIANT}_tta"]
members = dict(previous_members)
members[f"attention SincNet {SINCNET_VARIANT} (try 11)"] = (sinc_out_of_fold, sinc_member_test)
names = list(members)
out_of_fold = np.stack([members[name][0] for name in names])     # (4, clips)
test = np.stack([members[name][1] for name in names])
count = len(names)

print(f"{'member':<38} OOF accuracy   OOF log loss   test mask fraction")
for name, oof, tst in zip(names, out_of_fold, test):
    print(f"  {name:<36} {accuracy(oof, labels):12.4f} {log_loss(oof, labels):14.4f} "
          f"{np.mean(tst >= 0.5):20.3f}")

wrong = (out_of_fold >= 0.5) != labels
print(f"\n{'pair':<70} disagree   both wrong   error corr.")
for first in range(count):
    for second in range(first + 1, count):
        pair = f"{names[first]} / {names[second]}"
        print(f"  {pair:<68} {np.mean(wrong[first] != wrong[second]):7.1%} "
              f"{np.mean(wrong[first] & wrong[second]):11.1%} "
              f"{np.corrcoef(wrong[first], wrong[second])[0, 1]:12.2f}")

grid = [np.array((a, b, c, 10 - a - b - c)) / 10
        for a in range(11) for b in range(11 - a) for c in range(11 - a - b)]
scores = [(log_loss(w @ out_of_fold, labels), w) for w in grid]
references = {
    "submission 11 (3 models, 1/3 each)": np.array((1, 1, 1, 0)) / 3,
    "equal quarters": np.full(4, 0.25),
    "attention SincNet replaces try 7b": np.array((1, 1, 0, 1)) / 3,
    "both SincNets only": np.array((0, 0, 0.5, 0.5)),
    "attention SincNet alone": np.array((0, 0, 0, 1.0)),
}
rows = list(references.items())
rows += [(f"best #{rank}", w) for rank, (_, w) in enumerate(sorted(scores, key=lambda s: s[0])[:5], start=1)]
print(f"\n{'weights (CNN, transformer, SincNet 7b, attention SincNet)':<64} OOF log loss   OOF accuracy   test mask fraction")
for name, w in rows:
    label = f"{name} {tuple(float(x) for x in np.round(w, 2))}"
    print(f"  {label:<62} {log_loss(w @ out_of_fold, labels):12.4f} "
          f"{accuracy(w @ out_of_fold, labels):14.4f} {np.mean(w @ test >= 0.5):20.3f}")

if ENSEMBLE_WEIGHTS == "auto":
    weights = min(scores, key=lambda s: s[0])[1]
else:
    weights = np.asarray(ENSEMBLE_WEIGHTS, dtype=float)
    assert weights.shape == (count,) and abs(weights.sum() - 1) < 1e-6 and (weights >= 0).all(), \
        f"ENSEMBLE_WEIGHTS must be 'auto' or {count} non-negative numbers summing to 1"
ensemble_test = weights @ test
submission = (ensemble_test >= 0.5).astype(int)
sincnet_only = (sinc_member_test >= 0.5).astype(int)


def write_submission(path, values):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("name", "label"))
        writer.writerows(zip(test_names, values))


write_submission(SUBMISSION_FILE, submission)
write_submission(SINCNET_ONLY_SUBMISSION_FILE, sincnet_only)
np.savez(
    SINCNET_PROBABILITIES, names=np.asarray(test_names), labels=labels,
    **{f"out_of_fold_{variant}": values for variant, values in out_of_fold_variants.items()},
    **{f"test_{variant}": values for variant, values in sinc_test.items()},
    member_names=np.asarray(names), weights=weights, members_out_of_fold=out_of_fold,
    members_test=test, ensemble_test=ensemble_test,
)

print(f"\nsaved {SINCNET_ONLY_SUBMISSION_FILE.name}: attention SincNet '{SINCNET_VARIANT}' alone, "
      f"mask fraction {sincnet_only.mean():.3f}")
print(f"saved {SUBMISSION_FILE.name}: weights "
      f"{', '.join(f'{n} {w:.2f}' for n, w in zip(names, weights))} "
      f"({'auto' if ENSEMBLE_WEIGHTS == 'auto' else 'fixed'}), mask fraction {submission.mean():.3f} "
      f"(labelled data: {labels.mean():.3f})")
for description, path in COMPARE_SUBMISSIONS.items():
    if not path.exists():
        print(f"{path.name} not found, skipped")
        continue
    with path.open(encoding="utf-8") as file:
        other = {row["name"]: int(row["label"]) for row in csv.DictReader(file)}
    other = np.array([other[name] for name in test_names])
    print(f"vs {description}: {SINCNET_ONLY_SUBMISSION_FILE.name} changes "
          f"{int((sincnet_only != other).sum())}, {SUBMISSION_FILE.name} changes "
          f"{int((submission != other).sum())} of {len(submission)} labels")

plot_model_agreement(
    sincnet_long_out_of_fold, sinc_out_of_fold, all_labels,
    "try 7b SincNet (no attention)", f"attention SincNet ({SINCNET_VARIANT})", AGREEMENT_PLOT,
)
