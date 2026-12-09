# Converted from mask_detection_sincnet_single.ipynb (try 6).
# Writes submission6.csv.
#
# Every "# %%" line starts one notebook cell, in the notebook's order; "# %% [markdown]"
# cells hold the notebook's markdown text as comments. The code of every cell is the
# notebook's code, unchanged. The only addition is the block right below.
#
# Run it from the repository root, or from any folder inside it (the code finds the
# root by looking for train.txt):
#     python scripts/try06_mask_detection_sincnet_single.py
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
# # Surgical mask detection: try 6, SincNet on raw audio + 3-model ensemble (single run)
#
# | try | method | public test |
# |---|---|---|
# | 1 | 5-fold CNN ensemble | 0.757 |
# | 2 | single CNN, 300 + 100 epochs | 0.730 |
# | 3 | 5-fold + SpecAugment + weight decay 1e-3 | 0.744 |
# | 4 | 5-fold, 128 mels, speaker/channel augmentation, TTA | 0.759 |
# | 5 | try 4 CNN + CNN-transformer, averaged 50/50 | **0.770** |
#
# Try 5 worked because its two models make different mistakes: out-of-fold, they disagree on 14% of clips, and the correlation between their errors is only 0.45. Try 6 adds a third model that gets as far from the mel spectrogram as possible without pretraining: **it reads the raw waveform**.
#
# ### SincNet
# A normal 1D CNN on audio learns every value of its first-layer filters freely. With only 9000 clips, those filters come out noisy. In SincNet (Ravanelli & Bengio, 2018), **every first-layer filter is a band-pass filter described by just two learnable numbers, its low and high cutoff frequencies.** The filter's shape is the difference of two sinc functions, smoothed with a Hamming window. Training moves the cutoffs, so the network learns its own filterbank instead of using the fixed mel scale. It could, for example, place more, narrower filters at 3–8 kHz, where a mask muffles the voice.
#
# Everything here is implemented from scratch in plain PyTorch, with randomly initialized weights. Nothing is pretrained, and no audio library or published SincNet code is used. The filters start on a mel spacing, a starting point, not learned weights.
#
# ### Network (one 1-second clip = 16000 samples)
# | stage | output |
# |---|---|
# | SincConv: 80 learnable band-pass filters, 251 taps (15.7 ms) | 80 × 16000 |
# | max-pool 4, BatchNorm, LeakyReLU | 80 × 4000 |
# | residual 1D block → 64 channels, kernel 5, pool 4 | 64 × 1000 |
# | residual 1D block → 128, kernel 5, pool 4 | 128 × 250 |
# | residual 1D block → 128, kernel 3, pool 2 | 128 × 125 |
# | residual 1D block → 256, kernel 3, pool 2 | 256 × 62 |
# | statistics pooling: mean and standard deviation over time | 512 |
# | dropout 0.35, linear → 128, LeakyReLU, dropout, linear → 1 | 1 |
#
# ### Augmentation, on the waveform
# The same ideas as try 4, done on audio. One FFT step applies all the frequency-domain changes, then the clip is resampled:
# * **speed change** 0.88–1.12×: changes tempo *and* pitch together, like a faster or slower speaker with a different voice, combining try 4's time stretch and frequency warp;
# * **time shift** up to ±80 ms;
# * **random spectral tilt + smooth EQ**, on a mel-scaled frequency axis as in try 4 (simulates different microphones and channels);
# * **frequency mask** (one random band zeroed) and **time mask** (up to 100 ms of silence), the SpecAugment equivalents.
#
# The resampling is band-limited: the FFT upsamples 4× before interpolating. Plain linear interpolation at 16 kHz would muffle high frequencies, which is exactly the mask cue.
#
# Every clip is DC-removed and normalized to unit RMS (overall loudness), both when loaded and after augmentation.
#
# ### Training and ensemble
# SincNet is trained **once**, on `train.txt`, and validated on `validation.txt`, with early stopping on validation loss. 5-fold CV would take 5 times as long.
#
# The submission gives each of the three models an equal **1/3 share**: the average of try 4's CNN, try 5's CNN + transformer, and SincNet, all with TTA. Try 5 saved out-of-fold predictions for every labelled clip, so all three models have held-out predictions for the 1000 `validation.txt` clips. Those are used to compare the models and see how often they disagree.
#
# **Speed.** The sinc layer applies its 80 filters with an FFT instead of a direct convolution. The output is identical, but it's ~16× faster on the GPU: a 251-tap convolution over 16000 samples is a very slow case for cuDNN.


# %%
"""Train a SincNet-style CNN on raw audio and ensemble it with tries 4 and 5."""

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
SUBMISSION_FILE = ROOT_DIR / "submission6.csv"

# try 5 outputs (must exist: run mask_detection_transformer.ipynb first)
TRY5_PROBABILITIES = OUTPUT_DIR / "ensemble_probabilities.npz"

# try 6 outputs
AUGMENTATION_PLOT = OUTPUT_DIR / "sincnet_augmentation_examples.png"
SINCNET_TRAINING_PLOT = OUTPUT_DIR / "sincnet_train_validation.png"
SINCNET_MODEL = OUTPUT_DIR / "sincnet_model.pt"
FILTER_PLOT = OUTPUT_DIR / "sincnet_learned_filters.png"
AGREEMENT_PLOT = OUTPUT_DIR / "sincnet_vs_try5.png"
SINCNET_PROBABILITIES = OUTPUT_DIR / "sincnet_probabilities.npz"

# ensemble weights (try 4 CNN, try 5 CNN + transformer, SincNet), summing to 1
ENSEMBLE_WEIGHTS = (1 / 3, 1 / 3, 1 / 3)

# audio
SAMPLE_RATE = 16_000
SAMPLES = SAMPLE_RATE        # every clip is cut / padded to 1 s

# model
SINC_FILTERS = 80
SINC_KERNEL = 251            # taps (odd), 15.7 ms
SINC_MIN_LOW_HZ = 30
SINC_MIN_BAND_HZ = 50
DROPOUT = 0.35

# training
BATCH_SIZE = 64
EPOCHS = 100                  # max epochs
EARLY_STOPPING = 100          # patience on validation loss
LEARNING_RATE = 1e-3         # peak, after warmup; cosine -> MIN_LEARNING_RATE
MIN_LEARNING_RATE = 1e-5
WARMUP_EPOCHS = 3
WEIGHT_DECAY = 5e-4          # as try 4; not applied to biases, norms or the sinc cutoffs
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
# ## SincNet, written from scratch
#
# `SincConv` builds its 80 kernels on every forward pass from the learned cutoffs. A band-pass filter from `low` to `high` Hz, sampled at time `t`, is
#
# $$h(t) = \frac{\sin(2\pi f_{high} t) - \sin(2\pi f_{low} t)}{\pi t},$$
#
# the difference between two ideal low-pass (sinc) filters. It is multiplied by a Hamming window, so the 251-tap version doesn't ripple, and divided by its center value, as in the original SincNet. Narrow filters therefore have a higher gain; the BatchNorm right after the layer evens out the 80 output levels. The cutoffs are stored in kHz. Adam moves each parameter by roughly the learning rate per step, so in Hz they would barely move. In kHz they can move by a few hundred Hz over training.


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
        self.activation = nn.LeakyReLU(0.01, inplace=True)
        self.pool = nn.MaxPool1d(pool)

    def forward(self, inputs):
        return self.pool(self.activation(self.convolutions(inputs) + self.skip(inputs)))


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
        self.head = nn.Sequential(
            nn.Dropout(DROPOUT), nn.Linear(2 * 256, 128), nn.LeakyReLU(0.01, inplace=True),
            nn.Dropout(DROPOUT), nn.Linear(128, 1),
        )

    def forward(self, audio):                                    # (batch, samples)
        if audio.dim() == 2:
            audio = audio.unsqueeze(1)
        features = self.blocks(self.after_sinc(self.sinc(audio)))
        pooled = torch.cat((features.mean(dim=2), features.std(dim=2)), dim=1)
        return self.head(pooled).squeeze(1)


print(f"SincNet: {sum(p.numel() for p in SincNet().parameters()):,} parameters "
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
                         label="learned")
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
                   label="learned" if len(learned) == 1 else f"learned (mean of {len(learned)} runs)")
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
    axis.set_title(f"Held-out predictions on {len(labels)} clips (correlation {correlation:.2f})\n"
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
                      linewidth=2, label=label if len(histories) == 1 else f"{label} (mean of {len(histories)})")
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
# The same loop as tries 4 and 5, on waveforms: there is no per-bin mean/std, because every clip is already loudness-normalized. Training uses a 3-epoch warmup, then cosine decay. Weight decay is not applied to biases, norms, or the sinc cutoffs, since it would pull every cutoff toward 0 Hz. `adapt_batchnorm` (AdaBN) works on the 1D BatchNorm layers.


# %%
# ------------------------------------------------------------
# training, evaluation, and inference
# ------------------------------------------------------------
def train_epoch(model, loader, optimizer, loss_function):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for audio, labels in loader:
        audio = augment_batch(audio.to(DEVICE))
        labels = labels.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        logits = model(audio)
        loss = loss_function(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += ((logits >= 0) == labels.bool()).sum().item()
        total += labels.size(0)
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
    """AdamW (no decay on biases, norms, sinc cutoffs); linear warmup, then cosine."""
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        (no_decay if parameter.ndim <= 1 or name.startswith("sinc.") else decay).append(parameter)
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
# ## Load the try 4 and try 5 predictions
#
# Checks that the label and test order match try 5, before training starts.


# %%
# ------------------------------------------------------------
# out-of-fold and test probabilities of tries 4 and 5
# ------------------------------------------------------------
labels = all_labels.numpy()
training_indices = np.arange(len(train_labels))                    # train.txt
validation_indices = np.arange(len(train_labels), len(labels))     # validation.txt
previous = np.load(TRY5_PROBABILITIES)
assert np.array_equal(previous["labels"], labels), "label order differs from try 5"
assert list(previous["names"]) == list(test_names), "test order differs from try 5"

previous_members = {
    "CNN (try 4)": (previous["cnn_out_of_fold"], previous["cnn_test"]),
    "CNN+transformer (try 5)": (previous["transformer_out_of_fold"], previous["transformer_test_tta"]),
}
validation_labels_np = labels[validation_indices]
for name, (out_of_fold, test) in previous_members.items():
    print(f"{name:<24} accuracy on the {len(validation_indices)} validation.txt clips (held out "
          f"in CV) {accuracy(out_of_fold[validation_indices], validation_labels_np):.4f}")
try5_submission = (previous["ensemble_test"] >= 0.5).astype(int)


# %% [markdown]
# ## Train SincNet on train.txt, validate on validation.txt
#
# One run with early stopping on validation loss (patience 15). The best weights predict the validation clips with TTA, and the test set three ways: plain, TTA, and TTA after AdaBN. The model is saved as `sincnet_model.pt`.
#
# Training accuracy is measured on augmented clips, so it reads lower than accuracy on clean clips would.


# %%
# ------------------------------------------------------------
# single SincNet run
# ------------------------------------------------------------
torch.manual_seed(SEED)
loss_function = make_loss_function(all_labels[training_indices])
training_loader = DataLoader(
    TensorDataset(all_audio[training_indices], all_labels[training_indices]),
    batch_size=BATCH_SIZE, shuffle=True,
)
validation_loader = DataLoader(
    TensorDataset(all_audio[validation_indices], all_labels[validation_indices]),
    batch_size=BATCH_SIZE, shuffle=False,
)

initial_bands = sinc_bands(SincNet())
model = SincNet().to(DEVICE)
optimizer, scheduler = make_optimizer(model, EPOCHS)
history = new_history()
best_loss, best_epoch, best_state, stale_epochs = float("inf"), 0, None, 0
start = time.time()
print(f"training on {len(training_indices)} clips, validating on {len(validation_indices)}")

for epoch in range(1, EPOCHS + 1):
    train_loss, train_accuracy = train_epoch(model, training_loader, optimizer, loss_function)
    valid_loss, valid_accuracy = evaluate(model, validation_loader, loss_function)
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
        print(f"early stop: no validation improvement for {EARLY_STOPPING} epochs")
        break

model.load_state_dict(best_state)
torch.save({"model_state": best_state, "best_epoch": best_epoch, "architecture": "SincNet"},
           SINCNET_MODEL)
sinc_validation = predict_tta(model, all_audio[validation_indices])
sinc_test = {
    "plain": predict(model, test_audio),
    "tta": predict_tta(model, test_audio),
    "tta_adabn": predict_tta(adapt_batchnorm(model, test_audio), test_audio),
}
learned_bands = [sinc_bands(model)]

print(f"\nbest val loss {best_loss:.4f} at epoch {best_epoch}; "
      f"validation accuracy with TTA {accuracy(sinc_validation, validation_labels_np):.4f}")
print("SincNet predicted mask fraction on test:")
for variant, values in sinc_test.items():
    print(f"  {variant:<10} {np.mean(values >= 0.5):.3f}")

plot_histories(
    [history],
    (("train", "train (augmented)", TRAIN_COLOR),
     ("validation", "validation.txt", VALIDATION_COLOR)),
    f"SincNet: trained on {len(training_indices)} clips, validated on {len(validation_indices)}",
    SINCNET_TRAINING_PLOT,
    marker_epoch=best_epoch,
    marker_label=f"best epoch ({best_epoch})",
)


# %% [markdown]
# ## What the sinc filters learned
#
# Left: the pass band of each of the 80 filters, before training (gray, mel spacing) and after training (blue). Right: how many filters have their center in each 500 Hz band, before and after training. If the blue line rises above the gray one somewhere, the network moved filters there to get finer frequency detail in that range.


# %%
plot_learned_filters(initial_bands, learned_bands, FILTER_PLOT)


# %% [markdown]
# ## 3-model ensemble and submission
#
# `submission6.csv` gives each model a 1/3 share: the probabilities of try 4's CNN, try 5's CNN + transformer, and SincNet, all with TTA, are averaged and thresholded at 0.5. With probabilities, a confident model can outvote two unsure ones; the cell also prints how many labels a plain 2-of-3 majority vote would change.
#
# The comparison uses the 1000 `validation.txt` clips. None of the three models trained on them: tries 4 and 5 predicted them as held-out clips in CV, and SincNet as its validation set. One caveat: tries 4 and 5 trained on 7200 clips per fold, SincNet on 8000. The validation clips also come from speakers the models have heard, so all these numbers are relative.


# %%
# ------------------------------------------------------------
# compare the three models on validation.txt, write submission6.csv
# ------------------------------------------------------------
members = dict(previous_members)
names = list(members)
validation_probabilities = np.stack(
    [members[name][0][validation_indices] for name in names] + [sinc_validation])
names.append("SincNet (try 6)")
test = np.stack([members[name][1] for name in names[:2]] + [sinc_test["tta"]])
weights = np.asarray(ENSEMBLE_WEIGHTS, dtype=float)
assert weights.shape == (3,) and abs(weights.sum() - 1) < 1e-6 and (weights >= 0).all(), \
    "ENSEMBLE_WEIGHTS must be 3 non-negative numbers summing to 1"

y = validation_labels_np
print(f"validation.txt, {len(y)} clips, TTA         accuracy   log loss")
for name, values in zip(names, validation_probabilities):
    print(f"  {name:<30} {accuracy(values, y):8.4f} {log_loss(values, y):10.4f}")
for name, w in (("try 5 ensemble (50/50)", np.array((0.5, 0.5, 0.0))),
                (f"try 6 ensemble {tuple(np.round(weights, 2))}", weights)):
    values = w @ validation_probabilities
    print(f"  {name:<30} {accuracy(values, y):8.4f} {log_loss(values, y):10.4f}")

wrong = (validation_probabilities >= 0.5) != y
print("\npair                                              disagree   both wrong   error corr.")
for first in range(3):
    for second in range(first + 1, 3):
        pair = f"{names[first]} / {names[second]}"
        print(f"  {pair:<48} {np.mean(wrong[first] != wrong[second]):7.1%} "
              f"{np.mean(wrong[first] & wrong[second]):11.1%} "
              f"{np.corrcoef(wrong[first], wrong[second])[0, 1]:12.2f}")

ensemble_test = weights @ test
submission = (ensemble_test >= 0.5).astype(int)
majority_vote = ((test >= 0.5).sum(axis=0) >= 2).astype(int)

with SUBMISSION_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(("name", "label"))
    writer.writerows(zip(test_names, submission))
np.savez(
    SINCNET_PROBABILITIES, names=np.asarray(test_names), weights=weights,
    member_names=np.asarray(names), validation_indices=validation_indices,
    validation_probabilities=validation_probabilities, test=test, ensemble_test=ensemble_test,
    **{f"sincnet_test_{variant}": values for variant, values in sinc_test.items()},
)

print(f"\nsaved {SUBMISSION_FILE.name}: weights {dict(zip(names, np.round(weights, 2)))}")
print(f"mask fraction {submission.mean():.3f} (labelled data: {labels.mean():.3f})")
print(f"labels changed vs submission5: {int((submission != try5_submission).sum())} of {len(submission)}")
print(f"labels where a 2-of-3 majority vote would differ: {int((submission != majority_vote).sum())}")

plot_model_agreement(
    validation_probabilities[:2].mean(axis=0), sinc_validation, torch.from_numpy(y),
    "try 5 ensemble (CNN + transformer)", "SincNet", AGREEMENT_PLOT,
)
