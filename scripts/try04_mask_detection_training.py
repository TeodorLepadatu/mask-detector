import matplotlib

matplotlib.use("Agg")     # figures are saved to files, never shown in a window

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



# --- paths and training settings ---
# the repository root is the first folder (here or above) that holds train.txt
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

SUBMISSION_FILE = ROOT_DIR / "submissions" / "submission4.csv"
# which inference variant goes into SUBMISSION_FILE:
# "plain" | "tta" | "tta_adabn" | "tta_adabn_prior"
SUBMISSION_VARIANT = "tta"

AUGMENTATION_PLOT = OUTPUT_DIR / "augmentation_examples.png"
EQ_PLOT = OUTPUT_DIR / "eq_curves.png"
CV_PLOT = OUTPUT_DIR / "cv_train_validation.png"
TEST_PROBABILITIES = OUTPUT_DIR / "test_probabilities.npz"

# features
SAMPLE_RATE = 16_000  # every clip is 1 s of 16 kHz audio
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
SEED = 42                    # fixes the split into folds (the same in every script); nothing else is seeded
SPEED_RANGE = (0.85, 1.15)   # time stretch
MAX_SHIFT = 8                # time shift, frames
WARP_RANGE = (0.90, 1.10)    # frequency warp (VTLP): simulates a different vocal tract
TILT_RANGE = 1.0             # max edge-to-edge spectral tilt, natural-log units (~4.3 dB)
EQ_AMPLITUDE = 0.3           # max amplitude of the smooth random EQ curve (~1.3 dB)
FREQ_MASKS, FREQ_MASK_WIDTH = 1, 12   # SpecAugment (milder than try 3)
TIME_MASKS, TIME_MASK_WIDTH = 1, 10

# test-time augmentation views: (speed, shift, frequency warp)
TTA_VIEWS = [
    (1.00, 0, 1.00),  # the clip as it is
    (1.00, -4, 1.00), (1.00, 4, 1.00),  # shifted by 40 ms either way
    (0.95, 0, 1.00), (1.05, 0, 1.00),  # 5% slower or faster
    (1.00, 0, 0.96), (1.00, 0, 1.04),  # voice 4% lower or higher
]

# Series colors: training = blue, validation / held-out = orange.
TRAIN_COLOR = "#257de0"
VALIDATION_COLOR = "#f47230"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(DEVICE)



# --- read manifests and convert audio into mel-spectrograms ---
def read_manifest(path, has_labels):
    # file names (and their 0/1 labels) from a manifest: train.txt lines are "name.wav,label",
    # test.txt lines are just "name.wav"
    names, labels = [], []
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        for row in csv.reader(file):
            if not row:
                continue                      # blank line at the end of the file
            names.append(row[0].strip())
            if has_labels:
                labels.append(int(row[1]))
    return names, np.asarray(labels, dtype=np.int64) if has_labels else None


def load_audio(path):
    # vars:
    #   wf = the opened wav file
    #   n_channels = 1 = mono, 2 = stereo
    #   sr = samples per second of this file (should be 16000 anyway)
    #   t_old = time in seconds of every original sample
    #   n_new = how many samples the clip has at 16 kHz
    #   t_new = time in seconds of every new sample
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sr = wf.getframerate()
        # 16-bit PCM samples, scaled to [-1, 1)
        audio = np.frombuffer(
            wf.readframes(wf.getnframes()), dtype="<i2"
        ).astype(np.float32) / 32768.0
    # stereo is averaged to mono
    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1)

    # other sample rates are resampled by linear interpolation
    if sr != SAMPLE_RATE:
        t_old = np.arange(audio.size) / sr
        n_new = round(audio.size * SAMPLE_RATE / sr)
        t_new = np.arange(n_new) / SAMPLE_RATE
        audio = np.interp(t_new, t_old, audio).astype(np.float32)

    # cut or zero-pad to exactly one second, so every clip has the same size
    if audio.size > SAMPLE_RATE:
        audio = audio[:SAMPLE_RATE]
    elif audio.size < SAMPLE_RATE:
        audio = np.pad(audio, (0, SAMPLE_RATE - audio.size))
    return audio.astype(np.float32)


# mel filterbank. took me a while to get this one: each row is a triangle over the fft bins,
# and the triangles get wider for higher frequencies because of the log in the mel formula.
# (if I forget again: plot filters[5] and filters[60])
def make_mel_filterbank():
    # mel scale: m = 2595 log10(1 + f / 700). The bands are equally spaced in mel, so they are
    # narrow at low frequencies and wide at high ones, roughly like human hearing
    # vars:
    #   top_mel = the nyquist frequency (8 kHz) converted to mel
    #   mel_pts = band edges, evenly spaced in mel
    #   hz_pts = the same edges back in Hz (so NOT evenly spaced anymore)
    #   fft_freqs = the frequency in Hz of every fft bin
    #   fbank = the filterbank matrix, one row (triangle) per mel band
    #   i = which mel band
    #   up = left side of the triangle
    #   down = right side of the triangle
    top_mel = 2595.0 * np.log10(1.0 + (SAMPLE_RATE / 2) / 700.0)
    mel_pts = np.linspace(0.0, top_mel, MEL_BINS + 2)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    fft_freqs = np.linspace(0.0, SAMPLE_RATE / 2, FFT_SIZE // 2 + 1)
    fbank = np.zeros((MEL_BINS, len(fft_freqs)), dtype=np.float32)
    # print(fbank.shape, fbank.max())

    # each filter is a triangle that rises from one band edge to the centre and falls to the next
    for i in range(MEL_BINS):
        low, center, high = hz_pts[i : i + 3]
        up = (fft_freqs - low) / max(center - low, 1e-12)
        down = (high - fft_freqs) / max(high - center, 1e-12)
        fbank[i] = np.maximum(0.0, np.minimum(up, down))

    return fbank


# reflect padding so the first frame isn't half zeros (I think that's the reason everyone does it)
# rfft only returns FFT_SIZE // 2 + 1 bins, the other half is a mirror image for real signals
# the hann window fades each frame in/out, otherwise the hard cut at the edges adds fake frequencies
def make_spectrogram(audio, filters):
    # pad by half a window so the first and last frames are centred on the clip's ends
    # vars:
    #   pad = half a window, added at both ends
    #   fft_out = complex fft of every frame (magnitude AND phase per bin)
    #   pow_spec = |fft|^2 = energy per frequency bin, phase thrown away
    #   mel_energy = energy summed inside each mel triangle
    pad = FFT_SIZE // 2
    audio = np.pad(audio, (pad, pad), mode="reflect")
    # overlapping windows of FFT_SIZE samples, one every HOP_SIZE samples
    frames = np.lib.stride_tricks.sliding_window_view(audio, FFT_SIZE)[::HOP_SIZE]
    # Hann window against spectral leakage, then the FFT
    fft_out = np.fft.rfft(frames * np.hanning(FFT_SIZE), axis=1)
    pow_spec = fft_out.real**2 + fft_out.imag**2
    # print(pow_spec.shape)  # (frames, fft bins)
    mel_energy = pow_spec @ filters.T  # power summed inside each mel band
    # log compresses the huge range of power values; the floor avoids log(0).
    # Shape (1, mel bins, frames): one input channel for the CNN
    return np.log(np.maximum(mel_energy, 1e-10)).T[np.newaxis].astype(np.float32)


def load_spectrograms(directory, names, filters):
    spectrograms = []
    for number, name in enumerate(names, start=1):
        audio = load_audio(directory / name)
        spectrograms.append(make_spectrogram(audio, filters))
        if number % 1000 == 0:
            print(f"processed {number}/{len(names)} files in {directory.name}")
    return np.stack(spectrograms)



# --- split the labelled data into balanced folds ---
# stratified folds: masked and unmasked clips are dealt out separately, so every fold has the same
# class balance
def make_folds(labels):
    rng = np.random.default_rng(SEED)
    folds = [[] for _ in range(FOLDS)]

    for label in (0, 1):
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        for position, index in enumerate(indices):
            folds[position % FOLDS].append(index)

    return [np.asarray(sorted(fold), dtype=np.int64) for fold in folds]



# --- residual CNN for classifying a spectrogram ---
# the activation used everywhere in the CNN; leaky ReLU keeps a small slope (0.01) for
# negative inputs, so no unit can get stuck at zero
def make_activation():
    if ACTIVATION == "relu":
        return nn.ReLU(inplace=True)
    return nn.LeakyReLU(0.01, inplace=True)                  


# Two 3x3 convolutions plus a shortcut (y = F(x) + x), then 2x2 max pooling that halves
# both the frequency and the time axis. The shortcut makes deeper networks easier to train.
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


# all augmentations are drawn anew for every clip in every batch


# --- augmentation helpers ---
# "fake microphone". a mic/room is basically a fixed EQ, and in log power an EQ is just a curve you
# ADD to every frame. so a random smooth curve here ~ same clip recorded with another mic.
# TILT_RANGE = 1 is natural log units -> about +-2.2 dB at the two ends (4.3 dB end to end)
def random_eq(batch_size, mel_bins, device):
    # random spectral tilt + smooth EQ curve, shape (batch, 1, mel_bins, 1), log units
    # position along the mel axis, from -0.5 (lowest band) to 0.5 (highest)
    # vars:
    #   pos = where each band is on the mel axis, -0.5 (low) .. 0.5 (high)
    #   curve = the random EQ curve in log power, starts as a straight line (tilt)
    #   amp = height of one cosine bump
    #   ph = where that bump starts
    pos = torch.linspace(-0.5, 0.5, mel_bins, device=device).view(1, -1)
    tilt = torch.empty(batch_size, 1, device=device).uniform_(-TILT_RANGE, TILT_RANGE)
    curve = tilt * pos  # a straight line: louder highs and quieter lows, or the reverse
    # plus 3 cosines of growing frequency and shrinking amplitude: a smooth random EQ curve
    for k in (1, 2, 3):
        amp = torch.empty(batch_size, 1, device=device).uniform_(-EQ_AMPLITUDE, EQ_AMPLITUDE) / k
        ph = torch.rand(batch_size, 1, device=device) * 2 * np.pi
        curve = curve + amp * torch.cos(np.pi * k * (pos + 0.5) + ph)
    # added to the log power, i.e. a gain in every band
    return curve.view(batch_size, 1, mel_bins, 1)


# frequency warp ~ different vocal tract length (shorter tract = everything a bit higher).
# grid_sample does time stretch + shift + freq warp in one go, took some trial and error with
# the coordinates (grid_sample wants -1..1)
def warp_spectrograms(spectrograms, speed=None, shift=None, freq_scale=None):
    # time stretch + time shift + frequency warp in a single grid_sample
    # vars:
    #   t_idx = frame numbers 0, 1, 2, ...
    #   m_idx = mel band numbers 0, 1, 2, ...
    #   t_src = which (fractional) frame of the original we read for every output frame
    #   m_src = same for the mel bands (this is the frequency warp)
    #   gx = t_src rescaled to -1..1 because grid_sample wants that
    #   gy = m_src rescaled to -1..1
    batch_size, _, mel_bins, frames = spectrograms.shape
    device = spectrograms.device

    if speed is None:
        speed = torch.empty(batch_size, device=device).uniform_(*SPEED_RANGE)
    if shift is None:
        shift = torch.randint(-MAX_SHIFT, MAX_SHIFT + 1, (batch_size,), device=device)
    if freq_scale is None:
        freq_scale = torch.empty(batch_size, device=device).uniform_(*WARP_RANGE)

    # one value for the whole batch, or one per clip
    def per_clip(value):
        value = torch.as_tensor(value, dtype=torch.float32, device=device).view(-1)
        return value.expand(batch_size).view(-1, 1)

    speed, shift, freq_scale = per_clip(speed), per_clip(shift), per_clip(freq_scale)
    t_idx = torch.arange(frames, device=device).float().view(1, -1)
    m_idx = torch.arange(mel_bins, device=device).float().view(1, -1)
    t_src = (t_idx - shift) * speed                     # (batch, frames)
    m_src = m_idx / freq_scale                            # (batch, mel_bins)
    # grid_sample reads the input at these positions, given in [-1, 1]
    gx = (2.0 * t_src / max(frames - 1, 1) - 1.0).view(batch_size, 1, frames)
    gy = (2.0 * m_src / max(mel_bins - 1, 1) - 1.0).view(batch_size, mel_bins, 1)
    grid = torch.stack(
        (gx.expand(-1, mel_bins, -1), gy.expand(-1, -1, frames)), dim=-1
    )
    # zeros = the per-bin mean after normalization
    return F.grid_sample(spectrograms, grid, padding_mode="zeros", align_corners=True)


# the normalized spectrogram has mean 0, so 'blanking' a band = setting it to 0 = the average
def spec_augment(spectrograms):
    # SpecAugment: mask random mel bands and time spans, independently per clip
    # vars:
    #   idx = row (or column) numbers of the spectrogram
    #   w = how many rows/columns get blanked
    #   s0 = first blanked row/column
    #   hit = True where the mask falls
    batch_size, _, mel_bins, frames = spectrograms.shape
    device = spectrograms.device
    keep = torch.ones_like(spectrograms, dtype=torch.bool)

    for count, max_width, size, shape in (
        (FREQ_MASKS, FREQ_MASK_WIDTH, mel_bins, (batch_size, 1, mel_bins, 1)),
        (TIME_MASKS, TIME_MASK_WIDTH, frames, (batch_size, 1, 1, frames)),
    ):
        idx = torch.arange(size, device=device).view(1, -1)
        for _ in range(count):
            w = torch.randint(0, max_width + 1, (batch_size, 1), device=device)
            s0 = (torch.rand(batch_size, 1, device=device) * (size - w + 1)).floor()
            hit = (idx >= s0) & (idx < s0 + w)
            keep &= ~hit.view(shape)

    return spectrograms.masked_fill(~keep, 0.0)


def augment_batch(raw, mean, std):
    # full training augmentation: raw log-mel batch (on DEVICE) -> model input
    # (the EQ is added in log power before normalization; warps and masks after it)
    raw = raw + random_eq(raw.shape[0], raw.shape[2], raw.device)
    return spec_augment(warp_spectrograms((raw - mean) / std))



# --- plotting helpers ---
def plot_augmentation_examples(features, labels, mean, std, file_path):
    # two clips per class: the original next to each augmentation
    generator = np.random.default_rng()
    rows = []
    for label in (0, 1):
        candidates = np.flatnonzero(labels.numpy() == label)
        rows.extend((int(index), label) for index in generator.choice(candidates, 2, replace=False))

    mean, std = mean.cpu(), std.cpu()
    fixed_eq = random_eq(1, MEL_BINS, "cpu")  # one EQ curve, the same for every row of the plot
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
    plt.close("all")


def plot_eq_curves(file_path, count=12):
    # random tilt/EQ gain curves, in dB, as applied to the spectrogram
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
    plt.close("all")


def plot_histories(histories, series, title, file_path, marker_epoch=None, marker_label=None):
    # loss and accuracy side by side: thin line per run, bold line for the mean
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
    plt.close("all")


# prediction comes in three variants


# --- training, evaluation, and inference ---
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
    # probabilities for one view; view = (speed, shift, freq_scale) or None
    model.eval()
    loader = DataLoader(TensorDataset(spectrograms), batch_size=BATCH_SIZE, shuffle=False)
    predictions = []

    with torch.no_grad():
        for (batch,) in loader:
            batch = (batch.to(DEVICE) - mean) / std
            if view is not None and view != (1.0, 0, 1.0):  # the identity view needs no resampling
                batch = warp_spectrograms(batch, *view)
            predictions.extend(torch.sigmoid(model(batch)).cpu().numpy())

    return np.asarray(predictions)


def predict_tta(model, spectrograms, mean, std):
    # test-time augmentation: the average over shifted, stretched and warped copies
    return np.mean([predict(model, spectrograms, mean, std, view) for view in TTA_VIEWS], axis=0)


# AdaBN: no training, no labels. just let every batchnorm layer re-measure its mean/var on the
# test clips. sounded too simple to do anything
def adapt_batchnorm(model, spectrograms, mean, std):
    # AdaBN: copy of the model with BatchNorm statistics re-estimated on these clips
    adapted = copy.deepcopy(model)
    adapted.eval()
    for module in adapted.modules():
        if isinstance(module, nn.BatchNorm2d):
            # forget the training statistics and recompute them from these clips (no labels used);
            # the learned weights stay the same
            module.reset_running_stats()
            module.momentum = None          # cumulative average over all batches
            module.train()
    loader = DataLoader(TensorDataset(spectrograms), batch_size=BATCH_SIZE, shuffle=False)
    with torch.no_grad():
        for (batch,) in loader:
            # forward passes only update the BatchNorm statistics
            adapted((batch.to(DEVICE) - mean) / std)
    adapted.eval()
    return adapted


def normalization_stats(features):
    mean = features.mean(dim=(0, 1, 3), keepdim=True).to(DEVICE)
    std = features.std(dim=(0, 1, 3), unbiased=False, keepdim=True).clamp_min(1e-5).to(DEVICE)
    return mean, std


# Binary cross-entropy on the logit. pos_weight = (unmasked clips) / (masked clips) gives
# both classes the same total weight, so a small class imbalance doesn't bias the model.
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


# fraction of clips whose thresholded probability equals the label
def accuracy(probabilities, labels, threshold=0.5):
    return float(np.mean((probabilities >= threshold) == labels.numpy()))


# ===== end of definitions: everything below loads the data and trains =====


# --- load every split once and show what the augmentation does ---
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

train_names, train_labels = read_manifest(TRAIN_LABELS, has_labels=True)
validation_names, validation_labels = read_manifest(VALIDATION_LABELS, has_labels=True)
test_names, _ = read_manifest(TEST_NAMES, has_labels=False)

filters = make_mel_filterbank()


def load_split(directory, names):
    features = torch.from_numpy(load_spectrograms(directory, names, filters))
    # per-clip loudness normalization: subtract each clip's mean log power (one number per
    # clip). The spectral shape, which carries the mask cue, is kept.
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


# train.txt and validation.txt are combined (they come from the same speakers)


# --- 5-fold CV on train + validation; the fold models predict the test set ---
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
         # the folds are saved, so later scripts can check theirs match
         "best_epoch": best_epoch, "fold_indices": fold_indices,
         "mel_bins": MEL_BINS, "fft_size": FFT_SIZE, "activation": ACTIVATION},
        OUTPUT_DIR / f"fold_model_{fold_number}.pt",
    )
    test_predictions["plain"].append(predict(model, test_features, mean, std))
    test_predictions["tta"].append(predict_tta(model, test_features, mean, std))
    test_predictions["tta_adabn"].append(predict_tta(  # AdaBN on the test audio, then TTA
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


# The 5 models' probabilities are averaged for each inference variant; SUBMISSION_VARIANT
# picks the one written to submission4.csv. All variants are saved for later scripts.


# --- average the 5 models and write the chosen variant to submission4.csv ---
prior = all_labels.mean().item()
probabilities = {variant: np.mean(values, axis=0) for variant, values in test_predictions.items()}
# threshold at which the predicted mask fraction equals the labelled one (51.2%)
prior_threshold = float(np.quantile(probabilities["tta_adabn"], 1.0 - prior))
variants = {
    "plain": (probabilities["plain"], 0.5),
    "tta": (probabilities["tta"], 0.5),
    "tta_adabn": (probabilities["tta_adabn"], 0.5),
    "tta_adabn_prior": (probabilities["tta_adabn"], prior_threshold),
}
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
