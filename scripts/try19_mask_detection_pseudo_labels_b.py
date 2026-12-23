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
from torch.optim.swa_utils import AveragedModel, update_bn
from torch.utils.data import DataLoader, TensorDataset



#### paths and training settings ####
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
SUBMISSION_FILE = ROOT_DIR / "submissions" / "submission19.csv"   # full ensemble, newest version of every member
TRY4_FOLD_MODEL = OUTPUT_DIR / "fold_model_1.pt"   # used to check the folds match

# the four members: their original predictions, and the pseudo-labelled retrain if one exists
# name: (original file, its out-of-fold key (None: try 7b layout), its test key with AdaBN)
MEMBER_FILES = {
    "A. CNN (try 8)": ("cnn_swa_probabilities.npz", "out_of_fold_swa", "test_swa_tta_adabn",
                       "cnn_swa_pseudo_probabilities.npz"),
    "B. CNN + transformer (try 9)": ("transformer_swa_probabilities.npz", "out_of_fold_swa",
                                     "test_swa_tta_adabn", "transformer_swa_pseudo_probabilities.npz"),
    "C. SincNet (try 7b)": ("sincnet_long_probabilities.npz", None, "sincnet_test_swa_tta_adabn",
                            "sincnet_long_pseudo_probabilities.npz"),
    "D. SincNet + attention (try 11)": ("sincnet_attention_probabilities.npz", "out_of_fold_swa",
                                        "test_swa_tta_adabn", "sincnet_attention_pseudo_probabilities.npz"),
}
RETRAINED_MEMBER = "B. CNN + transformer (try 9)"
REFERENCE_SUBMISSION = ROOT_DIR / "submissions" / "submission16.csv"   # A + B + C + D with AdaBN, 0.836

# pseudo-labels: the same test clips for every member (chosen from submission 16's ensemble)
PSEUDO_THRESHOLD = 0.85      # keep test clips with ensemble P(mask) >= 0.85 or <= 0.15
PSEUDO_BALANCE = True        # same number of mask and no-mask clips (the most confident ones)

# try 19 outputs
CV_PLOT = OUTPUT_DIR / "transformer_swa_pseudo_cv_train_validation.png"
ATTENTION_PLOT = OUTPUT_DIR / "transformer_swa_pseudo_attention.png"
NEW_PROBABILITIES = OUTPUT_DIR / "transformer_swa_pseudo_probabilities.npz"
FOLD_MODEL_NAME = "transformer_swa_pseudo_fold_model_{}.pt"
NEW_VARIANT = "swa"          # new B's weights in the submission: "swa" | "best_epoch"

# features (identical to tries 4 and 5)
SAMPLE_RATE = 16_000  # every clip is 1 s of 16 kHz audio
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
# never tuned this one, 0.2-0.4 seems to be what people use
MIXUP_ALPHA = 0.4            # mixing weight ~ Beta(0.4, 0.4); 0 turns mixup off
WARMUP_EPOCHS = 5
WEIGHT_DECAY = 1e-2          # as try 5; AdamW, not on biases / norms / position
GRAD_CLIP = 1.0              # as try 5
LOG_EVERY = 5
SEED = 42                    # fixes the split into folds (the same in every script); nothing else is seeded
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



#### read manifests and convert audio into mel-spectrograms ####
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


# the same folds as every earlier script (checked against a saved checkpoint below)


#### split the labelled data into balanced folds ####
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



#### residual CNN for classifying a spectrogram ####
# the activation used everywhere in the CNN; leaky ReLU keeps a small slope (0.01) for
# negative inputs, so no unit can get stuck at zero
def make_activation():
    if ACTIVATION == "relu":
        return nn.ReLU(inplace=True)
    return nn.LeakyReLU(0.01, inplace=True)                  # "leaky_relu"


# Two 3x3 convolutions plus a shortcut (y = F(x) + x), then 2x2 max pooling that halves
# both the frequency and the time axis. The shortcut makes deeper networks easier to train.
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
            # a 1x1 convolution matches the channel count when it changes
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


# the CNN + transformer of try 5, shapes for one clip (128 mel bins x 101 frames)


#### CNN front-end + transformer encoder + attention pooling ####
# attention pooling: a small network scores every time step, softmax turns the scores into weights
# that sum to 1, and the output is the weighted average of the steps
class AttentionPooling(nn.Module):
    # weighted average over time steps, with a learned weight per step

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

        # each time step (all channels of its 4 bands) becomes one token of width MODEL_DIM
        self.project = nn.Linear(channels * bands, MODEL_DIM)
        # learned position embedding: tells the transformer where each step is
        self.position = nn.Parameter(torch.zeros(1, steps, MODEL_DIM))
        nn.init.trunc_normal_(self.position, std=0.02)
        # self-attention lets every time step compare itself with every other step of the clip;
        # pre-norm (norm_first) layers train more stably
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


# The augmentation of try 4, plus mixup, which blends the raw log-mel clips in the power domain
# before the augmentation.


#### augmentation helpers ####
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

    def per_clip(value):
        value = torch.as_tensor(value, dtype=torch.float32, device=device).view(-1)
        return value.expand(batch_size).view(-1, 1)

    speed, shift, freq_scale = per_clip(speed), per_clip(shift), per_clip(freq_scale)
    t_idx = torch.arange(frames, device=device).float().view(1, -1)
    m_idx = torch.arange(mel_bins, device=device).float().view(1, -1)
    t_src = (t_idx - shift) * speed                     # (batch, frames)
    m_src = m_idx / freq_scale                            # (batch, mel_bins)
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


# mixup on spectrograms: every clip is blended with a random partner from the batch with weight lam
# ~ Beta(0.4, 0.4), and the label the same way
# mixup: blend two clips AND their labels. weird that training on in-between fake clips helps,
# but it's what finally stopped the overfitting
def mixup(raw, labels):
    # blend every raw log-mel clip with a random partner from the batch, in the power domain
    if MIXUP_ALPHA <= 0:
        return raw, labels
    weight = torch.distributions.Beta(MIXUP_ALPHA, MIXUP_ALPHA).sample((raw.shape[0],)).to(raw.device)
    partner = torch.randperm(raw.shape[0], device=raw.device)
    w = weight.clamp(1e-6, 1 - 1e-6).view(-1, 1, 1, 1)
    # log(w e^a + (1 - w) e^b), computed stably
    mixed = torch.logaddexp(raw + w.log(), raw[partner] + (1 - w).log())
    mixed = mixed - mixed.mean(dim=(1, 2, 3), keepdim=True)    # per-clip loudness, as in load_split
    targets = weight * labels + (1 - weight) * labels[partner]
    return mixed, targets



#### plotting helpers ####
def plot_augmentation_examples(features, labels, mean, std, file_path):
    # two clips per class: the original next to each augmentation
    generator = np.random.default_rng()
    rows = []
    for label in (0, 1):
        candidates = np.flatnonzero(labels.numpy() == label)
        rows.extend((int(index), label) for index in generator.choice(candidates, 2, replace=False))

    mean, std = mean.cpu(), std.cpu()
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
def plot_attention(model, features, labels, indices, mean, std, file_path):
    # held-out clips with the attention weight the model gives each time step
    generator = np.random.default_rng()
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
    plt.close("all")
def plot_model_agreement(cnn, transformer, labels, file_path):
    # out-of-fold probabilities of the two models against each other, by true label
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
    plt.close("all")
# Training as in try 5, plus mixup, and a learning rate that follows a cosine down to
# SWA_LEARNING_RATE by SWA_START, then stays constant while the weights are averaged.


#### training, evaluation, and inference ####
def train_epoch(model, loader, optimizer, loss_function, mean, std):
    # one epoch with mixup + augmentation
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
            # limits the size of the gradient, against unstable steps
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        total_loss += loss.item() * targets.size(0)
        # accuracy counts the label of the dominant clip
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
            # sigmoid turns the logit into the probability of a mask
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
            if view is not None and view != (1.0, 0, 1.0):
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
    # AdamW (no decay on biases, norms, position embedding); warmup, cosine to the SWA rate,
    # constant
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        # biases, norm weights and the position embedding are not decayed
        (no_decay if parameter.ndim <= 1 or name == "position" else decay).append(parameter)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": WEIGHT_DECAY},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=LEARNING_RATE,
    )
    # learning rate: warmup, cosine down to the SWA rate by SWA_START, then constant
    floor = SWA_LEARNING_RATE / LEARNING_RATE

    # learning-rate factor: linear warmup over WARMUP_EPOCHS, then a cosine down to the floor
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


# fraction of clips whose thresholded probability equals the label
def accuracy(probabilities, labels, threshold=0.5):
    return float(np.mean((probabilities >= threshold) == labels.numpy()))


# binary cross-entropy of probabilities: -mean(y log p + (1 - y) log(1 - p)); lower is better.
# It rewards confident correct answers, so it picks ensemble weights better than accuracy
def log_loss(probabilities, labels):
    probabilities = np.clip(probabilities, 1e-6, 1 - 1e-6)  # avoid log(0)
    return float(-np.mean(labels * np.log(probabilities) + (1 - labels) * np.log(1 - probabilities)))


# ===== end of definitions: everything below loads the data and trains =====


#### load every split once (same features as tries 4 and 5) ####
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

train_names, train_labels = read_manifest(TRAIN_LABELS, has_labels=True)
validation_names, validation_labels = read_manifest(VALIDATION_LABELS, has_labels=True)
test_names, _ = read_manifest(TEST_NAMES, has_labels=False)

filters = make_mel_filterbank()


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


# load the four members of submission 16 (out-of-fold and TTA + AdaBN test predictions); their test
# average must reproduce submission 16


#### members A-D (original), and the pseudo-labelled test clips ####
all_features = torch.cat((train_features, validation_features))
all_labels = torch.cat((train_labels, validation_labels))
labels = all_labels.numpy()
folds = make_folds(labels)
checkpoint = torch.load(TRY4_FOLD_MODEL, map_location="cpu", weights_only=False)
assert np.array_equal(checkpoint["fold_indices"], folds[0]), "folds differ from try 4"
del checkpoint


def share_correct(probability, truth):
    # accuracy at threshold 0.5, for NumPy arrays (the accuracy function of tries 8-9 needs tensors)
    return float(np.mean((np.asarray(probability) >= 0.5) == np.asarray(truth)))


def load_member(name, pseudo=False):
    # (out-of-fold on the 9000 labelled clips, test with TTA + AdaBN) of one member
    original_file, oof_key, test_key, pseudo_file = MEMBER_FILES[name]
    saved = np.load(OUTPUT_DIR / (pseudo_file if pseudo else original_file))
    assert np.array_equal(saved["labels"], labels), f"{name}: label order differs"
    assert list(saved["names"]) == list(test_names), f"{name}: test order differs"
    if pseudo:
        return saved["out_of_fold_swa"], saved["test_swa_tta_adabn"]
    out_of_fold = saved[oof_key] if oof_key else saved["out_of_fold"][2]
    return out_of_fold, saved[test_key]


original = {name: load_member(name) for name in MEMBER_FILES}
old_member_out_of_fold = original[RETRAINED_MEMBER][0]
for name, (out_of_fold, _) in original.items():
    print(f"{name:<34} out-of-fold accuracy {share_correct(out_of_fold, labels):.4f}, "
          f"log loss {log_loss(out_of_fold, labels):.4f}")
print(f"retrained here: {RETRAINED_MEMBER}")

# submission 16's probabilities: the four original members with AdaBN, 1/4 each
ensemble_out_of_fold = np.mean([oof for oof, _ in original.values()], axis=0)
ensemble_test = np.mean([test for _, test in original.values()], axis=0)
with REFERENCE_SUBMISSION.open(encoding="utf-8") as file:
    reference = {row["name"]: int(row["label"]) for row in csv.DictReader(file)}
reference = np.array([reference[name] for name in test_names])
assert np.array_equal(reference, ensemble_test >= 0.5), "ensemble differs from submission 16"

low = 1 - PSEUDO_THRESHOLD
# pseudo-labels: the test clips the ensemble is very sure about get its label (mask if P >=
# PSEUDO_THRESHOLD, no mask if P <= 1 - PSEUDO_THRESHOLD) and join the training data
confident_mask = np.flatnonzero(ensemble_test >= PSEUDO_THRESHOLD)
confident_no_mask = np.flatnonzero(ensemble_test <= low)
# the ensemble over-predicts masks on the test set, so the two classes are balanced; an
# imbalance would teach the model to predict even more masks
if PSEUDO_BALANCE:   # keep the most confident clips of each class, as many as the smaller class
    count = min(len(confident_mask), len(confident_no_mask))
    confident_mask = confident_mask[np.argsort(-ensemble_test[confident_mask])[:count]]
    confident_no_mask = confident_no_mask[np.argsort(ensemble_test[confident_no_mask])[:count]]
pseudo_indices = np.concatenate((confident_mask, confident_no_mask))
pseudo_inputs = test_features[pseudo_indices]
pseudo_labels = torch.cat((torch.ones(len(confident_mask)), torch.zeros(len(confident_no_mask))))

# how often is the ensemble right on labelled clips it is this sure about (out of fold)?
sure = (ensemble_out_of_fold >= PSEUDO_THRESHOLD) | (ensemble_out_of_fold <= low)
print(f"\nconfident test clips (P >= {PSEUDO_THRESHOLD} or <= {low:.2f}): "
      f"{np.sum(ensemble_test >= PSEUDO_THRESHOLD)} mask, {np.sum(ensemble_test <= low)} no mask")
print(f"pseudo-labelled clips used: {len(confident_mask)} mask + {len(confident_no_mask)} no mask "
      f"= {len(pseudo_indices)} ({len(pseudo_indices) / len(test_names):.0%} of the test set)")
print(f"labelled clips at the same confidence (out of fold): {sure.mean():.0%} of them, "
      f"ensemble accuracy {share_correct(ensemble_out_of_fold[sure], labels[sure]):.4f}")

# each fold trains for EPOCHS epochs with mixup + augmentation, averages the weights after SWA_START
# (SWA), recomputes the BatchNorm statistics on the clean training clips


#### 5-fold CV with SWA + mixup, on the same folds ####
# the same script can train either architecture
make_model = {"MaskCNN": MaskCNN, "MaskTransformer": MaskTransformer}[MODEL_CLASS]
all_indices = np.arange(len(all_labels))
out_of_fold_variants = {variant: np.zeros(len(labels), dtype=np.float32)
                        for variant in ("swa", "best_epoch")}
test_predictions = {"swa_plain": [], "swa_tta": [], "swa_tta_adabn": [], "best_epoch_tta": []}
fold_histories, best_epochs = [], []
start = time.time()
print(f"{MODEL_CLASS}: {FOLDS}-fold CV on {len(all_labels)} labelled clips (+ {len(pseudo_indices)} "
      "pseudo-labelled test clips in every fold's training data); "
      f"{EPOCHS} epochs per fold, averaging epochs {SWA_START + 1}-{EPOCHS}")

for fold_number, fold_indices in enumerate(folds, start=1):
    training_indices = np.setdiff1d(all_indices, fold_indices)
    # training data: the 4 labelled training folds + every pseudo-labelled test clip
    # (also used for the per-band normalisation statistics below)
    fold_training_features = torch.cat((all_features[training_indices], pseudo_inputs))
    fold_training_labels = torch.cat((all_labels[training_indices], pseudo_labels))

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
    # SWA (stochastic weight averaging): at a constant learning rate the weights keep moving around
    # a good region
    swa_model = AveragedModel(model)  # keeps the running average of the weights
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
            swa_model.update_parameters(model)  # add this epoch's weights to the average

        if improved or epoch % LOG_EVERY == 0:
            print(
                f"epoch {epoch:03} | train loss {train_loss:.4f}, acc {train_accuracy:.4f} | "
                f"val loss {valid_loss:.4f}, acc {valid_accuracy:.4f} | "
                f"lr {learning_rate:.2e} | {time.time() - start:.0f}s"
                + ("  *best" if improved else "") + ("  [averaging]" if epoch > SWA_START else "")
            )

    # SWA model: the averaged weights match no epoch's BatchNorm statistics, so recompute them
    # on clean training clips
    update_bn(clean_training_loader, swa_model, device=DEVICE)
    averaged = swa_model.module
    swa_loss, swa_accuracy, _ = evaluate(averaged, fold_loader, loss_function, mean, std)
    model.load_state_dict(best_state)            # model = single best epoch from here on

    torch.save(
        {"swa_state": averaged.state_dict(), "best_epoch_state": best_state,
         "mean": mean.cpu(), "std": std.cpu(), "best_epoch": best_epoch,
         "fold_indices": fold_indices, "mel_bins": MEL_BINS, "fft_size": FFT_SIZE,
         "activation": ACTIVATION, "architecture": MODEL_CLASS,
         "pseudo_indices": pseudo_indices, "pseudo_threshold": PSEUDO_THRESHOLD},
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
          f"old B (no pseudo-labels) {held_out(old_member_out_of_fold):.4f} | "
          f"{time.time() - start:.0f}s")

print(f"\nbest single epochs per fold: {best_epochs}")
print(f"out-of-fold, all {len(labels)} clips, TTA   accuracy   log loss")
for variant, values in out_of_fold_variants.items():
    note = "  (epoch chosen on these clips: slightly optimistic)" if variant == "best_epoch" else ""
    print(f"  {variant:<28} {accuracy(values, all_labels):8.4f} {log_loss(values, labels):10.4f}{note}")
print(f"  {'old B (no pseudo-labels)':<28} {accuracy(old_member_out_of_fold, all_labels):8.4f} "
      f"{log_loss(old_member_out_of_fold, labels):10.4f}")
print("5-fold ensemble, predicted mask fraction on test:")
for variant, values in test_predictions.items():
    print(f"  {variant:<15} {np.mean(np.mean(values, axis=0) >= 0.5):.3f}")

plot_histories(
    fold_histories,
    (("train", "train (augmented + mixup)", TRAIN_COLOR),
     ("validation", "validation fold", VALIDATION_COLOR)),
    f"CNN + transformer + pseudo-labelled test clips, SWA + mixup: 5-fold cross-validation",
    CV_PLOT,
    marker_epoch=SWA_START,
    marker_label=f"weight averaging starts after epoch {SWA_START}",
)


# plot four clips held out from the last fold, with the attention weight of every time step


plot_attention(averaged, all_features, all_labels, fold_indices, mean, std, ATTENTION_PLOT)


# the full ensemble A + B + C + D, 1/4 each, with TTA + AdaBN, every member in its newest version


#### newest version of every member, write submission19.csv ####
new_test = {variant: np.mean(values, axis=0) for variant, values in test_predictions.items()}
new_member = (out_of_fold_variants[NEW_VARIANT],
              new_test["swa_tta_adabn"] if NEW_VARIANT == "swa" else new_test["best_epoch_tta"])
latest, sources = {}, {}
for name in MEMBER_FILES:
    if name == RETRAINED_MEMBER:
        latest[name], sources[name] = new_member, "pseudo-labels (this script)"
    elif (OUTPUT_DIR / MEMBER_FILES[name][3]).exists():
        latest[name], sources[name] = load_member(name, pseudo=True), "pseudo-labels (earlier script)"
    else:
        latest[name], sources[name] = original[name], "original"

print(f"{'member':<34} {'version':<34} OOF acc   OOF log loss   test masked")
for name, (out_of_fold, test) in latest.items():
    print(f"  {name:<32} {sources[name]:<34} {share_correct(out_of_fold, labels):.4f}   "
          f"{log_loss(out_of_fold, labels):.4f}         {np.mean(test >= 0.5):.3f}")
print(f"  {'(old ' + RETRAINED_MEMBER + ')':<32} {'original':<34} "
      f"{share_correct(old_member_out_of_fold, labels):.4f}   {log_loss(old_member_out_of_fold, labels):.4f}"
      f"         {np.mean(original[RETRAINED_MEMBER][1] >= 0.5):.3f}")
print(f"old and new {RETRAINED_MEMBER} disagree on "
      f"{np.sum((original[RETRAINED_MEMBER][1] >= 0.5) != (new_member[1] >= 0.5))} test clips")

before = dict(latest)
before[RETRAINED_MEMBER] = original[RETRAINED_MEMBER]
ensembles = {"submission 16 (all original)": original,
             f"before this script (old {RETRAINED_MEMBER[0]})": before,
             f"{SUBMISSION_FILE.stem} (new {RETRAINED_MEMBER[0]})": latest}
print(f"\n{'ensemble, 1/4 each, AdaBN':<40} OOF acc   OOF log loss   test masked   labels changed vs. sub. 16")
for name, parts in ensembles.items():
    out_of_fold = np.mean([oof for oof, _ in parts.values()], axis=0)
    test = np.mean([tst for _, tst in parts.values()], axis=0)
    print(f"  {name:<38} {share_correct(out_of_fold, labels):.4f}   {log_loss(out_of_fold, labels):.4f}"
          f"         {np.mean(test >= 0.5):.3f}         {np.sum((test >= 0.5) != reference)}")

submission_probability = np.mean([tst for _, tst in latest.values()], axis=0)
submission = (submission_probability >= 0.5).astype(int)
previous = np.mean([tst for _, tst in before.values()], axis=0) >= 0.5
changed = submission != previous
pseudo = np.zeros(len(test_names), dtype=bool)
pseudo[pseudo_indices] = True
print(f"\nlabels changed by retraining {RETRAINED_MEMBER[0]}: {changed.sum()} "
      f"({np.sum(changed & pseudo)} among the {pseudo.sum()} pseudo-labelled clips, "
      f"{np.sum(changed & ~pseudo)} among the other {np.sum(~pseudo)}); "
      f"{np.sum(changed & (submission == 1))} to mask, {np.sum(changed & (submission == 0))} to no mask")

with SUBMISSION_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(("name", "label"))
    writer.writerows(zip(test_names, submission))
np.savez(
    NEW_PROBABILITIES, names=np.asarray(test_names), labels=labels,
    **{f"out_of_fold_{variant}": values for variant, values in out_of_fold_variants.items()},
    **{f"test_{variant}": values for variant, values in new_test.items()},
    pseudo_indices=pseudo_indices, pseudo_labels=pseudo_labels.numpy(),
    ensemble_test=submission_probability,
)
print(f"saved {SUBMISSION_FILE.name}: {', '.join(f'{n[0]} {sources[n].split()[0]}' for n in latest)}; "
      f"mask fraction {submission.mean():.3f}; saved {NEW_PROBABILITIES.name}")
