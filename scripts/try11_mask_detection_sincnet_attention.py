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
from torch.utils.data import DataLoader, TensorDataset



# ------------------------------------------------------------
# paths and training settings
# ------------------------------------------------------------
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
SUBMISSION_FILE = ROOT_DIR / "submissions" / "submission14.csv"                # 4-model ensemble
SINCNET_ONLY_SUBMISSION_FILE = ROOT_DIR / "submissions" / "submission13.csv"   # attention SincNet alone
COMPARE_SUBMISSIONS = {
    "submission9.csv (try 7b SincNet alone, 0.814)": ROOT_DIR / "submissions" / "submission9.csv",
    "submission11.csv (3-model ensemble, 0.820)": ROOT_DIR / "submissions" / "submission11.csv",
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
# A: try 8 CNN, B: try 9 transformer, C: try 7b SincNet, D: this model
ENSEMBLE_WEIGHTS = (0.25, 0.25, 0.25, 0.25)
SINCNET_VARIANT = "swa"      # attention SincNet member: "swa" | "best_epoch"

# audio
SAMPLE_RATE = 16_000  # every clip is 1 s of 16 kHz audio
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
# never tuned this one, 0.2-0.4 seems to be what people use
MIXUP_ALPHA = 0.4            # mixing weight ~ Beta(0.4, 0.4); 0 turns mixup off
WARMUP_EPOCHS = 3
WEIGHT_DECAY = 5e-4          # as tries 4 and 6; not applied to biases, norms or sinc cutoffs
GRAD_CLIP = 5.0
LOG_EVERY = 5
SEED = 42                    # fixes the split into folds (the same in every script); nothing else is seeded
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


# reading audio as before


# ------------------------------------------------------------
# read manifests and audio
# ------------------------------------------------------------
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


# the same folds as every earlier script (checked against a saved checkpoint below)


# ------------------------------------------------------------
# split the labelled data into balanced folds
# ------------------------------------------------------------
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


# SincNet on one 1-second clip (16000 samples)


# ------------------------------------------------------------
# SincNet-style network (implemented here; nothing pretrained)
# ------------------------------------------------------------
# 2595 and 700 are just the standard mel constants, didn't derive them
def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


# SincNet's first layer, written from scratch
# SincNet's first layer. a band-pass filter is (low-pass at high) - (low-pass at low), and an
# ideal low-pass is a sinc, so each filter only needs 2 numbers (the cutoffs) instead of 251 taps.
# hamming window on top because a cut-off sinc ripples a lot (gibbs?)
class SincConv(nn.Module):
    # band-pass filterbank whose only learned parameters are each filter's cutoffs

    def __init__(self, filters, kernel_size, sample_rate, min_low_hz, min_band_hz):
        # vars:
        #   f_top = highest frequency the bands may start from
        #   band_edges = initial cutoffs in Hz, mel spaced
        #   half_len = half the filter length (the filters are symmetric)
        #   t = time in seconds of the left half of the filter taps
        #   win = left half of a hamming window
        super().__init__()
        self.kernel_size = kernel_size
        self.sample_rate = sample_rate
        self.min_low_hz = min_low_hz
        self.min_band_hz = min_band_hz

        # initial bands: mel-spaced and adjacent, from min_low_hz up to Nyquist
        f_top = sample_rate / 2 - (min_low_hz + min_band_hz)
        # initial band edges: equally spaced on the mel scale
        band_edges = mel_to_hz(np.linspace(hz_to_mel(min_low_hz), hz_to_mel(f_top), filters + 1))
        # the cutoffs are stored in kHz: Adam moves a parameter by about the learning rate per
        # step, so in Hz they would barely move
        self.low_khz = nn.Parameter(torch.tensor(band_edges[:-1] / 1000, dtype=torch.float32).view(-1, 1))
        self.band_khz = nn.Parameter(torch.tensor(np.diff(band_edges) / 1000, dtype=torch.float32).view(-1, 1))

        half_len = (kernel_size - 1) // 2
        # the kernel is symmetric, so only its left half is computed; t < 0 in seconds
        t = torch.arange(-half_len, 0, dtype=torch.float32).view(1, -1) / sample_rate
        win = torch.hamming_window(kernel_size, periodic=False)[:half_len].view(1, -1)
        self.register_buffer("angular_time", 2 * np.pi * t)    # 2*pi*t, left half only
        self.register_buffer("window", win)

    # abs() so the network can't learn negative frequencies, and min_band_hz so low < high always
    def cutoffs(self):
        # low and high cutoff of every filter, in Hz, shape (filters, 1)
        # abs and the minimums keep every band valid
        # vars:
        #   f_lo = low cutoff of every filter in Hz
        #   f_hi = high cutoff in Hz
        f_lo = self.min_low_hz + 1000 * self.low_khz.abs()
        f_hi = torch.clamp(f_lo + self.min_band_hz + 1000 * self.band_khz.abs(),
                           self.min_low_hz, self.sample_rate / 2)
        return f_lo, f_hi

    # sin(x)/x is 0/0 at t = 0, the limit there is the 'center' value (that's why it's done separately)
    def kernels(self):
        # vars:
        #   f_lo = low cutoffs (Hz)
        #   f_hi = high cutoffs (Hz)
        #   bw = bandwidth = f_hi - f_lo
        #   left_half = left half of every filter: sinc(f_hi) - sinc(f_lo), windowed
        #   mid = value at t = 0 (the limit of the formula, since it's 0/0 there)
        #   k = the full filters, shape (filters, 1, taps)
        f_lo, f_hi = self.cutoffs()
        bw = f_hi - f_lo
        # the filters are symmetric: compute the left half and mirror it
        left_half = (torch.sin(f_hi * self.angular_time) - torch.sin(f_lo * self.angular_time)) \
            / (self.angular_time / 2) * self.window
        mid = 2 * bw  # the value at t = 0 (the limit of the formula)
        # left half, centre, mirrored right half; divided by the centre value, so narrow
        # filters have a higher gain (the BatchNorm after the layer evens this out)
        k = torch.cat((left_half, mid, left_half.flip(1)), dim=1) / (2 * bw)
        return k.unsqueeze(1)                              # (filters, 1, kernel_size)

    def forward(self, audio):                                    # (batch, 1, samples)
        # vars:
        #   n = 16000
        #   n_fft = fft length, power of 2 and long enough that nothing wraps around
        #   audio_fft = fft of the clip
        #   filt_fft = fft of every filter (= its frequency response)
        #   out = convolution result, computed as a product of ffts
        #   h = half the filter length, to crop the output back to 16000
        n = audio.shape[-1]
        # conv1d with 251 taps over 16000 samples was really slow on my laptop gpu. multiplying
        # ffts gives the same result (convolution theorem) and is ~16x faster
        n_fft = 1 << (n + self.kernel_size - 2).bit_length()   # power of 2 >= linear length
        audio_fft = torch.fft.rfft(audio, n=n_fft)                    # (batch, 1, bins)
        filt_fft = torch.fft.rfft(self.kernels(), n=n_fft)           # (filters, 1, bins)
        out = torch.fft.irfft(audio_fft * filt_fft.transpose(0, 1), n=n_fft)
        h = self.kernel_size // 2
        return out[..., h : h + n]                 # (batch, filters, samples)


# squeeze-and-excitation (written from scratch): average every channel over time,
# pass the averages through a small 2-layer network
class SqueezeExcitation(nn.Module):
    # channel attention: rescale every channel by a weight computed from the whole clip

    def __init__(self, channels, reduction):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(channels, channels // reduction), nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels), nn.Sigmoid(),
        )

    def forward(self, features):                                 # (batch, channels, steps)
        return features * self.gate(features.mean(dim=2)).unsqueeze(2)


# attentive statistics pooling: a small network scores every time step, given
# the step and the clip's overall mean and std
class AttentiveStatsPooling(nn.Module):
    # weighted mean and std over time, with a learned weight per channel and time step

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
        # E[h^2] - E[h]^2 under the weights
        weighted_var = (weights * features ** 2).sum(dim=2) - weighted_mean ** 2
        return torch.cat((weighted_mean, weighted_var.clamp_min(1e-5).sqrt()), dim=1), weights


# the 1-D version of the residual block: two convolutions over time, a shortcut, max pooling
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
            # a 1x1 convolution matches the channel count when it changes
            self.skip = nn.Sequential(
                nn.Conv1d(input_channels, output_channels, 1, bias=False),
                nn.BatchNorm1d(output_channels),
            )
        self.excitation = SqueezeExcitation(output_channels, SE_REDUCTION)
        self.activation = nn.LeakyReLU(0.01, inplace=True)
        self.pool = nn.MaxPool1d(pool)

    def forward(self, inputs):
        # SE rescales the block's output before the shortcut is added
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


# the augmentation of try 4, done on the waveform in one pass per batch on the GPU
# (transform_waveforms): speed change, time shift, random tilt/EQ, one frequency mask and one time
# mask


# ------------------------------------------------------------
# waveform augmentation helpers
# ------------------------------------------------------------
# DC first, otherwise the offset would count as loudness in the RMS
# clamp so an (almost) silent clip doesn't divide by zero
def normalize_loudness(audio):
    audio = audio - audio.mean(dim=1, keepdim=True)
    # unit RMS = same overall loudness for every clip
    return audio / audio.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-4)


# where every rfft bin sits on the mel axis (-0.5 .. 0.5), so that the EQ curves on the waveform
# are the same shape as the ones the spectrogram models get
def mel_position(bins, device):
    # position of each rFFT bin on the mel axis, from -0.5 (0 Hz) to 0.5 (Nyquist)
    # vars:
    #   freqs = Hz of every rfft bin
    #   mels = the same in mel
    freqs = torch.linspace(0, SAMPLE_RATE / 2, bins, device=device)
    mels = 2595.0 * torch.log10(1.0 + freqs / 700.0)
    return (mels / mels[-1] - 0.5).view(1, -1)


# "fake microphone". a mic/room is basically a fixed EQ, and in log power an EQ is just a curve you
# ADD to every frame. so a random smooth curve here ~ same clip recorded with another mic.
# TILT_RANGE = 1 is natural log units -> about +-2.2 dB at the two ends (4.3 dB end to end)
def random_eq(batch_size, position):
    # random tilt + smooth EQ curve over the mel axis, natural-log power units (as try 4)
    # vars:
    #   curve = the random EQ curve in log power, starts as a straight line (tilt)
    #   amp = height of one cosine bump
    #   ph = where that bump starts
    device = position.device
    tilt = torch.empty(batch_size, 1, device=device).uniform_(-TILT_RANGE, TILT_RANGE)
    curve = tilt * position  # a straight line: louder highs and quieter lows, or the reverse
    # plus 3 cosines of growing frequency and shrinking amplitude: a smooth random EQ curve
    for k in (1, 2, 3):
        amp = torch.empty(batch_size, 1, device=device).uniform_(-EQ_AMPLITUDE, EQ_AMPLITUDE) / k
        ph = torch.rand(batch_size, 1, device=device) * 2 * np.pi
        curve = curve + amp * torch.cos(np.pi * k * (position + 0.5) + ph)
    return curve


# SpecAugment on audio: zero one random band of the spectrum
# specaugment-like: kill one random band. note to self: for waveforms this is done on the
# spectrum (rfft bins), not by actually filtering in the time domain
def frequency_mask(batch_size, position):
    # vars:
    #   w = width of the blanked band, as a fraction of the mel axis
    #   s0 = where the band starts
    keep = torch.ones(batch_size, position.shape[1], dtype=torch.bool, device=position.device)
    for _ in range(FREQ_MASKS):
        w = torch.rand(batch_size, 1, device=position.device) * FREQ_MASK_FRACTION
        s0 = torch.rand(batch_size, 1, device=position.device) * (1 - w) - 0.5
        keep &= ~((position >= s0) & (position < s0 + w))
    return keep


# and silence one random time span of up to 100 ms
# silence one random piece of the clip (up to TIME_MASK_SAMPLES samples)
def time_mask(audio):
    # vars:
    #   idx = sample numbers 0 .. 15999
    #   w = length of the silenced piece, in samples
    #   s0 = where it starts
    batch_size, samples = audio.shape
    idx = torch.arange(samples, device=audio.device).view(1, -1)
    for _ in range(TIME_MASKS):
        w = torch.randint(0, TIME_MASK_SAMPLES + 1, (batch_size, 1), device=audio.device)
        s0 = (torch.rand(batch_size, 1, device=audio.device) * (samples - w + 1)).floor()
        audio = audio.masked_fill((idx >= s0) & (idx < s0 + w), 0.0)
    return audio


# speed change = read the waveform at stretched positions. plain linear interpolation smears the
# high frequencies (exactly where the mask is!) so it upsamples 4x with the fft first and only
# then interpolates. not sure 4x is the minimum that works, but the augmented spectrograms look ok
def transform_waveforms(audio, speed=None, shift=None, eq=False, masks=False):
    # speed change (tempo + pitch) and time shift; optionally random EQ and masking
    # vars:
    #   fft_out = fft of the whole clip
    #   pos = mel position of each fft bin (for the EQ curve and the band mask)
    #   n_up = number of samples after upsampling (4x)
    #   up = the clip at 64 kHz, made with the inverse fft (no blurring)
    #   t = output sample numbers
    #   mid = middle of the clip, the speed change stretches around it
    #   read_pos = where in the upsampled clip each output sample is read
    #   inside = False when read_pos falls outside the clip -> silence
    #   i0 = the upsampled sample just before read_pos
    #   frac = how far read_pos is between i0 and i0 + 1 (linear interpolation)
    #   out = the sped-up / slowed-down clip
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

    # 1. FFT; in training, multiply by a random tilt/EQ curve and zero one random band
    fft_out = torch.fft.rfft(audio, dim=1)
    if eq or masks:
        pos = mel_position(fft_out.shape[1], device)
        if eq:
            # a gain g in log power is exp(g / 2) in amplitude
            fft_out = fft_out * torch.exp(random_eq(batch_size, pos) / 2)
        if masks:
            fft_out = fft_out * frequency_mask(batch_size, pos)
    n_up = samples * UPSAMPLE
    # 2. inverse FFT at 4x the length: band-limited upsampling. Linear interpolation at 16 kHz
    # would muffle the high frequencies, which is exactly the mask cue
    up = torch.fft.irfft(fft_out, n=n_up, dim=1) * UPSAMPLE
    # print(audio.shape, up.shape)

    t = torch.arange(samples, device=device, dtype=torch.float32).view(1, -1)
    mid = (samples - 1) / 2
    # 3. read the upsampled signal at new positions: speed > 1 is faster and higher (tempo and
    # pitch change together, like another speaker); positions outside the clip become silence
    read_pos = (mid + (t - mid - shift) * speed) * UPSAMPLE
    inside = (read_pos >= 0) & (read_pos <= n_up - 1)
    i0 = read_pos.floor().clamp(0, n_up - 2)
    frac = read_pos - i0
    i0 = i0.long()
    out = (up.gather(1, i0) * (1 - frac)
                 + up.gather(1, i0 + 1) * frac) * inside

    # 4. normalize the loudness again; in training, silence one random span
    out = normalize_loudness(out)
    return time_mask(out) if masks else out


def augment_batch(audio):
    # full training augmentation
    return transform_waveforms(audio, eq=True, masks=True)



# ------------------------------------------------------------
# plotting helpers
# ------------------------------------------------------------
# only used for the plots, the models never see this
def log_spectrogram(audio):
    # log-power STFT for display only (linear frequency axis, 0-8 kHz)
    # vars:
    #   win = hann window, 512 samples = 32 ms
    #   pow_spec = energy per bin and frame
    win = torch.hann_window(512)
    pow_spec = torch.stft(audio, 512, 160, window=win, return_complex=True).abs().pow(2)
    return (10 * torch.log10(pow_spec.clamp_min(1e-10))).numpy()


def plot_augmentation_examples(audio, labels, file_path):
    # two clips per class, original next to each augmentation (shown as spectrograms)
    generator = np.random.default_rng()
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
    plt.close("all")
def plot_learned_filters(initial, learned, file_path):
    # sinc filter bands before training vs after (each fold), and where their centers sit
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
    plt.close("all")
def plot_model_agreement(first, second, labels, first_name, second_name, file_path):
    # out-of-fold probabilities of two models against each other, by true label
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
# the loop of tries 4 and 5, on waveforms (no per-bin mean/std: every clip is already
# loudness-normalized), with mixup, a short warmup and a cosine decay to the SWA learning rate


# ------------------------------------------------------------
# training, evaluation, and inference
# ------------------------------------------------------------
# mixup: every clip is blended with a random partner from the batch
# mixup: blend two clips AND their labels. weird that training on in-between fake clips helps,
# but it's what finally stopped the overfitting
def mixup(audio, labels):
    # blend every clip with a random partner from the batch; blend the labels the same way
    if MIXUP_ALPHA <= 0:
        return audio, labels
    weight = torch.distributions.Beta(MIXUP_ALPHA, MIXUP_ALPHA).sample((audio.shape[0], 1))
    weight = weight.to(audio.device)
    partner = torch.randperm(audio.shape[0], device=audio.device)
    mixed = normalize_loudness(weight * audio + (1 - weight) * audio[partner])
    targets = weight[:, 0] * labels + (1 - weight[:, 0]) * labels[partner]
    return mixed, targets


def train_epoch(model, loader, optimizer, loss_function):
    # one epoch with augmentation + mixup
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for audio, labels in loader:
        audio, targets = mixup(augment_batch(audio.to(DEVICE)), labels.to(DEVICE))
        optimizer.zero_grad(set_to_none=True)
        logits = model(audio)
        loss = loss_function(logits, targets)
        loss.backward()
        # limits the size of the gradient, against unstable steps
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        total_loss += loss.item() * targets.size(0)
        # accuracy counts the label of the dominant clip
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
    # probabilities for one view; view = (speed, shift) or None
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


# AdaBN: no training, no labels. just let every batchnorm layer re-measure its mean/var on the
# test clips. sounded too simple to do anything
def adapt_batchnorm(model, audio):
    # AdaBN: copy of the model with BatchNorm statistics re-estimated on these clips
    adapted = copy.deepcopy(model)
    adapted.eval()
    for module in adapted.modules():
        # 1-D and 2-D BatchNorm layers alike
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            # forget the training statistics and recompute them from these clips (no labels used);
            # the learned weights stay the same
            module.reset_running_stats()
            module.momentum = None
            module.train()
    with torch.no_grad():
        for (batch,) in DataLoader(TensorDataset(audio), batch_size=BATCH_SIZE, shuffle=False):
            adapted(batch.to(DEVICE))
    adapted.eval()
    return adapted


# Binary cross-entropy on the logit. pos_weight = (unmasked clips) / (masked clips) gives
# both classes the same total weight, so a small class imbalance doesn't bias the model.
def make_loss_function(labels):
    class_counts = torch.bincount(labels.long(), minlength=2).float()
    return nn.BCEWithLogitsLoss(pos_weight=(class_counts[0] / class_counts[1]).to(DEVICE))


def make_optimizer(model, epochs):
    # AdamW (no decay on biases, norms, sinc cutoffs); warmup, cosine to the SWA rate, constant
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        # (decay on the sinc cutoffs would pull them all towards 0 Hz)
        (no_decay if parameter.ndim <= 1 or name.startswith("sinc.") else decay).append(parameter)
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
    labels = labels.numpy() if torch.is_tensor(labels) else labels
    return float(np.mean((probabilities >= threshold) == labels))


# binary cross-entropy of probabilities: -mean(y log p + (1 - y) log(1 - p)); lower is better.
# It rewards confident correct answers, so it picks ensemble weights better than accuracy
def log_loss(probabilities, labels):
    probabilities = np.clip(probabilities, 1e-6, 1 - 1e-6)  # avoid log(0)
    return float(-np.mean(labels * np.log(probabilities) + (1 - labels) * np.log(1 - probabilities)))


# the current pass band of every sinc filter, in Hz
def sinc_bands(model):
    low, high = model.sinc.cutoffs()
    return low.detach().cpu().numpy().ravel(), high.detach().cpu().numpy().ravel()


# ===== end of definitions: everything below loads the data and trains =====


# ------------------------------------------------------------
# load every split as loudness-normalized waveforms
# ------------------------------------------------------------
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

train_names, train_labels = read_manifest(TRAIN_LABELS, has_labels=True)
validation_names, validation_labels = read_manifest(VALIDATION_LABELS, has_labels=True)
test_names, _ = read_manifest(TEST_NAMES, has_labels=False)


# every clip as a loudness-normalized waveform; SincNet needs no spectrogram
def load_waveforms(directory, names):
    audio = np.stack([load_audio(directory / name) for name in names])
    print(f"loaded {len(names)} clips from {directory.name}")
    return normalize_loudness(torch.from_numpy(audio))


all_audio = torch.cat((load_waveforms(TRAIN_DIR, train_names),
                       load_waveforms(VALIDATION_DIR, validation_names)))
test_audio = load_waveforms(TEST_DIR, test_names)
# print(test_audio.shape)  # should be (clips, 16000)
all_labels = torch.tensor(np.concatenate((train_labels, validation_labels)), dtype=torch.float32)
print(f"labelled {tuple(all_audio.shape)}, test {tuple(test_audio.shape)}")

plot_augmentation_examples(all_audio, all_labels, AUGMENTATION_PLOT)


# load the other members' saved out-of-fold and test predictions; labels, test order and folds
# must match


# ------------------------------------------------------------
# out-of-fold and test probabilities of tries 8, 9 and 7b
# ------------------------------------------------------------
folds = make_folds(all_labels.numpy())
labels = all_labels.numpy()
try5_checkpoint = torch.load(TRY5_FOLD_MODEL, map_location="cpu", weights_only=False)
assert np.array_equal(try5_checkpoint["fold_indices"], folds[0]), "folds differ from tries 4-9"
del try5_checkpoint


# an earlier member's saved predictions; labels and test clips must be in the same order
def load_member(path):
    saved = np.load(path)
    assert np.array_equal(saved["labels"], labels), f"{path.name}: label order differs"
    assert list(saved["names"]) == list(test_names), f"{path.name}: test order differs"
    return saved


cnn_swa = load_member(CNN_SWA_PROBABILITIES)
transformer_swa = load_member(TRANSFORMER_SWA_PROBABILITIES)
sincnet_long = load_member(SINCNET_LONG_PROBABILITIES)
assert "SincNet" in str(sincnet_long["member_names"][2])
# try 7b saved a (3 members, clips) array; SincNet is row 2
sincnet_long_out_of_fold = sincnet_long["out_of_fold"][2]

previous_members = {
    "CNN swa (try 8)": (cnn_swa["out_of_fold_swa"], cnn_swa["test_swa_tta"]),
    "transformer swa (try 9)": (transformer_swa["out_of_fold_swa"], transformer_swa["test_swa_tta"]),
    "SincNet swa (try 7b)": (sincnet_long_out_of_fold, sincnet_long["test"][2]),
}
print(f"out-of-fold, {len(labels)} clips, TTA   accuracy   log loss")
for name, (out_of_fold, test) in previous_members.items():
    print(f"  {name:<28} {accuracy(out_of_fold, labels):8.4f} {log_loss(out_of_fold, labels):10.4f}")


# each fold trains for 200 epochs with augmentation + mixup, averages the weights of epochs 161-200
# (SWA), recomputes the BatchNorm statistics on the clean training clips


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
    # SWA (stochastic weight averaging): at a constant learning rate the weights keep moving around
    # a good region
    swa_model = AveragedModel(model)  # keeps the running average of the weights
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


# Plot the learned sinc filters (as in try 7b), and four held-out clips with the weight the
# attentive pooling gives each of the 62 time steps (mean over channels).


plot_learned_filters(initial_bands, learned_bands, FILTER_PLOT)


def plot_pooling_attention(model, audio, labels, indices, file_path):
    # held-out clips: waveform envelope and the pooling weight per time step (mean over channels)
    generator = np.random.default_rng()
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
    plt.close("all")
plot_pooling_attention(averaged, all_audio, labels, fold_indices, POOLING_PLOT)


# submission13.csv: the attention SincNet alone (5 folds averaged, TTA), threshold 0.5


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
