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

##### paths and training settings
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
SUBMISSION_FILE = ROOT_DIR / "submissions" / "submission.csv"

AUGMENTATION_PLOT = OUTPUT_DIR / "augmentation_examples.png"
CV_PLOT = OUTPUT_DIR / "cv_train_validation.png"
REFIT_PLOT = OUTPUT_DIR / "refit_train_plus_validation.png"

SAMPLE_RATE = 16_000  # every clip is 1 s of 16 kHz audio
FFT_SIZE = 512
HOP_SIZE = 160  # 10 ms between frames, so 101 frames per clip
# TODO: 128 bins? 64 is what most examples use
MEL_BINS = 64
FOLDS = 5
BATCH_SIZE = 64
EPOCHS = 100                 # max epochs per fold (was 50; SpecAugment slows convergence)
EARLY_STOPPING = 15          # patience on validation-fold loss (was 10)
LEARNING_RATE = 1e-3         # cosine -> MIN_LEARNING_RATE
MIN_LEARNING_RATE = 1e-5
WEIGHT_DECAY = 1e-3          # was 1e-4, lets see
LOG_EVERY = 5                # print a progress line every N epochs
SEED = 42                    # fixes the split into folds; nothing else is seeded

# SpecAugment: in each training example, zero out random bands and spans of the normalized
# spectrogram (64 mel bins x 101 frames), so the model can't rely on any single region.
FREQ_MASKS = 2               # number of frequency bands to mask
FREQ_MASK_WIDTH = 8          # each band is 0..8 mel bins wide
TIME_MASKS = 2               # number of time spans to mask
TIME_MASK_WIDTH = 10         # each span is 0..10 frames (0..100 ms) wide

# Series colors: training = blue, validation / held-out = orange.
TRAIN_COLOR = "#257de0"
VALIDATION_COLOR = "#f47230"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(DEVICE)


##### read manifests and convert audio into mel-spectrograms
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


##### split the labelled data into balanced folds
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


##### residual CNN for classifying a spectrogram
# Two 3x3 convolutions plus a shortcut (y = F(x) + x), then 2x2 max pooling that halves
# both the frequency and the time axis. The shortcut makes deeper networks easier to train.
class ResidualBlock(nn.Module):
    def __init__(self, input_channels, output_channels):
        super().__init__()
        self.convolutions = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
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

        self.activation = nn.ReLU(inplace=True)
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
            nn.LeakyReLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(128, 1),
        )

    def forward(self, inputs):
        return self.classifier(self.features(inputs)).squeeze(1)




##### augmentation and plotting helpers

# training uses two augmentations, both on the normalized spectrogram and drawn anew for every clip
# in every batch

def augment_spectrograms(spectrograms, speed=None, shift=None):
    batch_size, _, mel_bins, frames = spectrograms.shape
    device = spectrograms.device

    # Stretch/squeeze time slightly and shift the utterance along the time axis.
    if speed is None:
        speed = torch.empty(batch_size, device=device).uniform_(0.85, 1.15)
    if shift is None:
        shift = torch.randint(-8, 9, (batch_size, 1), device=device)
    speed = torch.as_tensor(speed, dtype=torch.float32, device=device).view(-1)
    shift = torch.as_tensor(shift, dtype=torch.float32, device=device).view(-1, 1)

    time_axis = torch.arange(frames, device=device).float().view(1, -1)
    source_time = (time_axis - shift) * speed.view(-1, 1)
    x_grid = 2.0 * source_time / max(frames - 1, 1) - 1.0

    mel_axis = torch.linspace(-1.0, 1.0, mel_bins, device=device)
    y_grid = mel_axis.view(1, -1, 1).expand(batch_size, -1, frames)
    grid = torch.stack(
        (x_grid.unsqueeze(1).expand(-1, mel_bins, -1), y_grid), dim=-1
    )
    return F.grid_sample(
        spectrograms, grid, padding_mode="zeros", align_corners=True
    )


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
        # the same code draws the frequency masks and then the time masks; shape broadcasts the 1-D
        # mask over the other axis
        idx = torch.arange(size, device=device).view(1, -1)
        for _ in range(count):
            w = torch.randint(0, max_width + 1, (batch_size, 1), device=device)
            # a random start that keeps the mask inside the spectrogram
            s0 = (torch.rand(batch_size, 1, device=device) * (size - w + 1)).floor()
            hit = (idx >= s0) & (idx < s0 + w)
            keep &= ~hit.view(shape)

    # 0 is the per-bin mean after normalization.
    return spectrograms.masked_fill(~keep, 0.0)


def plot_augmentation_examples(features, labels, mean, std, file_path):
    # two clips per class: the original next to augmented versions
    rows = []
    for label in (0, 1):
        candidates = np.flatnonzero(labels.numpy() == label)
        # two random clips of this class
        rows.extend((int(index), label) for index in np.random.choice(candidates, 2, replace=False))

    settings = [
        ("original", lambda x: x),
        ("speed 0.85, shift -8", lambda x: augment_spectrograms(x, [0.85], [-8])),
        ("speed 1.15, shift +4", lambda x: augment_spectrograms(x, [1.15], [4])),
        ("SpecAugment only", spec_augment),
        ("speed/shift + SpecAugment\n(random, as in training)",
         lambda x: spec_augment(augment_spectrograms(x))),
    ]
    mean, std = mean.cpu(), std.cpu()
    figure, axes = plt.subplots(
        len(rows), len(settings), figsize=(17, 2.7 * len(rows)),
        sharex=True, sharey=True, constrained_layout=True,
    )

    for row, (index, label) in enumerate(rows):
        normalized = (features[index : index + 1] - mean) / std
        lower, upper = np.percentile(normalized.numpy(), (1, 99))
        for column, (title, transform) in enumerate(settings):
            image = transform(normalized)
            axis = axes[row, column]
            plot = axis.imshow(
                image[0, 0].numpy(), origin="lower", aspect="auto",
                interpolation="nearest", vmin=lower, vmax=upper, cmap="magma",
            )
            axis.set_title(title, fontsize=10)
            if column == 0:
                class_name = "mask" if label == 1 else "no mask"
                axis.set_ylabel(f"clip {index} ({class_name})\nmel bin")
            if row == len(rows) - 1:
                axis.set_xlabel("time frame (10 ms)")

    figure.colorbar(plot, ax=axes, label="normalized log-mel power", shrink=0.6)
    figure.suptitle("Training augmentation: time stretch/shift + SpecAugment masking", fontsize=13)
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


##### training and evaluation for one epoch
def train_epoch(model, loader, optimizer, loss_function, mean, std):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for spectrograms, labels in loader:
        spectrograms = (spectrograms.to(DEVICE) - mean) / std
        # new random speed/shift and masks every time a clip is seen
        spectrograms = spec_augment(augment_spectrograms(spectrograms))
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
            # sigmoid turns the logit into the probability of a mask
            probabilities.extend(torch.sigmoid(logits).cpu().numpy())

    return total_loss / total, correct / total, np.asarray(probabilities)


def predict(model, spectrograms, mean, std):
    model.eval()
    loader = DataLoader(TensorDataset(spectrograms), batch_size=BATCH_SIZE, shuffle=False)
    predictions = []

    with torch.no_grad():
        for (batch,) in loader:
            batch = (batch.to(DEVICE) - mean) / std
            predictions.extend(torch.sigmoid(model(batch)).cpu().numpy())

    return np.asarray(predictions)


# mean and spread of every mel bin over all clips and frames; inputs are normalized with them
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


# -----------------------------------------------------------
# load every split once and show what the augmentation does
# ------------------------------------------------------------
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

train_names, train_labels = read_manifest(TRAIN_LABELS, has_labels=True)
validation_names, validation_labels = read_manifest(VALIDATION_LABELS, has_labels=True)
test_names, _ = read_manifest(TEST_NAMES, has_labels=False)

filters = make_mel_filterbank()
train_features = torch.from_numpy(load_spectrograms(TRAIN_DIR, train_names, filters))
validation_features = torch.from_numpy(
    load_spectrograms(VALIDATION_DIR, validation_names, filters)
)
test_features = torch.from_numpy(load_spectrograms(TEST_DIR, test_names, filters))
train_labels = torch.tensor(train_labels, dtype=torch.float32)
validation_labels = torch.tensor(validation_labels, dtype=torch.float32)

print(f"train {tuple(train_features.shape)}, validation {tuple(validation_features.shape)}, "
      f"test {tuple(test_features.shape)}")
plot_augmentation_examples(
    train_features, train_labels, *normalization_stats(train_features), AUGMENTATION_PLOT
)




##### cross-validate on train.txt; score the fold ensemble on validation.txt
# each fold trains on 6400 clips and validates on the other 1600

folds = make_folds(train_labels.numpy())
all_indices = np.arange(len(train_labels))
out_of_fold = np.zeros(len(train_labels), dtype=np.float32)
holdout_probabilities = []
fold_histories = []
best_epochs = []
start = time.time()

for fold_number, fold_indices in enumerate(folds, start=1):
    training_indices = np.setdiff1d(all_indices, fold_indices)
    fold_training_features = train_features[training_indices]
    fold_training_labels = train_labels[training_indices]

    mean, std = normalization_stats(fold_training_features)
    loss_function = make_loss_function(fold_training_labels)
    training_loader = DataLoader(
        TensorDataset(fold_training_features, fold_training_labels),
        batch_size=BATCH_SIZE, shuffle=True,
    )
    fold_loader = DataLoader(
        TensorDataset(train_features[fold_indices], train_labels[fold_indices]),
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
            # a copy, since training keeps changing the weights
            best_state = copy.deepcopy(model.state_dict())
            # each clip predicted by the model that never trained on it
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

    # go back to the best epoch's weights before predicting validation.txt
    model.load_state_dict(best_state)
    holdout = predict(model, validation_features, mean, std)
    holdout_probabilities.append(holdout)
    holdout_accuracy = np.mean((holdout >= 0.5) == validation_labels.numpy())
    fold_histories.append(history)
    best_epochs.append(best_epoch)
    print(f"fold {fold_number}: best val loss {best_loss:.4f} at epoch {best_epoch}, "
          f"fold acc {history['validation_accuracy'][best_epoch - 1]:.4f}, "
          f"validation.txt acc {holdout_accuracy:.4f}")

oof_accuracy = np.mean((out_of_fold >= 0.5) == train_labels.numpy())
ensemble_holdout = np.mean(holdout_probabilities, axis=0)
ensemble_accuracy = np.mean((ensemble_holdout >= 0.5) == validation_labels.numpy())
# the final models train for the median best epoch of the folds
final_epochs = max(1, int(np.median(best_epochs)))
print(f"\nbest epochs per fold: {best_epochs} -> final training length {final_epochs}")
print(f"out-of-fold accuracy on train.txt:        {oof_accuracy:.4f}")
print(f"5-model ensemble accuracy on validation.txt: {ensemble_accuracy:.4f}")

plot_histories(
    fold_histories,
    (("train", "train (augmented)", TRAIN_COLOR),
     ("validation", "validation fold", VALIDATION_COLOR)),
    "5-fold cross-validation on train.txt",
    CV_PLOT,
    marker_epoch=final_epochs,
    marker_label=f"median best epoch ({final_epochs})",
)

##### refit 5 models on all labelled clips and predict the test set
all_features = torch.cat((train_features, validation_features))
all_labels = torch.cat((train_labels, validation_labels))
mean, std = normalization_stats(all_features)
loss_function = make_loss_function(all_labels)
full_loader = DataLoader(
    TensorDataset(all_features, all_labels), batch_size=BATCH_SIZE, shuffle=True
)
full_eval_loader = DataLoader(
    TensorDataset(all_features, all_labels), batch_size=BATCH_SIZE, shuffle=False
)
print(f"refitting {FOLDS} models on {len(all_labels)} clips for {final_epochs} epochs")

refit_histories = []
test_predictions = []
start = time.time()

# the 5 final models differ only in their random start and in the random augmentation
for model_number in range(1, FOLDS + 1):
    model = MaskCNN().to(DEVICE)
    optimizer, scheduler = make_optimizer(model, final_epochs)
    history = new_history()

    for epoch in range(1, final_epochs + 1):
        train_loss, train_accuracy = train_epoch(
            model, full_loader, optimizer, loss_function, mean, std
        )
        clean_loss, clean_accuracy, _ = evaluate(
            model, full_eval_loader, loss_function, mean, std
        )
        scheduler.step()
        history["train_loss"].append(train_loss)
        history["validation_loss"].append(clean_loss)
        history["train_accuracy"].append(train_accuracy)
        history["validation_accuracy"].append(clean_accuracy)

    refit_histories.append(history)
    torch.save(
        {"model_state": model.state_dict(), "mean": mean.cpu(), "std": std.cpu(),
         "epochs": final_epochs},
        OUTPUT_DIR / f"final_model_{model_number}.pt",
    )
    test_predictions.append(predict(model, test_features, mean, std))
    print(f"model {model_number}/{FOLDS} | train(aug) loss {train_loss:.4f}, acc {train_accuracy:.4f} | "
          f"clean 9000 loss {clean_loss:.4f}, acc {clean_accuracy:.4f} | {time.time() - start:.0f}s")

# "validation" keys hold the clean eval on all 9000 clips so plot_histories can be reused.
plot_histories(
    refit_histories,
    (("train", "train (9000, augmented)", TRAIN_COLOR),
     ("validation", "clean eval (9000, no augmentation)", VALIDATION_COLOR)),
    f"Final models: {final_epochs} epochs on train + validation",
    REFIT_PLOT,
)


##### average the 5 models' probabilities and write submission.csv
average_predictions = np.mean(test_predictions, axis=0)
test_labels = (average_predictions >= 0.5).astype(int)

with SUBMISSION_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(("name", "label"))
    writer.writerows(zip(test_names, test_labels))

print(f"saved {len(test_names)} predictions to {SUBMISSION_FILE}")
print(f"predicted mask fraction: {test_labels.mean():.3f} "
      f"(train+val: {all_labels.mean().item():.3f})")
