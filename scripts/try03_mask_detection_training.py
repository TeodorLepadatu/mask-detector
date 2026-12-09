# Converted from mask_detection_training.ipynb as of git commit a9f2e8a (try 3).
# Writes submission.csv, renamed by hand to submission3.csv.
#
# Every "# %%" line starts one notebook cell, in the notebook's order; "# %% [markdown]"
# cells hold the notebook's markdown text as comments. The code of every cell is the
# notebook's code, unchanged. The only addition is the block right below.
#
# Run it from the repository root, or from any folder inside it (the code finds the
# root by looking for train.txt):
#     python scripts/try03_mask_detection_training.py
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
# # Surgical mask detection: 5-fold ensemble with SpecAugment
#
# This uses the same 5-fold pipeline as try 1, with the regularization tested in the single-model runs:
# * **SpecAugment** (random frequency-band and time-span masking) on top of the speed/shift augmentation;
# * AdamW weight decay raised from 1e-4 to **1e-3**.
#
# Every weight is initialized from scratch. Steps:
# 1. **Cross-validation on `train.txt`.** 5 folds, each trained with early stopping on its validation fold's loss. This picks the training length.
# 2. **Held-out check.** The 5 fold models never see `validation.txt`, so their averaged prediction on it is an honest estimate of how the ensemble does on new data.
# 3. **Final models.** 5 new models train on all 9000 labelled clips (train + validation) for the median best epoch count. Their averaged probabilities become `submission.csv`.
#
# Each stage is in its own cell. Plots are shown inline and saved to `mask_model_output/`.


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
SUBMISSION_FILE = ROOT_DIR / "submission.csv"

AUGMENTATION_PLOT = OUTPUT_DIR / "augmentation_examples.png"
CV_PLOT = OUTPUT_DIR / "cv_train_validation.png"
REFIT_PLOT = OUTPUT_DIR / "refit_train_plus_validation.png"

SAMPLE_RATE = 16_000
FFT_SIZE = 512
HOP_SIZE = 160
MEL_BINS = 64
FOLDS = 5
BATCH_SIZE = 64
EPOCHS = 100                 # max epochs per fold (was 50; SpecAugment slows convergence)
EARLY_STOPPING = 15          # patience on validation-fold loss (was 10)
LEARNING_RATE = 1e-3         # cosine -> MIN_LEARNING_RATE
MIN_LEARNING_RATE = 1e-5
WEIGHT_DECAY = 1e-3          # was 1e-4
LOG_EVERY = 5                # print a progress line every N epochs
SEED = 42

# SpecAugment: per training example, zero out random bands/spans of the
# normalized spectrogram (64 mel bins x 101 frames).
FREQ_MASKS = 2               # number of frequency bands to mask
FREQ_MASK_WIDTH = 8          # each band is 0..8 mel bins wide
TIME_MASKS = 2               # number of time spans to mask
TIME_MASK_WIDTH = 10         # each span is 0..10 frames (0..100 ms) wide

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


# %% [markdown]
# ## Augmentation and plots
#
# Training uses two augmentations, both on the normalized spectrogram and redrawn for every clip in every batch:
#
# 1. **Speed/shift**: a random time stretch (speed 0.85 to 1.15) and a time shift of up to ±8 frames.
# 2. **SpecAugment**: 2 frequency masks (each 0 to 8 mel bins wide) and 2 time masks (each 0 to 10 frames wide). Masked cells are set to 0, which is the per-bin mean after normalization.


# %%
# ------------------------------------------------------------
# augmentation and plotting helpers
# ------------------------------------------------------------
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

    # 0 is the per-bin mean after normalization.
    return spectrograms.masked_fill(~keep, 0.0)


def plot_augmentation_examples(features, labels, mean, std, file_path):
    """Two clips per class: the original next to augmented versions."""
    generator = np.random.default_rng(SEED)
    rows = []
    for label in (0, 1):
        candidates = np.flatnonzero(labels.numpy() == label)
        rows.extend((int(index), label) for index in generator.choice(candidates, 2, replace=False))

    torch.manual_seed(SEED)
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
# ## Training, evaluation, and prediction


# %%
# ------------------------------------------------------------
# training and evaluation for one epoch
# ------------------------------------------------------------
def train_epoch(model, loader, optimizer, loss_function, mean, std):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for spectrograms, labels in loader:
        spectrograms = (spectrograms.to(DEVICE) - mean) / std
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


# %% [markdown]
# ## Step 1: 5-fold cross-validation on `train.txt`
#
# Each fold trains on 6400 clips and validates on the other 1600. Training stops after 15 epochs without a lower validation loss, and the fold keeps its lowest-validation-loss weights. Those weights give:
# * **out-of-fold predictions**, giving an accuracy estimate over all 8000 training clips;
# * predictions on **`validation.txt`**, which no fold model has seen. The 5 fold models' averaged prediction on it is the held-out ensemble accuracy.


# %%
# ------------------------------------------------------------
# cross-validate on train.txt; score the fold ensemble on validation.txt
# ------------------------------------------------------------
folds = make_folds(train_labels.numpy())
all_indices = np.arange(len(train_labels))
out_of_fold = np.zeros(len(train_labels), dtype=np.float32)
holdout_probabilities = []
fold_histories = []
best_epochs = []
start = time.time()

for fold_number, fold_indices in enumerate(folds, start=1):
    torch.manual_seed(SEED + fold_number)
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


# %% [markdown]
# ## Step 2: 5 final models on train + validation (9000 clips)
#
# Each model starts from scratch with a different seed and trains for the median best epoch count from step 1, with the cosine schedule scaled to that length. No data is held out, so the plot shows fit on the 9000 clips: the running augmented training metrics, and a clean eval-mode pass after each epoch.


# %%
# ------------------------------------------------------------
# refit 5 models on all labelled clips and predict the test set
# ------------------------------------------------------------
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

for model_number in range(1, FOLDS + 1):
    torch.manual_seed(SEED + 100 + model_number)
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


# %% [markdown]
# ## Predict the test set and save the submission


# %%
# ------------------------------------------------------------
# average the 5 models' probabilities and write submission.csv
# ------------------------------------------------------------
average_predictions = np.mean(test_predictions, axis=0)
test_labels = (average_predictions >= 0.5).astype(int)

with SUBMISSION_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(("name", "label"))
    writer.writerows(zip(test_names, test_labels))

print(f"saved {len(test_names)} predictions to {SUBMISSION_FILE}")
print(f"predicted mask fraction: {test_labels.mean():.3f} "
      f"(train+val: {all_labels.mean().item():.3f})")
