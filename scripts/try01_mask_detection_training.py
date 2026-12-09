# Converted from mask_detection_training.ipynb as of git commit 4ab70ab (try 1).
# Writes submission.csv, renamed by hand to submission1.csv.
#
# Every "# %%" line starts one notebook cell, in the notebook's order; "# %% [markdown]"
# cells hold the notebook's markdown text as comments. The code of every cell is the
# notebook's code, unchanged. The only addition is the block right below.
#
# Run it from the repository root, or from any folder inside it (the code finds the
# root by looking for train.txt):
#     python scripts/try01_mask_detection_training.py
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
# # Surgical mask detection
#
# This notebook mirrors the local training approach in `mask_detector.py`. It uses only the supplied audio and labels; all CNN weights are initialized from scratch.
#
# The workflow first cross-validates on `train.txt` to choose a training duration. Only after that stage does it refit the final ensemble on `train.txt` plus `validation.txt`, then save a local `submission.csv` matching the sample format. The training cells can take a while; run the final `main()` cell when ready.
#


# %%
"""Train a residual CNN on audio mel-spectrograms and save local predictions."""

import csv
import wave
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset





# %% [markdown]
# ## Settings and paths
#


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
AUGMENTATION_PLOT = OUTPUT_DIR / "augmentation_example.png"
LOSS_PLOT = OUTPUT_DIR / "loss.png"
ACCURACY_PLOT = OUTPUT_DIR / "accuracy.png"

SAMPLE_RATE = 16_000
FFT_SIZE = 512
HOP_SIZE = 160
MEL_BINS = 64
FOLDS = 5
BATCH_SIZE = 64
EPOCHS = 50
EARLY_STOPPING = 10
LEARNING_RATE = 1e-3
SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(DEVICE)



# %% [markdown]
# ## Audio preparation and mel features
#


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
#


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
            nn.ReLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(128, 1),
        )

    def forward(self, inputs):
        return self.classifier(self.features(inputs)).squeeze(1)





# %% [markdown]
# ## Augmentation, training, evaluation, and plots
#


# %%
# ------------------------------------------------------------
# training and evaluation for one epoch
# ------------------------------------------------------------
def augment_spectrograms(spectrograms):
    batch_size, _, mel_bins, frames = spectrograms.shape

    # Stretch/squeeze time slightly and shift the utterance along the time axis.
    speed = torch.empty(batch_size, device=spectrograms.device).uniform_(0.85, 1.15)
    shift = torch.randint(-8, 9, (batch_size, 1), device=spectrograms.device)
    time = torch.arange(frames, device=spectrograms.device).float().view(1, -1)
    source_time = (time - shift) * speed.view(-1, 1)
    x_grid = 2.0 * source_time / max(frames - 1, 1) - 1.0

    mel_axis = torch.linspace(-1.0, 1.0, mel_bins, device=spectrograms.device)
    y_grid = mel_axis.view(1, -1, 1).expand(batch_size, -1, frames)
    grid = torch.stack(
        (x_grid.unsqueeze(1).expand(-1, mel_bins, -1), y_grid), dim=-1
    )
    return F.grid_sample(
        spectrograms, grid, padding_mode="zeros", align_corners=True
    )


def train_epoch(model, loader, optimizer, loss_function, mean, std):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for spectrograms, labels in loader:
        spectrograms = (spectrograms.to(DEVICE) - mean) / std
        spectrograms = augment_spectrograms(spectrograms)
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
    loader = DataLoader(
        TensorDataset(spectrograms),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    predictions = []

    with torch.no_grad():
        for (batch,) in loader:
            batch = (batch.to(DEVICE) - mean) / std
            predictions.extend(torch.sigmoid(model(batch)).cpu().numpy())

    return np.asarray(predictions)


def plot_augmentation_example(spectrogram):
    original = spectrogram[0].numpy()
    augmented = augment_spectrograms(spectrogram.unsqueeze(0))[0, 0].numpy()
    lower, upper = np.percentile(original, (1, 99))

    figure, axes = plt.subplots(
        1, 2, figsize=(10, 4), sharey=True, constrained_layout=True
    )
    for axis, image, title in zip(
        axes, (original, augmented), ("Original", "Speed/shift augmented")
    ):
        plot = axis.imshow(
            image,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            vmin=lower,
            vmax=upper,
        )
        axis.set_title(title)
        axis.set_xlabel("Time frame")
    axes[0].set_ylabel("Mel bin")
    figure.colorbar(plot, ax=axes, label="Log mel power")
    figure.savefig(AUGMENTATION_PLOT, dpi=150)
    plt.close(figure)


def plot_training_curves(histories, metric, file_path, title, y_label):
    max_epochs = max(len(history[f"train_{metric}"]) for history in histories)
    epoch_numbers = np.arange(1, max_epochs + 1)
    figure, axis = plt.subplots(figsize=(8, 5))

    for split, label, color in (
        ("train", "Training", "tab:blue"),
        ("validation", "Validation", "tab:orange"),
    ):
        values = np.full((len(histories), max_epochs), np.nan)
        for fold, history in enumerate(histories):
            curve = history[f"{split}_{metric}"]
            values[fold, : len(curve)] = curve

        axis.plot(epoch_numbers, np.nanmean(values, axis=0), label=label, color=color)

    axis.set_title(title)
    axis.set_xlabel("Epoch")
    axis.set_ylabel(y_label)
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(file_path, dpi=150)
    plt.close(figure)





# %% [markdown]
# ## Cross-validation and final refit
#


# %%
# ------------------------------------------------------------
# cross-validate, refit on all labels, and save local outputs
# ------------------------------------------------------------
def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    print(f"using device: {DEVICE}")

    train_names, train_labels = read_manifest(TRAIN_LABELS, has_labels=True)
    validation_names, validation_labels = read_manifest(
        VALIDATION_LABELS, has_labels=True
    )
    test_names, _ = read_manifest(TEST_NAMES, has_labels=False)

    filters = make_mel_filterbank()
    train_features = torch.from_numpy(
        load_spectrograms(TRAIN_DIR, train_names, filters)
    )
    validation_features = torch.from_numpy(
        load_spectrograms(VALIDATION_DIR, validation_names, filters)
    )
    test_features = load_spectrograms(TEST_DIR, test_names, filters)
    train_labels = torch.tensor(train_labels, dtype=torch.float32)
    validation_labels = torch.tensor(validation_labels, dtype=torch.float32)
    test_features = torch.from_numpy(test_features)

    folds = make_folds(train_labels.numpy())
    all_indices = np.arange(len(train_labels))
    out_of_fold = np.zeros(len(train_labels), dtype=np.float32)
    fold_histories = []
    best_epochs = []
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_augmentation_example(train_features[0])

    for fold_number, validation_indices in enumerate(folds, start=1):
        training_indices = np.setdiff1d(all_indices, validation_indices)
        fold_training_features = train_features[training_indices]
        fold_training_labels = train_labels[training_indices]
        fold_features = train_features[validation_indices]
        fold_labels = train_labels[validation_indices]

        mean = fold_training_features.mean(dim=(0, 1, 3), keepdim=True).to(DEVICE)
        std = fold_training_features.std(
            dim=(0, 1, 3), unbiased=False, keepdim=True
        ).clamp_min(1e-5).to(DEVICE)

        class_counts = torch.bincount(
            fold_training_labels.long(), minlength=2
        ).float()
        positive_weight = (class_counts[0] / class_counts[1]).to(DEVICE)
        loss_function = nn.BCEWithLogitsLoss(pos_weight=positive_weight)

        training_loader = DataLoader(
            TensorDataset(fold_training_features, fold_training_labels),
            batch_size=BATCH_SIZE,
            shuffle=True,
        )
        validation_loader = DataLoader(
            TensorDataset(fold_features, fold_labels),
            batch_size=BATCH_SIZE,
            shuffle=False,
        )

        model = MaskCNN().to(DEVICE)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=EPOCHS, eta_min=1e-5
        )

        best_loss = float("inf")
        best_epoch = 0
        stale_epochs = 0
        history = {
            "train_loss": [],
            "validation_loss": [],
            "train_accuracy": [],
            "validation_accuracy": [],
        }
        print(f"\nfold {fold_number}/{FOLDS}")

        for epoch in range(1, EPOCHS + 1):
            train_loss, train_accuracy = train_epoch(
                model, training_loader, optimizer, loss_function, mean, std
            )
            valid_loss, valid_accuracy, valid_probabilities = evaluate(
                model, validation_loader, loss_function, mean, std
            )
            scheduler.step()
            history["train_loss"].append(train_loss)
            history["validation_loss"].append(valid_loss)
            history["train_accuracy"].append(train_accuracy)
            history["validation_accuracy"].append(valid_accuracy)

            print(
                f"epoch {epoch:02}/{EPOCHS} | "
                f"train loss {train_loss:.4f}, acc {train_accuracy:.4f} | "
                f"validation loss {valid_loss:.4f}, acc {valid_accuracy:.4f} | "
                f"lr {optimizer.param_groups[0]['lr']:.2e}"
            )

            if valid_loss < best_loss:
                best_loss = valid_loss
                best_epoch = epoch
                out_of_fold[validation_indices] = valid_probabilities
                stale_epochs = 0
            else:
                stale_epochs += 1

            if stale_epochs >= EARLY_STOPPING:
                break

        if best_epoch == 0:
            raise RuntimeError(f"No validation epoch completed for fold {fold_number}")

        fold_histories.append(history)
        best_epochs.append(best_epoch)
        print(f"best validation loss: {best_loss:.4f} at epoch {best_epoch}")

    oof_accuracy = np.mean((out_of_fold >= 0.5) == train_labels.numpy())
    print(f"\ntraining-set out-of-fold accuracy: {oof_accuracy:.4f}")
    plot_training_curves(
        fold_histories, "loss", LOSS_PLOT, "Cross-validation loss", "Loss"
    )
    plot_training_curves(
        fold_histories,
        "accuracy",
        ACCURACY_PLOT,
        "Cross-validation accuracy",
        "Accuracy",
    )

    # Use cross-validation to choose a training duration, then refit every
    # ensemble member using both the training and validation examples.
    final_epochs = max(1, int(np.median(best_epochs)))
    all_features = torch.cat((train_features, validation_features))
    all_labels = torch.cat((train_labels, validation_labels))
    print(f"\nrefitting {FOLDS} models on all {len(all_labels)} labeled files")
    print(f"final training duration: {final_epochs} epochs")

    mean = all_features.mean(dim=(0, 1, 3), keepdim=True).to(DEVICE)
    std = all_features.std(dim=(0, 1, 3), unbiased=False, keepdim=True)
    std = std.clamp_min(1e-5).to(DEVICE)
    class_counts = torch.bincount(all_labels.long(), minlength=2).float()
    positive_weight = (class_counts[0] / class_counts[1]).to(DEVICE)
    loss_function = nn.BCEWithLogitsLoss(pos_weight=positive_weight)
    full_loader = DataLoader(
        TensorDataset(all_features, all_labels),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    test_predictions = []

    for model_number in range(1, FOLDS + 1):
        torch.manual_seed(SEED + model_number)
        model = MaskCNN().to(DEVICE)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=final_epochs, eta_min=1e-5
        )

        for epoch in range(1, final_epochs + 1):
            train_loss, train_accuracy = train_epoch(
                model, full_loader, optimizer, loss_function, mean, std
            )
            scheduler.step()
            print(
                f"final model {model_number}/{FOLDS} | "
                f"epoch {epoch}/{final_epochs} | "
                f"loss {train_loss:.4f}, accuracy {train_accuracy:.4f}"
            )

        torch.save(
            {
                "model_state": model.state_dict(),
                "mean": mean.cpu(),
                "std": std.cpu(),
                "epochs": final_epochs,
            },
            OUTPUT_DIR / f"final_model_{model_number}.pt",
        )
        test_predictions.append(predict(model, test_features, mean, std))

    average_predictions = np.mean(test_predictions, axis=0)
    with SUBMISSION_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("name", "label"))
        writer.writerows(
            (name, int(probability >= 0.5))
            for name, probability in zip(test_names, average_predictions)
        )

    print(f"saved local submission to {SUBMISSION_FILE}")





# %% [markdown]
# ## Run the full pipeline
#
# Run this last cell after the setup and function-definition cells. It performs five-fold cross-validation on the training split, writes the augmentation/loss/accuracy plots, refits five fresh models on all labeled training and validation audio, and saves `submission.csv` in the workspace using the same comma-separated `name,label` header as the provided sample. It does not upload anything to Kaggle.
#


# %%
main()

